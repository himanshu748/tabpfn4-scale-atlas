from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil
import tabpfn_client
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from tabpfn_client import TabPFNClassifier
from tabpfn_client.service_wrapper import ServiceClient

ROOT = Path(__file__).resolve().parents[1]
PREPARED = ROOT / "data" / "prepared"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def usage_now() -> float | None:
    try:
        response = ServiceClient.get_api_usage(os.environ["TABPFN_TOKEN"])
        return float(response["current_usage"])
    except Exception:  # noqa: BLE001
        return None


def usage_snapshot() -> dict[str, float] | None:
    """Numeric fields of the TabPFN usage endpoint, for logging next to each run."""
    try:
        response = ServiceClient.get_api_usage(os.environ["TABPFN_TOKEN"])
    except Exception:  # noqa: BLE001
        return None
    return {k: float(v) for k, v in response.items() if isinstance(v, (int, float))}


def estimate_tabpfn_cost(X_train: pd.DataFrame, X_test: pd.DataFrame) -> float | None:
    """Server-side quote for one fit+predict. Sends only shapes, consumes no quota."""
    try:
        response = tabpfn_client.estimate_cost(
            X_train, X_test, model_version="v4", operation="predict"
        )
        return float(response.estimated_cost)
    except Exception:  # noqa: BLE001
        return None


def over_budget(estimated: float | None, cap: float | None) -> bool:
    """True when a run should be skipped because its quote exceeds the per-run cap.

    An unknown estimate is treated as over budget when a cap is set, so a failed
    quote never turns into an unguarded multi-million-token run.
    """
    if cap is None:
        return False
    return estimated is None or estimated > cap


def sample_train(train: pd.DataFrame, rows: int, seed: int) -> pd.DataFrame:
    if rows >= len(train):
        return train.copy()
    sampled, _ = train_test_split(
        train,
        train_size=rows,
        random_state=seed,
        stratify=train["high_tip"],
    )
    return sampled


def metrics(y_true: pd.Series, pred: np.ndarray, proba: np.ndarray | None) -> dict[str, float]:
    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
    }
    if proba is not None:
        out["roc_auc"] = float(roc_auc_score(y_true, proba))
    return out


def hardware() -> dict[str, Any]:
    return {
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "memory_gb": round(psutil.virtual_memory().total / 1e9, 1),
    }


def run_tabpfn(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    seed: int,
    estimated_cost: float | None = None,
) -> dict[str, Any]:
    before = usage_now()
    model = TabPFNClassifier(model_path="v4_default", random_state=seed)
    started = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    proba = model.predict_proba(X_test)[:, 1]
    # One hosted call only. A separate model.predict() is billed as a second full
    # prediction (earlier rows show a usage delta of exactly 2x the quote).
    pred = (proba >= 0.5).astype(int)
    predict_seconds = time.perf_counter() - started
    after = usage_now()
    return {
        **metrics(y_test, pred, proba),
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "total_seconds": fit_seconds + predict_seconds,
        "estimated_cost": estimated_cost,
        "usage_before": before,
        "usage_after": after,
        "actual_cost_delta": None if before is None or after is None else after - before,
    }


def run_lightgbm(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series, seed: int) -> dict[str, Any]:
    model = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.08,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=max(1, (os.cpu_count() or 2) - 1),
    )
    started = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    predict_seconds = time.perf_counter() - started
    return {
        **metrics(y_test, pred, proba),
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "total_seconds": fit_seconds + predict_seconds,
        "actual_cost_delta": 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", nargs="+", type=int, default=[25_000, 100_000, 500_000, 2_000_000])
    parser.add_argument("--models", nargs="+", default=["constant", "lightgbm", "tabpfn4"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-file", default=str(PREPARED / "train.parquet"))
    parser.add_argument("--test-file", default=str(PREPARED / "test.parquet"))
    parser.add_argument("--dataset-name", default="nyc-yellow-taxi-2024-01")
    parser.add_argument("--out", default=str(RESULTS / "scale_benchmark.jsonl"))
    parser.add_argument(
        "--estimate-only",
        action="store_true",
        help="print server cost quotes and current usage for each context size, then exit",
    )
    parser.add_argument(
        "--max-estimated-tokens",
        type=float,
        default=None,
        help="skip any TabPFN run whose server quote exceeds this many tokens",
    )
    args = parser.parse_args()

    train = pd.read_parquet(args.train_file)
    test = pd.read_parquet(args.test_file)
    X_test = test.drop(columns=["high_tip"])
    y_test = test["high_tip"]
    print(f"train rows available={len(train):,}; test rows={len(test):,}")

    if "tabpfn4" in args.models or args.estimate_only:
        if not os.environ.get("TABPFN_TOKEN"):
            raise SystemExit("TABPFN_TOKEN is required for tabpfn4 and --estimate-only")
        tabpfn_client.set_access_token(os.environ["TABPFN_TOKEN"])

    if args.estimate_only:
        print(json.dumps({"usage": usage_snapshot()}))
        for requested_rows in args.rows:
            rows = min(requested_rows, len(train))
            X_part = train.iloc[:rows].drop(columns=["high_tip"])  # only the shape is sent
            quote = estimate_tabpfn_cost(X_part, X_test)
            print(json.dumps({"train_rows": rows, "test_rows": len(test), "estimated_cost": quote}))
        return

    out = Path(args.out)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("status") == "ok":
                    done.add((row["model"], row["train_rows"], row["seed"]))

    with out.open("a") as fh:
        for requested_rows in args.rows:
            rows = min(requested_rows, len(train))
            part = sample_train(train, rows, args.seed)
            X_train = part.drop(columns=["high_tip"])
            y_train = part["high_tip"]
            positive_rate = float(y_train.mean())
            for model_name in args.models:
                key = (model_name, rows, args.seed)
                if key in done:
                    print(f"skip {model_name} {rows}", flush=True)
                    continue
                print(f"running {model_name} rows={rows:,}", flush=True)
                try:
                    if model_name == "constant":
                        pred = np.full(len(y_test), int(positive_rate >= 0.5))
                        proba = np.full(len(y_test), positive_rate)
                        result = {
                            **metrics(y_test, pred, proba),
                            "fit_seconds": 0.0,
                            "predict_seconds": 0.0,
                            "total_seconds": 0.0,
                            "actual_cost_delta": 0.0,
                        }
                    elif model_name == "lightgbm":
                        result = run_lightgbm(X_train, y_train, X_test, y_test, args.seed)
                    elif model_name == "tabpfn4":
                        quote = estimate_tabpfn_cost(X_train, X_test)
                        print(f"usage={usage_snapshot()} quote={quote}", flush=True)
                        if over_budget(quote, args.max_estimated_tokens):
                            print(f"skip tabpfn4 rows={rows:,}: quote {quote} over cap", flush=True)
                            continue
                        result = run_tabpfn(X_train, y_train, X_test, y_test, args.seed, quote)
                    else:
                        raise ValueError(f"unknown model {model_name}")
                    row = {
                        "dataset": args.dataset_name,
                        "task": "high-tip classification",
                        "model": model_name,
                        "seed": args.seed,
                        "train_rows": rows,
                        "requested_rows": requested_rows,
                        "test_rows": len(test),
                        "columns": X_train.shape[1],
                        "positive_rate": positive_rate,
                        "hardware": hardware(),
                        **result,
                        "status": "ok",
                    }
                except Exception as exc:  # noqa: BLE001 - resume should preserve failed attempts
                    row = {"model": model_name, "train_rows": rows, "seed": args.seed, "status": "failed", "error": repr(exc)}
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print(json.dumps(row)[:500], flush=True)


if __name__ == "__main__":
    main()
