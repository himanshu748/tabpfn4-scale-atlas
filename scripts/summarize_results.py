from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ASSETS = ROOT / "docs" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)


def load(input_path: Path) -> pd.DataFrame:
    rows = []
    for line in input_path.read_text().splitlines():
        row = json.loads(line)
        if row.get("status") != "ok":
            continue
        flat = {k: v for k, v in row.items() if k != "hardware"}
        rows.append(flat)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(RESULTS / "scale_benchmark.jsonl"))
    parser.add_argument("--output", default=str(RESULTS / "scale_summary.csv"))
    parser.add_argument("--figure", default=str(ASSETS / "scale_curves.png"))
    args = parser.parse_args()
    df = load(Path(args.input))
    df.to_csv(args.output, index=False)
    cols = ["model", "train_rows", "accuracy", "balanced_accuracy", "roc_auc", "total_seconds", "actual_cost_delta"]
    print(df[cols].sort_values(["model", "train_rows"]).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for model, part in df.groupby("model"):
        part = part.sort_values("train_rows")
        axes[0].plot(part["train_rows"], part["roc_auc"], marker="o", label=model)
        axes[1].plot(part["train_rows"], part["total_seconds"], marker="o", label=model)
    axes[0].set_xscale("log")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[0].set_xlabel("training rows in context")
    axes[1].set_xlabel("training rows")
    axes[0].set_ylabel("ROC AUC")
    axes[1].set_ylabel("fit + predict seconds")
    axes[0].set_title("Quality vs scale")
    axes[1].set_title("Runtime vs scale")
    axes[0].grid(alpha=0.25)
    axes[1].grid(alpha=0.25)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(args.figure, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
