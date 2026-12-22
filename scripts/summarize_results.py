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


COLORS = {"lightgbm": "tab:blue", "tabpfn4": "tab:green", "tabpfn35": "tab:orange", "constant": "tab:gray"}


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

    has_quotes = "estimated_cost" in df.columns and df["estimated_cost"].notna().any()
    fig, axes = plt.subplots(1, 3 if has_quotes else 2, figsize=(16 if has_quotes else 11, 4.2))
    for model, part in df.groupby("model"):
        part = part.sort_values("train_rows")
        if model != "constant":  # constant sits at ROC AUC 0.5 and would flatten the scale
            axes[0].plot(part["train_rows"], part["roc_auc"], marker="o", label=model, color=COLORS.get(model))
            for _, row in part.iterrows():
                axes[0].annotate(
                    f"{row['roc_auc']:.4f}",
                    (row["train_rows"], row["roc_auc"]),
                    xytext=(0, 7 if model == "tabpfn4" else -14),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )
        if model != "constant":
            axes[1].plot(part["train_rows"], part["total_seconds"], marker="o", label=model, color=COLORS.get(model))
    for ax in axes:
        ax.set_xscale("log")
        ax.grid(alpha=0.25)
        ax.margins(x=0.08, y=0.12)  # room for the value labels
    axes[1].set_yscale("log")
    axes[0].set_xlabel("training rows in context")
    axes[1].set_xlabel("training rows")
    axes[0].set_ylabel("ROC AUC (constant baseline = 0.5)")
    axes[1].set_ylabel("fit + predict seconds")
    axes[0].set_title("Quality vs scale")
    axes[1].set_title("Runtime vs scale")
    axes[0].legend()
    if has_quotes:
        for model, offset in (("tabpfn4", 7), ("tabpfn35", -14)):
            tab = df[(df["model"] == model) & df["estimated_cost"].notna()].sort_values("train_rows")
            if tab.empty:
                continue
            axes[2].plot(tab["train_rows"], tab["estimated_cost"], marker="o", label=model, color=COLORS[model])
            for _, row in tab.iterrows():
                axes[2].annotate(
                    f"{row['estimated_cost'] / 1e3:,.0f}k",
                    (row["train_rows"], row["estimated_cost"]),
                    xytext=(0, offset),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )
        axes[2].legend()
        axes[2].set_yscale("log")
        axes[2].set_xlabel("training rows in context")
        axes[2].set_ylabel("TabPFN tokens (server quote)")
        axes[2].set_title("Token cost vs scale")
    fig.tight_layout()
    fig.savefig(args.figure, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
