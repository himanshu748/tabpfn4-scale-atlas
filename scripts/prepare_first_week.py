from __future__ import annotations

from pathlib import Path

import pandas as pd
from prepare_nyc_taxi import prepare

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PREPARED = ROOT / "data" / "prepared"


def main() -> None:
    month_train, month_test = prepare(RAW / "yellow_tripdata_2024-01.parquet")
    clean = pd.concat([month_train, month_test], ignore_index=True)
    train = clean.loc[clean["pickup_datetime"] < pd.Timestamp("2024-01-07")].copy()
    test = clean.loc[
        (clean["pickup_datetime"] >= pd.Timestamp("2024-01-07"))
        & (clean["pickup_datetime"] < pd.Timestamp("2024-01-08"))
    ].copy()
    test = test.sample(min(20_000, len(test)), random_state=0).sort_values("pickup_datetime")
    PREPARED.mkdir(parents=True, exist_ok=True)
    train.drop(columns=["pickup_datetime"]).to_parquet(PREPARED / "train_week.parquet", index=False)
    test.drop(columns=["pickup_datetime"]).to_parquet(PREPARED / "test_week.parquet", index=False)
    print(f"first-week cohort: train={len(train):,}; test={len(test):,}")
    print(f"train positive rate={train['high_tip'].mean():.3f}; test positive rate={test['high_tip'].mean():.3f}")


if __name__ == "__main__":
    main()
