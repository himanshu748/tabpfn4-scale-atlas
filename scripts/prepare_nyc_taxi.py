from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PREPARED = ROOT / "data" / "prepared"
URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet"

FEATURES = [
    "passenger_count",
    "trip_distance",
    "duration_minutes",
    "pickup_hour",
    "pickup_dow",
    "is_weekend",
    "PULocationID",
    "DOLocationID",
    "RatecodeID",
    "fare_amount",
    "extra",
    "mta_tax",
    "tolls_amount",
    "improvement_surcharge",
    "congestion_surcharge",
    "Airport_fee",
]


def download(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        print(f"already downloaded {path}")
        return
    print(f"downloading {URL}")
    urllib.request.urlretrieve(URL, path)


def prepare(raw_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_parquet(raw_path)
    before = len(df)
    df = df.loc[df["payment_type"] == 1].copy()  # card trips have reliable tip records
    pre_tip_total = df["total_amount"] - df["tip_amount"]
    mask = (
        (df["fare_amount"] > 0)
        & (df["trip_distance"] > 0)
        & (df["trip_distance"] < 200)
        & (pre_tip_total > 0)
        & (df["tip_amount"] >= 0)
    )
    df = df.loc[mask].copy()
    pre_tip_total = pre_tip_total.loc[mask]
    tip_pct = df["tip_amount"] / pre_tip_total
    df = df.loc[(tip_pct >= 0) & (tip_pct <= 1.0)].copy()
    tip_pct = tip_pct.loc[df.index]

    pickup = pd.to_datetime(df["tpep_pickup_datetime"])
    dropoff = pd.to_datetime(df["tpep_dropoff_datetime"])
    df["duration_minutes"] = (dropoff - pickup).dt.total_seconds() / 60
    df = df.loc[(df["duration_minutes"] > 0) & (df["duration_minutes"] < 240)].copy()
    pickup = pickup.loc[df.index]
    tip_pct = tip_pct.loc[df.index]

    df["pickup_hour"] = pickup.dt.hour.astype(int)
    df["pickup_dow"] = pickup.dt.dayofweek.astype(int)
    df["is_weekend"] = (df["pickup_dow"] >= 5).astype(int)
    for col in ["PULocationID", "DOLocationID", "RatecodeID"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    for col in FEATURES:
        if col not in {"PULocationID", "DOLocationID", "RatecodeID", "pickup_hour", "pickup_dow", "is_weekend"}:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["high_tip"] = (tip_pct >= 0.20).astype(int)
    df["pickup_datetime"] = pickup

    keep = FEATURES + ["high_tip", "pickup_datetime"]
    df = df[keep].dropna()
    train = df.loc[df["pickup_datetime"] < pd.Timestamp("2024-01-25")].copy()
    test = df.loc[df["pickup_datetime"] >= pd.Timestamp("2024-01-25")].copy()
    print(f"rows raw={before:,} clean={len(df):,} train={len(train):,} test={len(test):,}")
    print(f"train positive rate={train['high_tip'].mean():.3f}; test positive rate={test['high_tip'].mean():.3f}")
    return train, test


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-rows", type=int, default=20_000)
    args = parser.parse_args()
    raw_path = RAW / "yellow_tripdata_2024-01.parquet"
    download(raw_path)
    train, test = prepare(raw_path)
    if len(test) > args.test_rows:
        test = test.sample(args.test_rows, random_state=0).sort_values("pickup_datetime")
    PREPARED.mkdir(parents=True, exist_ok=True)
    train.drop(columns=["pickup_datetime"]).to_parquet(PREPARED / "train.parquet", index=False)
    test.drop(columns=["pickup_datetime"]).to_parquet(PREPARED / "test.parquet", index=False)
    print(f"wrote {PREPARED / 'train.parquet'} and {PREPARED / 'test.parquet'}")


if __name__ == "__main__":
    main()
