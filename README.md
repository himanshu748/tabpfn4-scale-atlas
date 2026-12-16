# TabPFN-4 Scale Atlas

Does TabPFN-4 still help when the full training context is hundreds of thousands of rows, or is a small sample enough? This repo tests that question on a complete one-week NYC Yellow Taxi cohort and compares full-context TabPFN-4 with smaller samples, a constant baseline, and tuned LightGBM.

**Video:** [TabPFN-4 at 400k rows: does scale still help?](https://youtu.be/G9YtF5xTdlc)

## Dataset and task

Source: NYC TLC Yellow Taxi trip records, January 2024 (`yellow_tripdata_2024-01.parquet`).

To make the cohort bounded and reproducible, the benchmark uses the complete first week of cleaned card-paid trips:

- **train:** January 1–6, 2024 — **399,656 rows**
- **test:** January 7, 2024 — **20,000 rows**, temporally separated
- **task:** predict whether the rider tips at least 20% of the pre-tip total
- **features:** pickup/dropoff zones, pickup time, trip duration, distance, passenger count, fare components, tolls, taxes, and surcharges
- **leakage controls:** `total_amount` is excluded because it contains the tip; only card-paid trips are used because cash tips are not reliably recorded

## Results

Hardware: CPU-only x86_64 Linux runner, 8 vCPUs, 33.6 GB RAM, no GPU. TabPFN-4 used `model_path="v4_default"` through `tabpfn-client`.

| train rows in context | model | accuracy | balanced accuracy | ROC AUC | fit+predict time |
|---:|---|---:|---:|---:|---:|
| 25,000 | constant | 0.5540 | 0.5000 | 0.5000 | 0 s |
| 25,000 | LightGBM | 0.7129 | 0.7106 | 0.7528 | 0.59 s |
| 25,000 | **TabPFN-4** | **0.7460** | **0.7481** | **0.7801** | 6.61 s |
| 100,000 | LightGBM | 0.7371 | 0.7384 | 0.7697 | 0.96 s |
| 100,000 | **TabPFN-4** | **0.7500** | **0.7528** | **0.7841** | 12.96 s |
| **399,656 (full cohort)** | LightGBM | 0.7449 | 0.7469 | 0.7794 | 2.65 s |
| **399,656 (full cohort)** | **TabPFN-4** | **0.7513** | **0.7544** | **0.7876** | 49.31 s |

![Scale curves](docs/assets/scale_week_curves.png)

## What the scaling curve says

1. **TabPFN-4 beats LightGBM at every scale tested.** The margin is largest at 25k rows (+0.027 ROC AUC) and still present with the full 399,656-row context (+0.008 ROC AUC).
2. **More context helps TabPFN-4, but with diminishing returns.** ROC AUC rises from 0.7801 at 25k to 0.7876 at 399,656 rows.
3. **LightGBM catches up as data grows.** It remains much faster locally, so TabPFN-4 is not the right default when milliseconds or large batch cost dominate.
4. **Full-context prediction is practical here.** The full run finished in under a minute on a CPU-only client because training/inference is hosted by the TabPFN service.

Estimated service cost for the full 399,656-row / 20,000-row prediction run was about **356k tokens** under the v4 pricing estimator. Raw usage deltas in `results/scale_week.jsonl` are retained, but they overlap with other experiments and should not be read as clean per-run accounting.

## Full-month results so far

A second, larger cohort uses all of January 2024: train on cleaned card-paid trips from January 1–24 (about 1.74M rows) and test on a 20,000-row sample from January 25–31. These rows were already measured and stored in `results/scale_benchmark.jsonl` / `results/scale_summary.csv`; they use a different test window from the first-week table above, so compare within a table, not across tables.

| train rows in context | model | accuracy | balanced accuracy | ROC AUC | fit+predict time | raw usage delta |
|---:|---|---:|---:|---:|---:|---:|
| 25,000 | constant | 0.5644 | 0.5000 | 0.5000 | 0 s | 0 |
| 25,000 | LightGBM | 0.7260 | 0.7239 | 0.7652 | 0.60 s | 0 |
| 25,000 | **TabPFN-4** | **0.7537** | **0.7583** | **0.7904** | 8.46 s | 24,000 |
| 100,000 | LightGBM | 0.7469 | 0.7487 | 0.7828 | 1.14 s | 0 |
| 100,000 | **TabPFN-4** | **0.7565** | **0.7616** | **0.7972** | 13.16 s | 71,800 |
| 500,000 | LightGBM | 0.7554 | 0.7589 | 0.7935 | 2.51 s | 0 |
| 500,000 | **TabPFN-4** | **0.7580** | **0.7630** | **0.8027** | 54.04 s | 1,083,708 |
| ~1.74M (full train) | TabPFN-4 / LightGBM | not run yet | | | | |

![Full-month scale curves](docs/assets/scale_curves.png)

On the month cohort the pattern repeats: TabPFN-4 leads LightGBM on ROC AUC at every measured size (+0.025 at 25k, +0.014 at 100k, +0.009 at 500k), and the gap narrows as LightGBM gets more data. The accuracy gap at 500k is only +0.0026, so most of TabPFN-4's edge there is in ranking (ROC AUC), not in thresholded accuracy.

**Full-train context is still open.** The whole ~1.74M-row training month has not been run. A rough earlier estimate put it near 2.05M tokens; that number is an estimate, not a measurement, and should be re-quoted with `--estimate-only` right before the run.

**Cost accounting caveat.** "Raw usage delta" is the difference between two `get_api_usage` readings around each run. Other jobs on the same account can land inside that window, so a delta is an upper bound on that run's cost, not clean per-run accounting. New runs also store the server's pre-run quote in `estimated_cost` so measured and estimated cost sit side by side.

## Reproduce

```bash
uv sync
uv run python scripts/prepare_nyc_taxi.py
uv run python scripts/prepare_first_week.py

export TABPFN_TOKEN=...
uv run python scripts/run_scale_benchmark.py \
  --rows 25000 100000 400000 \
  --train-file data/prepared/train_week.parquet \
  --test-file data/prepared/test_week.parquet \
  --dataset-name nyc-yellow-taxi-first-week-2024 \
  --out results/scale_week.jsonl

uv run python scripts/summarize_results.py \
  --input results/scale_week.jsonl \
  --output results/scale_week_summary.csv \
  --figure docs/assets/scale_week_curves.png
```

Full month, with a budget check first (the quote endpoint sends only table shapes and consumes no quota):

```bash
# 1. current usage plus a server quote for each context size
uv run python scripts/run_scale_benchmark.py \
  --rows 25000 100000 500000 2000000 \
  --train-file data/prepared/train.parquet \
  --test-file data/prepared/test.parquet \
  --estimate-only

# 2. the run itself; any TabPFN run quoted above the cap is skipped, not started
uv run python scripts/run_scale_benchmark.py \
  --rows 25000 100000 500000 2000000 \
  --train-file data/prepared/train.parquet \
  --test-file data/prepared/test.parquet \
  --dataset-name nyc-yellow-taxi-2024-01 \
  --max-estimated-tokens 2500000 \
  --out results/scale_month.jsonl

uv run python scripts/summarize_results.py \
  --input results/scale_month.jsonl \
  --output results/scale_month_summary.csv \
  --figure docs/assets/scale_month_curves.png
```

`--rows 2000000` is clipped to the available training rows, so it means "the full train month". Completed runs are skipped on re-run, so an interrupted job can resume.

## Limitations

- The headline table is one week of taxi data. The full-month cohort is measured only up to 500,000 context rows; the full ~1.74M-row context has not been run yet.
- One seed/split is reported. The direction is consistent across sample sizes, but exact margins will move.
- Cash tips are missing in the source data, so the task is card-paid tipping behavior rather than all tipping behavior.
- LightGBM is a strong tabular baseline but not a fully tuned AutoML system.

## Development

```bash
uv run pytest -q
uv run ruff check .
```
