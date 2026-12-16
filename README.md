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

Estimated service cost for the full 399,656-row / 20,000-row prediction run was about **356k tokens** under the v4 pricing estimator. The raw usage delta stored in `results/scale_week.jsonl` is 712,954, almost exactly twice that, because the script at the time made two hosted prediction calls per run (see "A billing bug the quotes exposed" below). With the fix, the same run should cost about the quote.

## Full-month results so far

A second, larger cohort uses all of January 2024: train on cleaned card-paid trips from January 1–24 (**1,736,579 rows**) and test on a 20,000-row sample from January 25–31. It uses a different test window from the first-week table above, so compare within a table, not across tables.

These rows come from `results/scale_month.jsonl`, run on December 16, 2026 by the `tabpfn-run` GitHub Actions workflow (4 vCPU GitHub-hosted runner, no GPU). They reproduce the earlier month rows in `results/scale_benchmark.jsonl` to every printed digit, so the metrics are stable across two separate runs with the same split and seed.

| train rows in context | model | accuracy | balanced accuracy | ROC AUC | fit+predict time | quote (tokens) | measured (tokens) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 25,000 | constant | 0.5644 | 0.5000 | 0.5000 | 0 s | | 0 |
| 25,000 | LightGBM | 0.7260 | 0.7239 | 0.7652 | 0.74 s | | 0 |
| 25,000 | **TabPFN-4** | **0.7537** | **0.7583** | **0.7904** | 3.89 s | 12,000 | 12,000 † |
| 100,000 | LightGBM | 0.7469 | 0.7487 | 0.7828 | 1.56 s | | 0 |
| 100,000 | **TabPFN-4** | **0.7565** | **0.7616** | **0.7972** | 5.98 s | 35,900 | 35,900 |
| 500,000 | LightGBM | 0.7554 | 0.7589 | 0.7935 | 5.35 s | | 0 |
| 500,000 | **TabPFN-4** | **0.7580** | **0.7630** | **0.8027** | 27.03 s | 541,854 | 541,854 |
| 1,736,579 (full train) | TabPFN-4 / LightGBM | not run yet | | | | 2,049,087 | |

† The raw usage delta stored for the 25k row is 259,200. A Thinking job in another repo started in the same minute and the service reserved its 247,200-token quote inside this window; 259,200 − 247,200 = 12,000, which matches the quote and the 1x pattern of the other two rows.

![Full-month scale curves](docs/assets/scale_month_curves.png)

On the month cohort TabPFN-4 leads LightGBM on ROC AUC at every measured size (+0.025 at 25k, +0.014 at 100k, +0.009 at 500k), and the gap narrows as LightGBM gets more data. The accuracy gap at 500k is only +0.0026, so most of TabPFN-4's edge there is in ranking (ROC AUC), not in thresholded accuracy.

**Full-train context is still open.** The server quotes 2,049,087 tokens for the full 1,736,579-row context. On December 16 only 1,627,195 of the 5M daily tokens were left when the quote came back, so the run waits for the daily reset rather than being forced.

**Cost accounting.** Each new TabPFN row stores the server's pre-run quote (`estimated_cost`) next to the measured usage change (`actual_cost_delta`), and the workflow logs the account's usage before and after every request in `results/usage_log.jsonl` and every quote in `results/cost_estimates.jsonl`. A usage delta is measured, but another job on the same account can land inside its window, as the 25k footnote shows.

**A billing bug the quotes exposed.** The original script called `predict_proba()` and then `predict()`, which the service bills as two full predictions. The earlier month rows cost exactly twice their quotes (24,000 vs 12,000 at 25k, 71,800 vs 35,900 at 100k, 1,083,708 vs 541,854 at 500k). The script now thresholds the probabilities instead, so the new rows cost exactly their quotes and the 500k run took 27 s instead of 54 s with identical metrics. The earlier rows stay in `results/scale_benchmark.jsonl` unchanged.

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

# 2. the run itself; any TabPFN run quoted above the cap is skipped, not started.
#    The same steps run in GitHub Actions (.github/workflows/tabpfn-run.yml) when
#    .github/run-request.json changes, using the TABPFN_TOKEN repository secret.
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
