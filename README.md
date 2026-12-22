# TabPFN-4 Scale Atlas

**[Change the context budget](https://himanshu748.github.io/tabpfn-workshop/atlas/#lab)** · Interactive replay using recorded results. No API key required.

**[▶ Play the 27-second demo](https://himanshu748.github.io/tabpfn-workshop/atlas/)** · [Full walkthrough on YouTube](https://youtu.be/VHnL5KlhOyY)

[![CI](https://github.com/himanshu748/tabpfn4-scale-atlas/actions/workflows/ci.yml/badge.svg)](https://github.com/himanshu748/tabpfn4-scale-atlas/actions/workflows/ci.yml)

Advent of TabPFN-4, Door 1 (Go Big with TabPFN-4).

Does TabPFN-4 still help when the training context is a whole month of real data, or is a small sample enough? This repo answers that on NYC Yellow Taxi tipping with **1,736,579 training rows in a single TabPFN-4 context**, against smaller samples, a constant baseline and LightGBM trained on the same rows, with every token measured.

## Headline

| | TabPFN-4, 100k rows | LightGBM, all 1,736,579 rows | TabPFN-3.5, 1M rows (near its cap) | TabPFN-4, all 1,736,579 rows |
|---|---:|---:|---:|---:|
| ROC AUC | **0.7972** | 0.7957 | 0.8010 | **0.8030** |
| fit + predict | 6.0 s | 18.5 s | 1,592.4 s | 100.8 s |
| TabPFN tokens (measured) | 35,900 | 0 | 2,049,087 | 2,049,087 |

- **TabPFN-4 on a 100k-row sample beats LightGBM trained on all 1.74M rows** (0.7972 vs 0.7957 ROC AUC), on the same temporally held-out test week.
- **Full-month context is the best model measured**, +0.0073 ROC AUC over full-data LightGBM, in 101 seconds from a 4-vCPU CI runner.
- **But the curve is flat past 500k rows.** Going from 500k to 1.74M context adds only +0.0003 ROC AUC for 3.8x the tokens and 3.7x the time. For this task, about 500k rows buys nearly all of what scale can give.
- **TabPFN-3.5 cannot take the full month.** The server caps it at 1,100,000 training rows, so the full run was refused before upload at zero cost. At 1M rows it reached 0.8010, below TabPFN-4 at 500k (0.8027), and took 26.5 minutes against TabPFN-4's 101 seconds for the whole month at the same token cost.
- **Measured cost equals the server quote** on every clean run, after fixing a bug that billed each prediction twice (details below).

**Video:** [TabPFN-4 at 400k rows: does scale still help?](https://youtu.be/G9YtF5xTdlc) (recorded for the first-week cohort, before the full-month run)

## Dataset and task

Source: NYC TLC Yellow Taxi trip records, January 2024 (`yellow_tripdata_2024-01.parquet`).

Two cohorts of cleaned card-paid trips, each with a temporally separated test set:

- **full month:** train January 1–24, 2024 (**1,736,579 rows**); test a 20,000-row sample of January 25–31
- **first week:** train January 1–6, 2024 (**399,656 rows**); test 20,000 rows from January 7
- **task:** predict whether the rider tips at least 20% of the pre-tip total
- **features:** pickup/dropoff zones, pickup time, trip duration, distance, passenger count, fare components, tolls, taxes, and surcharges
- **leakage controls:** `total_amount` is excluded because it contains the tip; only card-paid trips are used because cash tips are not reliably recorded

## Full-month results (1,736,579-row context)

A second, larger cohort uses all of January 2024: train on cleaned card-paid trips from January 1–24 (**1,736,579 rows**) and test on a 20,000-row sample from January 25–31. It uses a different test window from the first-week table above, so compare within a table, not across tables.

These rows come from `results/scale_month.jsonl`, run on December 16 and 17, 2026 by the `tabpfn-run` GitHub Actions workflow (4 vCPU, 16.8 GB GitHub-hosted runner, no GPU). The 25k, 100k and 500k rows reproduce the earlier month rows in `results/scale_benchmark.jsonl` to every printed digit, so the metrics are stable across two separate runs with the same split and seed.

| train rows in context | model | accuracy | balanced accuracy | ROC AUC | fit+predict time | quote (tokens) | measured (tokens) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 25,000 | constant | 0.5644 | 0.5000 | 0.5000 | 0 s | | 0 |
| 25,000 | LightGBM | 0.7260 | 0.7239 | 0.7652 | 0.74 s | | 0 |
| 25,000 | **TabPFN-4** | **0.7537** | **0.7583** | **0.7904** | 3.89 s | 12,000 | 12,000 † |
| 100,000 | LightGBM | 0.7469 | 0.7487 | 0.7828 | 1.56 s | | 0 |
| 100,000 | **TabPFN-4** | **0.7565** | **0.7616** | **0.7972** | 5.98 s | 35,900 | 35,900 |
| 500,000 | LightGBM | 0.7554 | 0.7589 | 0.7935 | 5.35 s | | 0 |
| 500,000 | **TabPFN-4** | **0.7580** | **0.7630** | **0.8027** | 27.03 s | 541,854 | 541,854 |
| **1,736,579 (full train)** | LightGBM | 0.7554 | 0.7594 | 0.7957 | 18.52 s | | 0 |
| **1,736,579 (full train)** | **TabPFN-4** | **0.7595** | **0.7646** | **0.8030** | 100.79 s | 2,049,087 | 2,049,087 |
| 100,000 | TabPFN-3.5 | 0.7561 | 0.7610 | 0.7949 | 31.75 s | 35,900 | 35,900 |
| 1,000,000 | TabPFN-3.5 | 0.7590 | 0.7641 | 0.8010 | 1,592.39 s | 2,049,087 | 2,049,087 |
| 1,736,579 (full train) | TabPFN-3.5 | refused: above its 1,100,000-row training cap | | | | | 0 |

† The raw usage delta stored for the 25k row is 259,200. A Thinking job in another repo started in the same minute and the service reserved its 247,200-token quote inside this window; 259,200 − 247,200 = 12,000, which matches the quote and the 1x pattern of the other two rows.

![Full-month scale curves](docs/assets/scale_month_curves.png)

What the month curve says:

1. **TabPFN-4 leads LightGBM at every size**: +0.025 ROC AUC at 25k, +0.014 at 100k, +0.009 at 500k and +0.007 at the full 1.74M rows. The gap narrows as LightGBM gets more data, but it never closes.
2. **Sample efficiency is the real story.** TabPFN-4 with 100k rows (0.7972) already beats LightGBM with all 1.74M rows (0.7957), and TabPFN-4 with 25k rows (0.7904) beats LightGBM with 100k rows (0.7828).
3. **TabPFN-4 saturates around 500k rows here.** ROC AUC goes 0.7904 → 0.7972 → 0.8027 → 0.8030. The last step costs 1,507,233 more tokens and 74 more seconds for +0.0003.
4. **Most of the edge is ranking, not thresholded accuracy.** At full context the accuracy gap is +0.0041 and the ROC AUC gap is +0.0073.
5. **Hosted full-month inference is practical.** The full run took 3.1 s to upload/fit and 97.7 s to predict 20,000 rows, from a CI runner with no GPU.

### TabPFN-3.5 on the same split

Added on December 22, with the same seed, the same sampled training rows and the same 20,000 test trips, through `model_path="v3.5_default"` from the same 4-vCPU runner.

- **Same size, TabPFN-4 is a little better and much faster.** At 100k rows TabPFN-4 scored 0.7972 against 0.7949 in 6.0 s against 31.7 s, for the same 35,900 tokens.
- **TabPFN-3.5's largest context loses to half of TabPFN-4's.** TabPFN-3.5 at 1M rows (0.8010) is below TabPFN-4 at 500k rows (0.8027), which cost 541,854 tokens and 27 s instead of 2,049,087 tokens and 26.5 minutes.
- **Only TabPFN-4 can see the whole month.** The server reported a 1,100,000-row training cap for TabPFN-3.5, so the script recorded the 1,736,579-row request as `over_row_limit` instead of sending it. TabPFN-4 at full context reached 0.8030, +0.0020 over TabPFN-3.5's best, 16x faster at the same token cost.
- **What this does not show.** The +0.0020 gap is from one split and one seed. Almost all of the speed gap is server-side predict time (1,589 s for TabPFN-3.5 at 1M rows), which can depend on how busy the service is. Treat it as one measurement, not a benchmark of the two models.

The two token figures at 1M (TabPFN-3.5) and 1.74M (TabPFN-4) rows are equal because the server quoted both at 2,049,087. The rows that reach that price differ, so it looks like a pricing tier rather than a per-row rate.

The full-train run was quoted at 2,049,087 tokens on December 16, when only 1,627,195 of the 5M daily tokens were left, so it waited for the 00:00 UTC daily reset instead of being forced. It ran at 01:23 UTC on December 17 and cost exactly the quote.

**Cost accounting.** Each new TabPFN row stores the server's pre-run quote (`estimated_cost`) next to the measured usage change (`actual_cost_delta`), and the workflow logs the account's usage before and after every request in `results/usage_log.jsonl` and every quote in `results/cost_estimates.jsonl`. A usage delta is measured, but another job on the same account can land inside its window, as the 25k footnote shows.

**A billing bug the quotes exposed.** The original script called `predict_proba()` and then `predict()`, which the service bills as two full predictions. The earlier month rows cost exactly twice their quotes (24,000 vs 12,000 at 25k, 71,800 vs 35,900 at 100k, 1,083,708 vs 541,854 at 500k). The script now thresholds the probabilities instead, so the new rows cost exactly their quotes and the 500k run took 27 s instead of 54 s with identical metrics. The earlier rows stay in `results/scale_benchmark.jsonl` unchanged.

## First-week cohort (earlier entry)

The original entry used the complete first week of January as a smaller, fully bounded cohort. Its numbers are kept as they were measured.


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

![First-week scale curves](docs/assets/scale_week_curves.png)

### What the first-week curve says

1. **TabPFN-4 beats LightGBM at every scale tested.** The margin is largest at 25k rows (+0.027 ROC AUC) and still present with the full 399,656-row context (+0.008 ROC AUC).
2. **More context helps TabPFN-4, but with diminishing returns.** ROC AUC rises from 0.7801 at 25k to 0.7876 at 399,656 rows.
3. **LightGBM catches up as data grows.** It remains much faster locally, so TabPFN-4 is not the right default when milliseconds or large batch cost dominate.
4. **Full-context prediction is practical here.** The full run finished in under a minute on a CPU-only client because training/inference is hosted by the TabPFN service.

Estimated service cost for the full 399,656-row / 20,000-row prediction run was about **356k tokens** under the v4 pricing estimator. The raw usage delta stored in `results/scale_week.jsonl` is 712,954, almost exactly twice that, because the script at the time made two hosted prediction calls per run (see "A billing bug the quotes exposed" below). With the fix, the same run should cost about the quote.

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

# 3. TabPFN-3.5 on the same split; the full month is recorded as over_row_limit at zero cost
uv run python scripts/run_scale_benchmark.py --models tabpfn35 \
  --rows 100000 1000000 2000000 \
  --train-file data/prepared/train.parquet \
  --test-file data/prepared/test.parquet \
  --dataset-name nyc-yellow-taxi-2024-01 \
  --max-estimated-tokens 2100000 \
  --out results/scale_month.jsonl

uv run python scripts/summarize_results.py \
  --input results/scale_month.jsonl \
  --output results/scale_month_summary.csv \
  --figure docs/assets/scale_month_curves.png
```

`--rows 2000000` is clipped to the available training rows, so it means "the full train month". Completed runs are skipped on re-run, so an interrupted job can resume.

## Limitations

- One seed and one temporal split are reported. The month-cohort sizes were re-run twice and matched exactly, but that shows determinism, not variance across splits. Margins of +0.0003 (500k vs full) are well inside what a different split could move.
- The 20,000-row test set is a sample of January 25–31; a different week or season could shift the curve.
- Cash tips are missing in the source data, so the task is card-paid tipping behavior rather than all tipping behavior.
- LightGBM is a strong tabular baseline but not a fully tuned AutoML system.

## Development

```bash
uv run pytest -q
uv run ruff check .
```
