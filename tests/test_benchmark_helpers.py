from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_scale_benchmark.py"
spec = importlib.util.spec_from_file_location("run_scale_benchmark", SCRIPT)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def test_over_budget_without_cap_never_skips() -> None:
    assert bench.over_budget(None, None) is False
    assert bench.over_budget(5_000_000.0, None) is False


def test_over_budget_with_cap() -> None:
    assert bench.over_budget(1_000_000.0, 2_500_000.0) is False
    assert bench.over_budget(3_000_000.0, 2_500_000.0) is True


def test_unknown_quote_is_skipped_when_capped() -> None:
    assert bench.over_budget(None, 2_500_000.0) is True


def test_sample_train_keeps_full_frame_when_rows_exceed_size() -> None:
    frame = pd.DataFrame({"high_tip": [0, 1] * 10, "x": range(20)})
    assert len(bench.sample_train(frame, 50, seed=0)) == 20
    part = bench.sample_train(frame, 10, seed=0)
    assert len(part) == 10
    assert part["high_tip"].mean() == 0.5


def test_estimate_returns_none_on_client_error(monkeypatch) -> None:
    def boom(*args, **kwargs):
        raise RuntimeError("no token")

    monkeypatch.setattr(bench.tabpfn_client, "estimate_cost", boom)
    frame = pd.DataFrame({"x": [1.0, 2.0]})
    assert bench.estimate_tabpfn_cost(frame, frame) is None


def test_over_row_limit():
    assert bench.over_row_limit(1_736_579, 1_000_000)
    assert not bench.over_row_limit(1_000_000, 1_000_000)
    assert not bench.over_row_limit(5_000_000, None)


def test_tabpfn_models_include_35():
    assert bench.TABPFN_MODELS["tabpfn35"] == ("v3.5_default", "v3.5")
    assert bench.TABPFN_MODELS["tabpfn4"] == ("v4_default", "v4")
