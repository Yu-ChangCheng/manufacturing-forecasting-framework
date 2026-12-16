from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mfg_forecast.core import (
    add_benchmark,
    backtest,
    benchmark_coverage,
    evaluate,
    forecast_at_origin,
    load_history,
    make_synthetic_history,
)


@pytest.fixture
def history(tmp_path: Path) -> pd.DataFrame:
    path = tmp_path / "synthetic.csv"
    make_synthetic_history(path, items=3, months=48)
    return load_history(path)


def test_future_actuals_cannot_change_past_forecast(history: pd.DataFrame):
    origin = pd.Timestamp("2022-12-01")
    original = forecast_at_origin(history, origin, models=("random_forest",))
    changed = history.copy()
    changed.loc[changed["month"] > origin, "quantity"] *= 100
    again = forecast_at_origin(changed, origin, models=("random_forest",))
    pd.testing.assert_frame_equal(original, again)


@pytest.mark.parametrize("horizon", [1, 3, 12])
def test_ridge_models_respect_origin_and_seasonal_alignment(history, horizon):
    # Each item repeats a different cycle exactly, so its seasonal correction is zero.
    history["quantity"] = history["month"].dt.month * history["item_id"].str[-1].astype(int)
    origin = history["month"].unique()[-13]
    models = ("ridge", "seasonal_ridge", "seasonal_naive")
    result = forecast_at_origin(history, origin, horizon, models)
    changed = history.copy()
    changed.loc[changed["month"] > origin, "quantity"] = 9000
    pd.testing.assert_frame_equal(result, forecast_at_origin(changed, origin, horizon, models))
    wide = result.pivot(index="item_id", columns="model", values="forecast_qty")
    np.testing.assert_allclose(wide["seasonal_ridge"], wide["seasonal_naive"])
    assert (wide["ridge"] >= 0).all()


def test_backtest_has_matched_actuals_and_expected_rows(history: pd.DataFrame):
    result = backtest(history, origins=3, models=("naive", "seasonal_naive", "random_forest"))
    assert len(result) == 3 * 3 * 3
    assert (result["target_month"] > result["origin_month"]).all()
    assert result["actual_qty"].notna().all()
    assert result["forecast_qty"].ge(0).all()


def test_benchmark_restricts_models_to_same_observations(history: pd.DataFrame, tmp_path: Path):
    result = backtest(history, origins=3, models=("naive", "random_forest"))
    single = result[result["model"] == "naive"].head(2).copy()
    benchmark = single[["origin_month", "target_month", "item_id", "forecast_qty"]]
    file = tmp_path / "benchmark.csv"
    benchmark.to_csv(file, index=False)
    matched = add_benchmark(result, file)
    assert set(matched["model"]) == {"naive", "random_forest", "external_benchmark"}
    assert matched.groupby("model").size().nunique() == 1
    coverage = benchmark_coverage(result, matched)
    assert list(coverage["available_items"]) == [3, 3, 3]
    assert list(coverage["matched_items"]) == [2, 0, 0]
    assert coverage["target_month"].is_monotonic_increasing


def test_hit_rate_is_not_wape():
    rows = pd.DataFrame({"model": ["example", "example"], "forecast_qty": [80, 150], "actual_qty": [100, 100]})
    result = evaluate(rows).iloc[0]
    assert result["hit_rate_25"] == 0.5
    assert np.isclose(result["wape"], 0.35)


@pytest.mark.parametrize("actual,forecast,expected", [
    ([8, 12], [8, 12], 1), ([8, 12], [10, 10], 0), ([8, 12], [12, 8], -3),
    ([8], [8], np.nan), ([8, 8], [8, 8], np.nan), ([0, 0], [5, 7], np.nan),
])
def test_r2_uses_scored_actuals_and_preserves_undefined(actual, forecast, expected):
    rows = pd.DataFrame({"model": "model", "actual_qty": actual, "forecast_qty": forecast})
    assert np.isclose(evaluate(rows).iloc[0].r2, expected, equal_nan=True)


def test_missing_month_is_rejected(tmp_path: Path):
    path = tmp_path / "incomplete.csv"
    pd.DataFrame({"month": ["2025-01-01", "2025-03-01"], "item_id": ["A", "A"], "quantity": [1, 2]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing month"):
        load_history(path)

