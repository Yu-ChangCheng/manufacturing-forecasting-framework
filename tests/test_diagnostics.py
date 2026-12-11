import numpy as np
import pandas as pd

from mfg_forecast.core import croston_sba
from mfg_forecast.diagnostics import (
    add_future_intervals,
    add_prequential_intervals,
    demand_profiles,
)


def test_croston_sba_handles_zero_and_intermittent_series():
    assert croston_sba([0, 0, 0, 0]) == 0
    estimate = croston_sba([0, 10, 0, 0, 12, 0, 11, 0])
    assert 0 < estimate < 12


def test_demand_profiles_distinguish_smooth_and_intermittent():
    months = pd.date_range("2024-01-01", periods=12, freq="MS")
    history = pd.concat([
        pd.DataFrame({"month": months, "item_id": "smooth", "quantity": [10] * 12}),
        pd.DataFrame({"month": months, "item_id": "sporadic", "quantity": [8, 0, 0, 8, 0, 0, 8, 0, 0, 8, 0, 0]}),
    ], ignore_index=True)
    profiles = demand_profiles(history).set_index("item_id")
    assert profiles.loc["smooth", "demand_pattern"] == "smooth"
    assert profiles.loc["sporadic", "demand_pattern"] == "intermittent"
    assert profiles.loc["sporadic", "zero_share"] == 2 / 3


def test_prequential_ranges_never_use_same_origin_actuals():
    rows = []
    for month, errors in zip(pd.date_range("2025-01-01", periods=3, freq="MS"), ([1, 2], [3, 4], [100, 100])):
        for item, error in enumerate(errors):
            rows.append({
                "origin_month": month, "item_id": str(item), "model": "m",
                "forecast_qty": 10.0, "actual_qty": 10.0 + error,
            })
    result = add_prequential_intervals(pd.DataFrame(rows), coverage=0.8, min_calibration=2)
    first = result[result["origin_month"].eq(pd.Timestamp("2025-01-01"))]
    second = result[result["origin_month"].eq(pd.Timestamp("2025-02-01"))]
    third = result[result["origin_month"].eq(pd.Timestamp("2025-03-01"))]
    assert first["interval_lower"].isna().all()
    assert second["interval_upper"].eq(12).all()
    assert third["interval_upper"].eq(14).all()


def test_future_ranges_use_backtest_errors_by_model():
    history = pd.DataFrame({
        "model": ["a"] * 5,
        "forecast_qty": [10, 10, 10, 10, 10],
        "actual_qty": [9, 11, 8, 12, 10],
    })
    future = pd.DataFrame({"model": ["a"], "forecast_qty": [20.0]})
    result = add_future_intervals(history, future, coverage=0.8, min_calibration=5).iloc[0]
    assert result["interval_calibration_n"] == 5
    assert np.isclose(result["interval_lower"], 18)
    assert np.isclose(result["interval_upper"], 22)
