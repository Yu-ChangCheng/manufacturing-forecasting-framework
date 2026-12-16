import numpy as np
import pandas as pd
import pytest

from mfg_forecast.core import croston_sba
from mfg_forecast.diagnostics import (
    replay_window,
    add_error_z_scores,
    add_future_intervals,
    add_prequential_intervals,
    compare_item_errors,
    demand_profiles,
    paired_directional_misses,
)


def test_replay_reveals_only_selected_actual_at_a_multi_month_lead():
    dates = pd.date_range("2025-01-01", periods=5, freq="MS")
    chart = pd.DataFrame({"Actual": [10, 12, 14, 16, 18], "Forest": [11.] * 5}, index=dates)
    pending = replay_window(chart, dates[1], dates[3], reveal_actual=False)
    revealed = replay_window(chart, dates[1], dates[3], reveal_actual=True)
    assert pending.index.equals(dates[:4])
    assert pending.Actual.dropna().tolist() == [10, 12]
    assert revealed.Actual.dropna().tolist() == [10, 12, 16]
    assert revealed.Forest.equals(pending.Forest)
    assert chart.Actual.tolist() == [10, 12, 14, 16, 18]


def test_item_tradeoffs_use_only_paired_months_and_keep_both_directions():
    targets = pd.date_range("2025-01-01", periods=3, freq="MS")
    rows = pd.DataFrame({"item_id": "A", "origin_month": targets - pd.DateOffset(months=1),
                         "target_month": targets, "actual_qty": [10., 0., 100.],
                         "model": "naive", "forecast_qty": [4., 6., 1.]})
    candidate = rows.iloc[:2].assign(model="ridge", forecast_qty=[9., 10.])
    totals, n = paired_directional_misses(pd.concat([candidate, rows]), "naive", "ridge")
    assert n == 2
    assert totals.loc["naive"].tolist() == [6., 6.]
    assert totals.loc["ridge"].tolist() == [1., 10.]
    assert (totals.below + totals.above).idxmin() == "ridge"
    assert (totals.below + 3*totals.above).idxmin() == "naive"
    assert paired_directional_misses(rows, "naive", "ridge")[1] == 0
    assert paired_directional_misses(rows.iloc[:0], "naive", "ridge")[1] == 0


def test_error_z_uses_closed_same_item_method_and_lead_only():
    origins = pd.date_range("2024-01-01", periods=7, freq="MS")
    rows = pd.DataFrame({"origin_month": origins, "target_month": origins + pd.DateOffset(months=2),
                         "item_id": "A", "model": "ridge", "forecast_qty": 10.,
                         "actual_qty": [6, 8, 10, 12, 14, 999, 18]})
    other = rows.assign(actual_qty=500.)
    mixed = pd.concat([rows, other.assign(item_id="B"), other.assign(model="other"),
                       other.assign(target_month=origins + pd.DateOffset(months=1))]).sample(frac=1, random_state=8)
    result = add_error_z_scores(mixed)
    assert result.index.equals(mixed.index)
    subset = result[(result.item_id == "A") & (result.model == "ridge")
                    & (result.target_month == result.origin_month + pd.DateOffset(months=2))].sort_values("target_month")
    assert subset.error_history_n.tolist() == [0, 0, 1, 2, 3, 4, 5]
    assert subset.error_z.iloc[:-1].isna().all()
    assert subset.error_z.iloc[-1] == pytest.approx(8 / np.sqrt(10))
    assert result[result.item_id == "B"].error_z.isna().all()
    with pytest.raises(ValueError, match="one row"):
        add_error_z_scores(pd.concat([rows, rows]))


def test_item_comparison_uses_matched_forecasts_and_absolute_errors():
    rows = pd.DataFrame([
        ("a", 1, 2, "seasonal_naive", 12, 10), ("a", 1, 2, "ridge", 11, 10),
        ("a", 2, 3, "seasonal_naive", 8, 10), ("a", 2, 3, "ridge", 9, 10),
        ("a", 3, 4, "ridge", 100, 0), ("b", 1, 2, "seasonal_naive", 0, 0),
        ("b", 1, 2, "ridge", 3, 0),
    ], columns=["item_id", "origin_month", "target_month", "model", "forecast_qty", "actual_qty"])
    items = compare_item_errors(rows, "ridge").set_index("item_id")
    assert items.loc["a", ["forecasts", "absolute_error", "signed_error", "improvement"]].tolist() == [2, 2, 0, 2]
    assert items.loc["b", "improvement"] == -3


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
                "target_month": month + pd.DateOffset(months=1),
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


def test_three_month_ranges_wait_for_actuals_and_ignore_future_changes():
    origins = pd.date_range("2025-01-01", periods=6, freq="MS")
    history = pd.DataFrame({
        "model": "forest", "origin_month": origins,
        "target_month": origins + pd.DateOffset(months=3),
        "forecast_qty": 10., "actual_qty": [11., 13., 19., 20., 21., 22.],
    }).sample(frac=1, random_state=7)
    result = add_prequential_intervals(history, min_calibration=2).sort_values("origin_month")
    assert result["interval_calibration_n"].tolist() == [0, 0, 0, 1, 2, 3]
    assert result["interval_upper"].iloc[:4].isna().all()
    assert result["interval_upper"].iloc[4:].tolist() == [13., 19.]

    # As of May, the January and February errors are known, including May's actual.
    cutoff = pd.Timestamp("2025-05-01")
    changed = history.copy()
    changed.loc[changed["target_month"] > cutoff, "actual_qty"] = 10000.
    future = history.drop(columns="actual_qty")
    ranges = add_future_intervals(changed, future, min_calibration=2).sort_values("origin_month")
    columns = ["interval_lower", "interval_upper", "interval_calibration_n"]
    pd.testing.assert_frame_equal(ranges.iloc[:5][columns], result.iloc[:5][columns])
    assert ranges.iloc[5]["interval_upper"] > result.iloc[5]["interval_upper"]


def test_historical_ranges_require_observation_dates():
    history = pd.DataFrame({
        "model": ["a"], "origin_month": ["2025-01-01"], "forecast_qty": [5], "actual_qty": [6],
    })
    with pytest.raises(ValueError, match="target_month"):
        add_prequential_intervals(history)
