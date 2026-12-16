import pandas as pd

from mfg_forecast.selection import check_models, guided_models


def forecasts(errors, horizon=1):
    origins = pd.date_range("2023-01-01", periods=len(errors["naive"]), freq="MS")
    return pd.DataFrame([
        (origin, origin + pd.DateOffset(months=horizon), "part", name, 10 + miss, 10)
        for name, misses in errors.items() for origin, miss in zip(origins, misses)
    ], columns=["origin_month", "target_month", "item_id", "model", "forecast_qty", "actual_qty"])


def test_guide_checks_locked_challenger_against_saved_forecast():
    rows = forecasts({"naive": [6] * 6, "seasonal_naive": [5] * 3 + [0] * 3,
                      "ridge": [1] * 3 + [2, 2, 5], "external_benchmark": [4] * 6})
    result = check_models(rows)
    assert (result.candidate, result.choice, result.reference) == ("ridge", "ridge", "external_benchmark")
    assert list(result.gain) == [2, 2, -1]
    assert result.gain_without_best_month == 1


def test_remove_best_month_can_reverse_a_majority_win():
    rows = forecasts({"naive": [10] * 6, "seasonal_naive": [20] * 6,
                      "ridge": [2] * 3 + [0, 9, 15]})
    result = check_models(rows)
    assert result.pilot
    assert result.gain_without_best_month == -4


def test_one_large_win_is_insufficient_and_ties_keep_reference():
    for later in [[0, 11, 11], [10, 10, 10]]:
        result = check_models(forecasts({"naive": [10] * 6, "seasonal_naive": [1] * 3 + later}))
        assert result.choice == "seasonal_naive"
        # Make the simple rule the reference and give the challenger one large win.
        result = check_models(forecasts({"naive": [10] * 6, "seasonal_naive": [20] * 6,
                                         "ridge": [1] * 3 + later}))
        assert result.choice == "naive"


def test_longer_horizon_excludes_unobservable_selection_results():
    rows = forecasts({"naive": [4] * 8, "seasonal_naive": [2] * 3 + [100] * 5}, horizon=3)
    result = check_models(rows)
    assert result.reference == "seasonal_naive"
    assert len(result.selection_months) == 3
    assert result.selection_months.max() == result.errors.index.min() - pd.DateOffset(months=3)
    assert check_models(rows.loc[rows.origin_month > rows.origin_month.min()]) is None


def test_guided_models_only_include_trainable_methods():
    assert guided_models(pd.Series([31]), 6, 2) == ["croston_sba"]
    assert "ridge" in guided_models(pd.Series([31]), 6, 1)
    assert "random_forest" not in guided_models(pd.Series([31]), 6, 1)
    assert "random_forest" in guided_models(pd.Series([38]), 6, 1)
