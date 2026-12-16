from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mfg_forecast.pilot import pilot_sheet, read_pilot, score_pilot, summarize_cycles


def example():
    path = Path(__file__).resolve().parents[1] / "examples" / "packaging_pilot.csv"
    return pd.read_csv(path, dtype="string", keep_default_na=False)


def test_archived_forecasts_and_partial_review_round_trip():
    source = example()
    future = pd.concat([
        source[["origin_month", "target_month", "item_id"]].assign(
            model=source[f"{role}_method"], forecast_qty=source[f"{role}_qty"].astype(float))
        for role in ["reference", "challenger"]
    ])
    plan = pilot_sheet(future, "seasonal_naive", "ridge", "Fictional exercise")
    plan["item_id"] = ["001", "NA"]
    plan["actual_qty"] = [0, np.nan]
    partial = score_pilot(plan)
    assert partial.error_reduction.iat[0] == -30
    assert pd.isna(partial.error_reduction.iat[1])
    saved = pd.read_csv(StringIO(partial.to_csv(index=False)), dtype="string", keep_default_na=False)
    saved.loc[1, "actual_qty"] = "62"
    saved.loc[0, "error_reduction"] = "9999"
    completed = score_pilot(saved)
    assert completed.item_id.tolist() == ["001", "NA"]
    assert completed.error_reduction.tolist() == [-30, -12]
    external = pilot_sheet(future, "external_benchmark", "ridge", "Private example")
    with pytest.raises(ValueError, match="reference_qty"):
        read_pilot(external)


def test_teaching_example_reports_opposite_item_results():
    review = score_pilot(example())
    assert review.reference_error.sum() == 28
    assert review.challenger_error.sum() == 18
    assert review.error_reduction.tolist() == [22, -12]


@pytest.mark.parametrize(("col", "value"), [
    ("item_id", "Carton A"), ("actual_qty", "-1"), ("actual_qty", "oops"),
    ("order_qty", "inf"), ("rush_orders", "1.5"), ("target_month", "2025-12-02"),
    ("origin_month", "2025-12-01"), ("reference_method", "ridge"),
])
def test_invalid_pilot_rows_are_rejected(col, value):
    sheet = example()
    sheet.loc[1, col] = value
    with pytest.raises(ValueError):
        read_pilot(sheet)

def next_cycle():
    return example().assign(origin_month="2025-12-01", target_month="2026-01-01")


def test_repeated_cycles_score_only_reported_pairs_and_reconcile_error_direction():
    pending = next_cycle()
    pending.loc[1, ["actual_qty", "closing_stock", "rush_orders"]] = ""
    results = summarize_cycles([pending, example()])
    assert results.complete.tolist() == [True, False]
    assert results.scored.tolist() == [2, 1]
    assert results.units_avoided.tolist() == [10, 22]
    assert results.challenger_over.tolist() == [4, 4]
    assert results.challenger_under.tolist() == [14, 0]
    assert results.rush_orders.iloc[0] == 1
    assert pd.isna(results.rush_orders.iloc[1])
    assert pd.isna(results.closing_stock.iloc[1])
    assert results.closing_stock_reported.tolist() == [2, 1]
    assert results.lead_months.tolist() == [1, 1]


def test_an_unreported_month_is_distinct_from_zero_demand():
    pending = next_cycle().assign(actual_qty="")
    summary = summarize_cycles([pending, example().assign(actual_qty="0")])
    assert summary.scored.tolist() == [2, 0]
    assert pd.notna(summary.reference_error.iloc[0])
    assert pd.isna(summary.units_avoided.iloc[1])


@pytest.mark.parametrize(("sheet", "message"), [
    (example(), "same target month"),
    (next_cycle().assign(origin_month="2025-11-01"), "forecast lead"),
    (next_cycle().assign(challenger_method="random_forest"), "same two methods"),
])
def test_repeated_cycles_reject_incomparable_or_duplicate_reviews(sheet, message):
    with pytest.raises(ValueError, match=message):
        summarize_cycles([example(), sheet])


def test_public_replay_monthly_scores_match_all_item_rows():
    root = Path(__file__).resolve().parents[1] / "docs/car-parts-replay"
    panel = pd.read_csv(root / "forecasts.csv.gz")
    assert not panel.duplicated(["item_id", "target_month"]).any()
    assert len(panel) == 2674 * 12
    assert (pd.to_datetime(panel.origin_month) + pd.DateOffset(months=1) == pd.to_datetime(panel.target_month)).all()
    monthly = pd.read_csv(root / "monthly.csv").set_index(["target_month", "method"])
    for method in ("naive", "ridge", "croston_sba", "zero"):
        signed = panel[method] - panel.actual_qty
        totals = monthly.xs(method, level="method")
        assert totals.pairs.eq(2674).all()
        np.testing.assert_allclose(totals.over, signed.clip(lower=0).groupby(panel.target_month).sum())
        np.testing.assert_allclose(totals.under, (-signed).clip(lower=0).groupby(panel.target_month).sum())
        np.testing.assert_allclose(totals.absolute_error, totals.over + totals.under)
