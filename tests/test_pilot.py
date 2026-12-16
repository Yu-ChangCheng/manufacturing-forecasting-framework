from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mfg_forecast.pilot import pilot_sheet, read_pilot, score_pilot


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
