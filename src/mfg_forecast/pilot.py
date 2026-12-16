"""One planning cycle, from a dated pair of forecasts to observed outcomes."""

import numpy as np
import pandas as pd


PLAN_FIELDS = ["data_source", "origin_month", "target_month", "item_id", "reference_method", "reference_qty",
               "challenger_method", "challenger_qty", "order_qty"]
OUTCOMES = ["actual_qty", "rush_orders", "closing_stock"]


def pilot_sheet(future: pd.DataFrame, reference: str, challenger: str, source: str) -> pd.DataFrame:
    """Prepare the selected pair. A team's next forecast must be supplied by the buyer."""
    quantities = future.pivot(index=["origin_month", "target_month", "item_id"],
                              columns="model", values="forecast_qty")
    sheet = quantities.index.to_frame(index=False)
    sheet["data_source"] = source
    sheet["reference_method"] = reference
    sheet["reference_qty"] = np.nan if reference == "external_benchmark" else quantities[reference].to_numpy()
    sheet["challenger_method"] = challenger
    sheet["challenger_qty"] = quantities[challenger].to_numpy()
    sheet["order_qty"] = np.nan
    return sheet[PLAN_FIELDS]


def read_pilot(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate one cycle without treating pending outcomes as zero or trusting saved scores."""
    missing = set(PLAN_FIELDS) - set(frame)
    if missing:
        raise ValueError("Choose the pilot sheet. Missing columns: " + ", ".join(sorted(missing)))
    sheet = frame.reindex(columns=PLAN_FIELDS + OUTCOMES).copy()
    if sheet.empty:
        raise ValueError("The pilot sheet needs at least one item.")
    for col in ["data_source", "item_id", "reference_method", "challenger_method"]:
        sheet[col] = sheet[col].astype("string").str.strip()
        if sheet[col].fillna("").eq("").any():
            raise ValueError(f"Fill in every {col}.")
    if sheet["item_id"].duplicated().any():
        raise ValueError("Use one row per item in a single planning cycle.")
    if sheet["data_source"].nunique() != 1:
        raise ValueError("Review one data source at a time.")
    for col in ["origin_month", "target_month"]:
        dates = pd.to_datetime(sheet[col], format="%Y-%m-%d", errors="coerce")
        if dates.isna().any() or dates.nunique() != 1 or not dates.dt.is_month_start.all():
            raise ValueError(f"Use one first-of-month date in {col} for the entire sheet.")
        sheet[col] = dates.dt.strftime("%Y-%m-%d")
    if sheet["target_month"].iat[0] <= sheet["origin_month"].iat[0]:
        raise ValueError("The forecast month must come after the last known month.")
    if (sheet[["reference_method", "challenger_method"]].drop_duplicates().shape[0] != 1
            or sheet["reference_method"].iat[0] == sheet["challenger_method"].iat[0]):
        raise ValueError("Use the same two distinct methods for every item in the sheet.")
    for col in ["reference_qty", "challenger_qty", "order_qty", *OUTCOMES]:
        values = sheet[col].astype("string").str.strip().replace("", pd.NA)
        numeric = pd.to_numeric(values, errors="coerce").astype(float)
        if (values.notna() & ~np.isfinite(numeric)).any() or numeric.lt(0).any():
            raise ValueError(f"Use finite, nonnegative numbers in {col}.")
        if col in ("reference_qty", "challenger_qty") and numeric.isna().any():
            raise ValueError(f"Fill in every {col} before saving the pilot sheet.")
        if col == "rush_orders" and numeric.dropna().mod(1).ne(0).any():
            raise ValueError("Rush orders must be whole counts.")
        sheet[col] = numeric
    return sheet


def score_pilot(frame: pd.DataFrame) -> pd.DataFrame:
    sheet = read_pilot(frame)
    for method in ["reference", "challenger"]:
        sheet[f"{method}_error"] = (sheet[f"{method}_qty"] - sheet["actual_qty"]).abs()
    sheet["error_reduction"] = sheet["reference_error"] - sheet["challenger_error"]
    return sheet


def summarize_cycles(sheets) -> pd.DataFrame:
    """Compare one saved sheet per target month. Keep partial rows visible for follow-up."""
    months = []
    for sheet in sheets:
        rows = score_pilot(sheet)
        first = rows.iloc[0]
        horizon = pd.Period(first.target_month, freq="M").ordinal - pd.Period(first.origin_month, freq="M").ordinal
        scored = rows.dropna(subset=["actual_qty"])
        result = dict(target_month=first.target_month, data_source=first.data_source, lead_months=horizon,
                      reference=first.reference_method, challenger=first.challenger_method,
                      items=len(rows), scored=len(scored))
        for role in ("reference", "challenger"):
            error = scored[f"{role}_qty"] - scored.actual_qty
            result[f"{role}_over"] = error.clip(lower=0).sum(min_count=1)
            result[f"{role}_under"] = (-error).clip(lower=0).sum(min_count=1)
            result[f"{role}_error"] = scored[f"{role}_error"].sum(min_count=1)
        for field in ("rush_orders", "closing_stock"):
            result[field + "_reported"] = rows[field].count()
            result[field] = rows[field].sum(min_count=len(rows))
        months.append(result)
    if not months:
        raise ValueError("Choose at least one saved month.")
    monthly = pd.DataFrame(months).sort_values("target_month").reset_index(drop=True)
    if monthly.target_month.duplicated().any():
        raise ValueError("Two sheets cover the same target month. Choose the latest review for each month.")
    if len(monthly[["reference", "challenger", "lead_months"]].drop_duplicates()) != 1:
        raise ValueError("Compare sheets with the same two methods in the same roles and the same forecast lead.")
    monthly["units_avoided"] = monthly.reference_error - monthly.challenger_error
    monthly["complete"] = monthly.scored == monthly["items"]
    return monthly
