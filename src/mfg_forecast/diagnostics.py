"""Demand-pattern diagnostics and honest residual-based forecast ranges."""

from __future__ import annotations

from math import ceil

import numpy as np
import pandas as pd

from .core import validate_history


def demand_profiles(history: pd.DataFrame) -> pd.DataFrame:
    """Classify each item by average demand interval (ADI) and nonzero-demand CV².

    The 1.32 ADI and 0.49 CV² boundaries reproduce the widely used
    Syntetos--Boylan--Croston categorization. These labels describe the observed
    sample; they do not select a winning model automatically.
    """
    history = validate_history(history)
    rows: list[dict[str, object]] = []
    for item, group in history.groupby("item_id", sort=True):
        values = group["quantity"].to_numpy(dtype=float)
        positive = values[values > 0]
        nonzero_months = int(len(positive))
        if nonzero_months == 0:
            adi = np.inf
            cv2 = np.nan
            pattern = "no observed demand"
        else:
            adi = float(len(values) / nonzero_months)
            mean_size = float(positive.mean())
            cv2 = float((positive.std(ddof=0) / mean_size) ** 2) if mean_size else np.nan
            if adi <= 1.32 and cv2 <= 0.49:
                pattern = "smooth"
            elif adi <= 1.32:
                pattern = "erratic"
            elif cv2 <= 0.49:
                pattern = "intermittent"
            else:
                pattern = "lumpy"
        rows.append({
            "item_id": str(item),
            "months": int(len(values)),
            "nonzero_months": nonzero_months,
            "zero_share": float(np.mean(values == 0)),
            "adi": adi,
            "cv2_nonzero": cv2,
            "demand_pattern": pattern,
        })
    return pd.DataFrame(rows)


def _finite_sample_radius(errors: np.ndarray, coverage: float) -> float:
    """Use the conservative split-conformal order statistic for absolute errors."""
    rank = min(len(errors), ceil((len(errors) + 1) * coverage))
    return float(np.partition(errors, rank - 1)[rank - 1])


def add_prequential_intervals(predictions: pd.DataFrame, *, coverage: float = 0.9,
                              min_calibration: int = 10) -> pd.DataFrame:
    """Add ranges at each origin using errors from strictly earlier origins only.

    Residuals are pooled by model across items. Rows at an origin are calibrated
    before that origin's actuals are added, preventing same-month leakage.
    """
    required = {"origin_month", "model", "forecast_qty", "actual_qty"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Predictions need columns: {sorted(required)}")
    if not 0 < coverage < 1:
        raise ValueError("coverage must be between 0 and 1")
    if type(min_calibration) is not int or min_calibration < 1:
        raise ValueError("min_calibration must be a positive integer")
    result = predictions.copy()
    result["interval_lower"] = np.nan
    result["interval_upper"] = np.nan
    result["interval_calibration_n"] = 0
    for _, model_rows in result.groupby("model", sort=False):
        earlier_errors: list[float] = []
        for _, origin_rows in model_rows.groupby("origin_month", sort=True):
            indices = origin_rows.index
            result.loc[indices, "interval_calibration_n"] = len(earlier_errors)
            if len(earlier_errors) >= min_calibration:
                radius = _finite_sample_radius(np.asarray(earlier_errors), coverage)
                forecast = result.loc[indices, "forecast_qty"].astype(float)
                result.loc[indices, "interval_lower"] = np.maximum(0, forecast - radius)
                result.loc[indices, "interval_upper"] = forecast + radius
            actual = origin_rows["actual_qty"].to_numpy(dtype=float)
            forecast = origin_rows["forecast_qty"].to_numpy(dtype=float)
            earlier_errors.extend(np.abs(actual - forecast).tolist())
    return result


def add_future_intervals(backtest_predictions: pd.DataFrame, future_forecasts: pd.DataFrame, *,
                         coverage: float = 0.9, min_calibration: int = 10) -> pd.DataFrame:
    """Calibrate pooled model-level future ranges from archived backtest errors."""
    required_history = {"model", "forecast_qty", "actual_qty"}
    required_future = {"model", "forecast_qty"}
    if required_history - set(backtest_predictions.columns):
        raise ValueError(f"Backtest predictions need columns: {sorted(required_history)}")
    if required_future - set(future_forecasts.columns):
        raise ValueError(f"Future forecasts need columns: {sorted(required_future)}")
    if not 0 < coverage < 1:
        raise ValueError("coverage must be between 0 and 1")
    if type(min_calibration) is not int or min_calibration < 1:
        raise ValueError("min_calibration must be a positive integer")
    result = future_forecasts.copy()
    result["interval_lower"] = np.nan
    result["interval_upper"] = np.nan
    result["interval_calibration_n"] = 0
    for model, indices in result.groupby("model", sort=False).groups.items():
        history = backtest_predictions[backtest_predictions["model"].eq(model)]
        errors = np.abs(
            history["actual_qty"].to_numpy(dtype=float)
            - history["forecast_qty"].to_numpy(dtype=float)
        )
        errors = errors[np.isfinite(errors)]
        result.loc[indices, "interval_calibration_n"] = len(errors)
        if len(errors) < min_calibration:
            continue
        radius = _finite_sample_radius(errors, coverage)
        forecast = result.loc[indices, "forecast_qty"].astype(float)
        result.loc[indices, "interval_lower"] = np.maximum(0, forecast - radius)
        result.loc[indices, "interval_upper"] = forecast + radius
    return result
