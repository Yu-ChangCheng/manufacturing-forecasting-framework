"""Demand-pattern diagnostics and honest residual-based forecast ranges."""

from __future__ import annotations

from math import ceil

import numpy as np
import pandas as pd

from .core import validate_history


def paired_directional_misses(rows: pd.DataFrame, reference: str, candidate: str) -> tuple[pd.DataFrame, int]:
    """Sum units below and above demand on outcomes observed for both methods."""
    methods = [reference, candidate]
    pairs = (rows[rows.model.isin(methods)]
             .pivot(index=["item_id", "origin_month", "target_month", "actual_qty"],
                    columns="model", values="forecast_qty")
             .reindex(columns=methods).dropna())
    errors = pairs.sub(pairs.index.get_level_values("actual_qty"), axis=0)
    totals = pd.DataFrame({"below": (-errors).clip(lower=0).sum(), "above": errors.clip(lower=0).sum()})
    return totals, len(pairs)


def replay_window(chart: pd.DataFrame, origin: pd.Timestamp, target: pd.Timestamp,
                  reveal_actual: bool) -> pd.DataFrame:
    """Show forecasts through the target and demand that had arrived by the origin."""
    window = chart.loc[:target].copy()
    window.loc[window.index > origin, "Actual"] = np.nan
    if reveal_actual:
        window.at[target, "Actual"] = chart.at[target, "Actual"]
    return window


def add_error_z_scores(predictions: pd.DataFrame) -> pd.DataFrame:
    """Standardize a realized miss against errors that had closed by its forecast origin."""
    original_index = predictions.index
    result = predictions.reset_index(drop=True).copy()
    origin = pd.PeriodIndex(result["origin_month"], freq="M")
    target = pd.PeriodIndex(result["target_month"], freq="M")
    if origin.hasnans or target.hasnans or (target <= origin).any():
        raise ValueError("Each target month must follow its forecast origin.")
    actual = result["actual_qty"].astype(float)
    forecast = result["forecast_qty"].astype(float)
    result["error_units"] = actual - forecast
    if not np.isfinite(result["error_units"]).all():
        raise ValueError("Error diagnostics require finite forecasts and actuals.")
    series = result[["item_id", "model"]].assign(lead=target.asi8 - origin.asi8, target=target)
    if series.isna().any().any() or series.duplicated().any():
        raise ValueError("Provide one row per item, method, lead time and target month.")
    result["error_history_n"] = 0
    result["error_z"] = np.nan
    for _, group in series.groupby(["item_id", "model", "lead"], sort=False):
        ordered = group.sort_values("target")
        errors = result.loc[ordered.index, "error_units"]
        counts = ordered["target"].searchsorted(origin[ordered.index], side="right")
        result.loc[ordered.index, "error_history_n"] = counts
        eligible = counts >= 5
        prior_end = counts[eligible] - 1
        history = errors.expanding()
        means = history.mean().to_numpy()[prior_end]
        scales = history.std(ddof=1).to_numpy()[prior_end]
        deviations = errors.to_numpy()[eligible] - means
        result.loc[ordered.index[eligible], "error_z"] = np.divide(
            deviations, scales, out=np.full(len(scales), np.nan), where=scales > 0,
        )
    result.index = original_index
    return result


def compare_item_errors(predictions: pd.DataFrame, model: str,
                        reference: str = "seasonal_naive") -> pd.DataFrame:
    """Compare absolute and signed error in units on matched item-month forecasts."""
    keys = ["item_id", "origin_month", "target_month"]
    model_rows = predictions.loc[predictions["model"] == model, keys + ["forecast_qty", "actual_qty"]]
    baseline = predictions.loc[predictions["model"] == reference, keys + ["forecast_qty"]]
    pairs = model_rows.merge(baseline, on=keys, suffixes=("", "_ref"), validate="one_to_one")
    error = pairs["forecast_qty"] - pairs["actual_qty"]
    pairs["absolute_error"] = error.abs()
    pairs["reference_error"] = (pairs["forecast_qty_ref"] - pairs["actual_qty"]).abs()
    pairs["signed_error"] = error
    summary = pairs.groupby("item_id").agg(
        forecasts=("forecast_qty", "size"), actual_units=("actual_qty", "sum"),
        absolute_error=("absolute_error", "sum"), reference_error=("reference_error", "sum"),
        signed_error=("signed_error", "sum"),
    )
    summary["improvement"] = summary["reference_error"] - summary["absolute_error"]
    return summary.sort_values("absolute_error", ascending=False).reset_index()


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
    """Range each historical forecast using targets observed by its origin month."""
    required = {"origin_month", "target_month", "model", "forecast_qty", "actual_qty"}
    if missing := required - set(predictions.columns):
        raise ValueError(f"Historical predictions need columns: {sorted(missing)}")
    return add_future_intervals(predictions, predictions, coverage=coverage,
                                min_calibration=min_calibration)


def add_future_intervals(backtest_predictions: pd.DataFrame, future_forecasts: pd.DataFrame, *,
                         coverage: float = 0.9, min_calibration: int = 10) -> pd.DataFrame:
    """Pool finite errors by model, through each forecast's last observed month.

    For undated tables the caller must supply an already completed archive.
    Dated calibration needs target_month in history and origin_month in forecasts.
    """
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

    history = backtest_predictions.reset_index(drop=True)
    result = future_forecasts.reset_index(drop=True).copy()
    errors = (history["actual_qty"].astype(float) - history["forecast_qty"].astype(float)).abs()
    calibration = pd.DataFrame({"model": history["model"], "error": errors})
    requests = result[["model"]].copy()
    dated = bool({"origin_month", "target_month"} & (set(history) | set(result)))
    if dated:
        if "target_month" not in history or "origin_month" not in result:
            raise ValueError("Dated ranges need target_month in history and origin_month in forecasts")
        targets = pd.PeriodIndex(history["target_month"], freq="M")
        origins = pd.PeriodIndex(result["origin_month"], freq="M")
        if targets.hasnans or origins.hasnans:
            raise ValueError("Calibration target months and forecast origin months must be present")
        if "origin_month" in history:
            issued = pd.PeriodIndex(history["origin_month"], freq="M")
            if issued.hasnans or (targets <= issued).any():
                raise ValueError("Each calibration target_month must follow its origin_month")
        calibration["target_month"] = targets
        requests["origin_month"] = origins
        calibration = calibration.sort_values("target_month")

    calibration = calibration[np.isfinite(calibration["error"])]
    result["interval_lower"] = np.nan
    result["interval_upper"] = np.nan
    result["interval_calibration_n"] = 0
    for model, model_requests in requests.groupby("model", sort=False):
        archive = calibration[calibration["model"].eq(model)]
        model_errors = archive["error"].to_numpy()
        groups = model_requests.groupby("origin_month", sort=False) if dated else [(None, model_requests)]
        for origin, rows in groups:
            count = archive["target_month"].searchsorted(origin, side="right") if dated else len(archive)
            result.loc[rows.index, "interval_calibration_n"] = count
            if count >= min_calibration:
                radius = _finite_sample_radius(model_errors[:count], coverage)
                forecast = result.loc[rows.index, "forecast_qty"].astype(float)
                result.loc[rows.index, "interval_lower"] = np.maximum(0, forecast - radius)
                result.loc[rows.index, "interval_upper"] = forecast + radius
    result.index = future_forecasts.index
    return result
