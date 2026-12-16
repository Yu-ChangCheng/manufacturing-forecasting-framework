"""Choose a planning method on earlier outcomes and check it on later decisions."""

from dataclasses import dataclass

import pandas as pd

from .core import LOOKBACK


def guided_models(month_counts: pd.Series, origins: int, horizon: int) -> list[str]:
    """Only offer methods that can fit at the earliest selected forecast date."""
    months_known = month_counts - (origins - 1) - horizon
    completed_windows = (months_known - LOOKBACK - horizon + 1).clip(lower=0).sum()
    models = ["croston_sba"]
    if completed_windows >= 1:
        models.extend(["ridge", "seasonal_ridge"])
    if completed_windows >= 8:
        models.append("random_forest")
    return models


@dataclass
class ModelCheck:
    reference: str
    candidate: str
    led_earlier: bool
    selection_months: pd.DatetimeIndex
    errors: pd.DataFrame

    @property
    def gain(self) -> pd.Series:
        return self.errors[self.reference] - self.errors[self.candidate]

    @property
    def gain_without_best_month(self) -> float:
        """Total paired gain after removing one most favorable check month."""
        gain = self.gain
        return float(gain.drop(index=gain.idxmax()).sum())

    @property
    def pilot(self) -> bool:
        gain = self.gain
        return bool(self.led_earlier and gain.sum() > 0 and gain.gt(0).sum() > len(gain) / 2)

    @property
    def choice(self) -> str:
        return self.candidate if self.pilot else self.reference


def check_models(predictions: pd.DataFrame) -> ModelCheck | None:
    """Evaluate a locked choice at one horizon on the same scored item-months.

    Balance the number of selection and check months using dates alone. Only
    selection outcomes observable at the first check origin can inform the choice.
    """
    keys = ["origin_month", "target_month", "item_id"]
    error = (predictions["actual_qty"] - predictions["forecast_qty"]).abs()
    paired = predictions.assign(error=error).pivot(index=keys, columns="model", values="error")
    if paired.isna().any().any():
        raise ValueError("The model check requires forecasts on identical item-months.")
    monthly = paired.groupby(level=["origin_month", "target_month"]).sum().sort_index()
    origins = monthly.index.get_level_values("origin_month")
    targets = monthly.index.get_level_values("target_month")
    splits = []
    for pos in range(3, len(monthly) - 2):
        known = targets[:pos] <= origins[pos]
        if known.sum() >= 3:
            splits.append((abs(known.sum() - (len(monthly) - pos)), pos))
    if not splits:
        return None
    _, pos = min(splits)
    earlier = monthly.iloc[:pos].loc[targets[:pos] <= origins[pos]]
    totals = earlier.sum()
    baselines = ["naive", "seasonal_naive"]
    reference = "external_benchmark" if "external_benchmark" in totals else min(baselines, key=totals.get)
    priority = list(dict.fromkeys([*baselines, *totals.index]))
    candidate = min((name for name in priority if name != reference), key=totals.get)
    later = monthly.iloc[pos:].droplevel("origin_month")
    return ModelCheck(reference, candidate, bool(totals[candidate] < totals[reference]),
                      earlier.index.get_level_values("target_month"), later)
