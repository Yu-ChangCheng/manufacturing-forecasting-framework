"""Replay one year of one-month-ahead forecasts on all series of the pinned Monash archive."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from mfg_forecast.core import backtest, validate_history
from prepare_hf_example import source_history


ROOT = Path(__file__).resolve().parents[1]
METHODS = {"zero": "Always zero", "naive": "Last month", "croston_sba": "Intermittent SBA", "ridge": "Direct ridge"}


def monthly_scores(panel):
    scores = []
    for method in METHODS:
        error = panel[method] - panel.actual_qty
        monthly = (panel.assign(over=error.clip(lower=0), under=(-error).clip(lower=0))
                   .groupby("target_month").agg(pairs=("item_id", "size"), demand=("actual_qty", "sum"),
                                                over=("over", "sum"), under=("under", "sum")))
        monthly["absolute_error"] = monthly.over + monthly.under
        scores.append(monthly.assign(method=method))
    return pd.concat(scores).reset_index()


def draw_result(scores, output):
    totals = scores.groupby("method")[["over", "under"]].sum().reindex(METHODS)
    with plt.rc_context({"font.size": 11, "figure.facecolor": "#FAF8F1", "axes.facecolor": "#FAF8F1",
                         "text.color": "#173A39", "axes.labelcolor": "#173A39"}):
        fig, ax = plt.subplots(figsize=(9.5, 3.8), layout="constrained")
        labels = list(METHODS.values())
        ax.barh(labels, totals.under, color="#A3532F", label="Below reported sales")
        ax.barh(labels, totals.over, left=totals.under, color="#197366", label="Above reported sales")
        for i, value in enumerate(totals.sum(axis=1)):
            ax.annotate(f"{value:,.0f}", (value, i), xytext=(6, 0), textcoords="offset points", va="center")
        ax.set_xlim(0, totals.sum(axis=1).max() * 1.17)
        ax.invert_yaxis()
        ax.set_xlabel("Total forecast error (part units)")
        ax.set_title("Where did each forecast miss?", loc="left", fontfamily="serif", fontsize=21, pad=12)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=2, frameon=False)
        fig.savefig(output, dpi=135, bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs" / "car-parts-replay")
    args = parser.parse_args()
    history = validate_history(source_history(args.source))
    runs = backtest(history, origins=12, horizon=1, models=("naive", "croston_sba", "ridge"))
    keys = ["origin_month", "target_month", "item_id"]
    panel = runs.pivot(index=keys, columns="model", values="forecast_qty")
    actuals = runs.drop_duplicates(keys).set_index(keys).actual_qty
    panel = panel.assign(zero=0., actual_qty=actuals).reset_index()
    expected = history.item_id.nunique() * 12
    if len(panel) != expected or panel.isna().any().any():
        raise ValueError("Incomplete forecast panel in the full archive replay")
    scores = monthly_scores(panel)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    panel[[*keys, "actual_qty", *METHODS]].to_csv(out / "forecasts.csv.gz", index=False,
        compression={"method": "gzip", "compresslevel": 9, "mtime": 0})
    scores.to_csv(out / "monthly.csv", index=False)
    draw_result(scores, out / "forecast-errors.png")
    print(scores.groupby("method")[["over", "under", "absolute_error"]].sum().round(1))
    print(f"{len(panel):,} paired item-months, {(panel.actual_qty == 0).mean():.1%} with recorded zero sales")


if __name__ == "__main__":
    main()
