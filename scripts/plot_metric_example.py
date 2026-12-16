"""Reproduce the README figure from the bundled monthly forecasting demo."""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from mfg_forecast.core import backtest, evaluate, load_history


ROOT = Path(__file__).resolve().parents[1]
METHODS = {"seasonal_naive": ("Last year", "#995016", "s"), "random_forest": ("Forest", "#08776E", "o")}


def main() -> None:
    data = load_history(ROOT / "examples" / "synthetic_rf_demo.csv")
    results = backtest(data, models=tuple(METHODS), origins=6, horizon=1)
    item = results[results.item_id == "DEMO-01"]
    fig, (scores, series) = plt.subplots(1, 2, figsize=(11.2, 4.4), gridspec_kw={"width_ratios": [1, 1.15]})
    fig.subplots_adjust(left=.10, right=.97, top=.76, bottom=.25, wspace=.35)
    fig.text(.045, .925, "Which forecast would you use for this product?", fontsize=21, weight="bold", color="#17283A")
    fig.text(.045, .845, "Fictional packaging orders   /   6 months   /   1 month ahead", fontsize=11, color="#4C6071")
    for ax in (scores, series):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#CBD4D8")
        ax.tick_params(length=0, labelcolor="#465864", pad=7)
        ax.set_axisbelow(True)
    scores.set_title("R² on the scored rows", loc="left", fontsize=13, weight="bold", pad=9)
    scores.set(yticks=[1, 0], yticklabels=["All items", "DEMO-01"], ylim=(-.55, 1.55),
               xlim=(.58, 1), xticks=[.6, .7, .8, .9, 1])
    scores.grid(axis="x", color="#E4EBED")
    for y, rows in [(1, results), (0, item)]:
        r2 = evaluate(rows).set_index("model").r2
        scores.hlines(y, r2.min(), r2.max(), color="#B8C6CA", linewidth=2)
        for model, (name, color, marker) in METHODS.items():
            x = r2[model]
            scores.plot(x, y, marker, color=color, markersize=8)
            scores.annotate(f"{x:.3f}", (x, y), xytext=(0, 11), textcoords="offset points",
                            ha="center", color=color, fontsize=10, weight="bold")
    series.set_title("DEMO-01  ·  cases per month", loc="left", fontsize=13, weight="bold", pad=9)
    actual = item.drop_duplicates("target_month")
    series.plot(actual.target_month, actual.actual_qty, color="#203044", linewidth=2.7, label="Actual demand")
    for model, (name, color, marker) in METHODS.items():
        rows = item[item.model == model]
        series.plot(rows.target_month, rows.forecast_qty, marker=marker, markersize=4,
                    color=color, linestyle="--", label=name)
    series.grid(axis="y", color="#E4EBED")
    series.xaxis.set_major_locator(mdates.MonthLocator())
    series.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    handles, labels = series.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .06), ncol=3, frameon=False)
    errors = (item.actual_qty - item.forecast_qty).abs().groupby(item.model).sum()
    fig.text(.5, .037, f"Total cases missed on DEMO-01: last year {errors['seasonal_naive']:.0f}"
             f"   /   forest {errors['random_forest']:.0f}", ha="center", fontsize=11, weight="bold")
    fig.savefig(ROOT / "docs" / "r2-product-comparison.png", dpi=144, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
