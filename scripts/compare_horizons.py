"""Compare pooled regressors on a fixed set of target months at several lead times."""

import argparse
from pathlib import Path

import pandas as pd

from mfg_forecast.core import backtest, evaluate, load_history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--horizons", nargs="+", type=int, default=[1, 3, 6])
    parser.add_argument("--origins", type=int, default=6)
    parser.add_argument("--output", type=Path, help="Optional CSV destination")
    args = parser.parse_args()
    history = load_history(args.data)
    keys = ["target_month", "item_id"]
    runs = {}
    for horizon in dict.fromkeys(args.horizons):
        runs[horizon] = backtest(history, horizon=horizon, origins=args.origins,
                                 models=("seasonal_naive", "ridge", "seasonal_ridge", "random_forest"))
    # Short or staggered item histories can change the eligible panel by horizon.
    common = None
    for run in runs.values():
        pairs = pd.MultiIndex.from_frame(run[keys]).unique()
        common = pairs if common is None else common.intersection(pairs)
    if common is None or common.empty:
        parser.error("No shared item-months across the requested horizons")
    scores = []
    for horizon, run in runs.items():
        matched = run[pd.MultiIndex.from_frame(run[keys]).isin(common)]
        scores.append(evaluate(matched).assign(horizon=horizon, first_target=matched.target_month.min(),
                                               last_target=matched.target_month.max()))
    result = pd.concat(scores, ignore_index=True)
    print(result.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
