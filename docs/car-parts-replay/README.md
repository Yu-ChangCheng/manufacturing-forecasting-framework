# A year of spare-parts forecasts

**Would you trust the method with the smallest error to plan spare parts?** For 79.2% of the item-months in this archive, reported sales were zero. Predicting zero every time looks good on average, but it underforecasts all 12,556 units that were sold.

We replayed the final 12 months of the public Monash car-parts archive, April 2001 through March 2002. Every method forecasts the same **2,674 parts one month ahead**, yielding **32,088 comparable item-months per method**. At each forecast date the models see only the available history. The source replaced missing observations with zero, so reported sales can differ from underlying demand. [Dataset and license](https://zenodo.org/records/4656021)

![Horizontal bars split total forecast error into units below reported sales and units above them for four methods. Always zero has the smallest total error and the largest underestimate.](forecast-errors.png)

| Forecast | Units above sales | Units below sales | Total absolute error |
|---|---:|---:|---:|
| Always zero | 0 | 12,556 | 12,556 |
| Repeat last month | 9,373 | 9,024 | 18,397 |
| Intermittent SBA | 12,339 | 9,072 | 21,411 |
| Direct ridge regression | 9,621 | 8,500 | 18,121 |

*Totals rounded to the nearest unit after scoring. A fractional estimate is valid even when the eventual order must be placed in whole units.*

**What changes the decision?** Direct ridge beat last month in 7 of 12 months and reduced total absolute error by about 276 units (1.5%). It forecast too low by 524 fewer units overall, at the price of about 248 more units forecast too high. The always-zero rule wins if a unit too low and a unit too high count equally. If your planning team assigns three penalty points to a unit too low and one to a unit too high, direct ridge has the lowest total of these four methods. Penalty points express a preference. The archive has no purchase orders, inventory positions, freight costs or dollar savings.

## Inspect the result

- [Monthly results](monthly.csv) open directly on GitHub. Each month has four method rows with the same number of item-months and the same reported sales.
- [Download the paired forecasts](forecasts.csv.gz). Decompress the CSV to see the forecast date, target month, part ID, reported sales and all four estimates on one row.
- In the local app choose **Workspace → Explore the public car-parts replay**. Change the reference or the challenger, inspect the worst month, then open **What if forecasting too low matters more?** to try your own weights.

## Reproduce the replay

From the repository root, install the base package with `python -m pip install -e .`. Save the [pinned source file](https://huggingface.co/datasets/AutonLab/Timeseries-PILE/resolve/ea89753da2b451928436adb333c7a2e892461c7d/forecasting/monash/car_parts_dataset_without_missing_values.tsf) on your computer, then run:

```sh
python scripts/replay_car_parts.py --source path/to/car_parts_dataset_without_missing_values.tsf --output-dir outputs/car-parts-replay
```

The script checks the source checksum, uses every series and scores the last 12 target months. It refits pooled direct ridge against known labels at each origin using 24 months of inputs and regularization of 1. SBA smooths nonzero sizes and intervals with a fixed smoothing parameter of 0.1. The other two forecasts repeat the last observation or always predict zero. All four methods and settings stay fixed throughout the comparison. [Method details](../methodology.md) · [Five-part starter sample](../public-data.md)

The reported sales are derived from the *Car Parts Dataset (without Missing Values)* by Godahewa, Bergmeir, Webb, Hyndman and Montero-Manso, originally extracted from the R `expsmooth` package. The files here add rolling forecasts and calculations to that source. [Dataset record](https://zenodo.org/records/4656021) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
