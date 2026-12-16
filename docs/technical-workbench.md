# Run the forecasting notebooks

Start with the [manufacturing planning demo](../notebooks/monthly_demand_workbench.ipynb). It follows a packing team from a purchase decision through six historical replays and a dated forecast. Each technique has a formula, a model call, and an example prediction. For feature selection, chronological tuning, or a reloadable Random Forest, continue to the [advanced workbench](../notebooks/random_forest_workbench.ipynb).

## Run it

From the repository root, create a Python 3.11+ environment and install the notebook dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[notebook,transformer]"
.\.venv\Scripts\python.exe -m jupyter lab
```

Open the planning demo and select **Restart Kernel and Run All**. With TensorFlow installed, it runs all eight models. For a lighter install, use `.[notebook]` and leave the neural methods off. The demo uses three training epochs per neural fit and refits at each origin. A short teaching run is a starting point for a later experiment with a preselected training budget.

The demo displays one actual-versus-forecast panel per method with identical axes. Tables show WAPE, bias, hit rate and absolute units missed. The notebook checks every model's test rows and actuals against the seasonal reference and reconstructs that reference from the input history. It reruns the earliest forest forecast with later records removed and checks that the result agrees. Cleaned input previews, coverage and model counts are shown as you work. Each export creates its own timestamped folder under `outputs/planning_demo/` with the comparison chart, forecasts, model and item scores, and a run manifest. Keep the folder used for the planning decision.

![Eight model panels compare actual demand with one-month-ahead forecasts for the same fictional item.](planning-demo-forecasts.png)

On this fictional six-month run, the forest reduced the total absolute miss from 812 to about 734 units. Only two of six items improved. For the item pictured, DEMO-01, last year's forecast missed by 38 units in total and the forest missed by about 82. A planner looking only at the overall score would miss that reversal. The notebook calculates the same breakdown for your file.

## Substitute your data

Edit the data settings near the top of either notebook. Set `DATA_PATH` to your local `.csv` or `.xlsx` path and map the date, item, and actual-quantity columns. One date column or separate year and month columns are supported. Set `ITEM_COLUMN=None` if every row belongs to one aggregate series.

For example, on Windows: `DATA_PATH = Path(r"C:\path\to\my_monthly_sales.xlsx")`. Keep the `r` before the quoted path so backslashes are interpreted literally.

| Input situation | Setting |
| --- | --- |
| Exactly one row per item-month | `ROWS_ARE_TRANSACTIONS=False` |
| Daily or individual transactions that should be summed monthly | `ROWS_ARE_TRANSACTIONS=True` |
| A missing month is verified to mean zero demand | `FILL_MISSING_WITH_ZERO=True` |
| A month is missing because records are unavailable or a product was inactive | Correct/filter the source; keep zero fill off |

The cleaning step rejects invalid dates, negative or nonnumeric quantities, duplicate monthly rows, and unexplained gaps. It prints a cleaning summary and per-item span/zero counts. Do not treat sales during stockouts as complete demand without business review.

## Advanced workbench settings

The remaining sections describe the optional [Random Forest workbench](../notebooks/random_forest_workbench.ipynb). Its fixed-fit holdout and feature controls serve a different experiment from the rolling refits in the planning demo.

`FeatureConfig` controls the features available to the forest:

- `lags=(1, 2, 3, 6, 12, 24)` takes quantities from known months before the target. `lag_1` is the latest quantity available at the forecast origin.
- `rolling_windows=(3, 6, 12)` adds averages of the latest known quantities.
- `include_month` adds the calendar month of the target, useful for recurring seasonality.
- `include_item` one-hot encodes item ID so one forest can train on multiple series.
- `include_year_over_year_change` optionally adds the latest-versus-year-ago relative change.

`HORIZON` selects 1–12 months ahead. `TEST_ORIGINS` reserves the latest forecast dates as the final test. With `AUTO_TUNE=True`, `TUNE_TRIALS` candidates are sampled from the editable `SEARCH_SPACE` grid of tree count, depth, leaf size, and feature sampling. The default search uses three earlier rolling folds of three origins each and minimizes pooled validation WAPE. `AUTO_TUNE=False` uses the editable `FOREST_PARAMS` dictionary. Larger searches take longer and are not guaranteed to improve future accuracy. A single item with only 3–4 years of history may need fewer test origins/folds or no tuning; several years of earlier training data are preferable.

The code fits one model on the training portion, scores it once on the later holdout, and then fits a final model on all observed history for a future estimate. The model is a scikit-learn `Pipeline`, with one-hot item preprocessing and `RandomForestRegressor`. The saved `.joblib` bundle includes the fitted pipeline, feature configuration, horizon, and latest training month. `load_forecaster` reopens that bundle for a later local prediction. Load it only from a trusted source and keep compatible package versions.

## Add the Transformer to the test

In the same notebook environment, install `python -m pip install -e ".[notebook,transformer]"`. Restart the kernel, set `RUN_TRANSFORMER = True`, and choose **Run All**. Set `TRANSFORMER` to choose epochs, encoder width, and an attention head count that divides that width. Choose those settings before reviewing the final holdout. The forest's tuning search stays unchanged.

The Transformer uses a sequence of known demand values and calendar/position features, with the same lookback length as the forest. It needs at least 24 labeled windows in the training period. Both models are held fixed after the first test origin and scored on identical item-month rows. Set `PLOT_ITEM` to see one item's scores and forecast trace alongside the pooled comparison. [Transformer architecture and time boundaries](methodology.md#transformer-encoder)

## Time boundaries

For each row, **origin** is the last month whose actual quantity could be used as an input; **target** is the later month being predicted. The test uses the last `TEST_ORIGINS` origin months. Training labels are limited to targets on or before the **first test origin**. For a three-month horizon, this prevents the model from learning a December outcome before making an October forecast for January.

Auto tuning uses only the earlier training portion. Each validation fold fits with labels available by its first validation origin. Later validation origins may use actual quantities that have since become known as lag features, reflecting a rolling operational setting. The final test actuals are not used for feature selection or tuning. If you change the configuration after inspecting the final test score, collect a new later test period before presenting it as an unbiased result.

The notebook compares Random Forest on exactly the same test item-month rows as **last month**, **same month last year**, and the intermittent-demand **SBA** baseline. It reports the ±25% hit rate, WAPE, and signed bias, plus a chart of one item and forest impurity importance. It also profiles ADI/CV² demand patterns and adds 90% residual planning ranges using earlier held-out errors. Importance can split credit between correlated features and should not be described as a causal effect; the planning ranges are historical-error summaries rather than guaranteed confidence intervals.

## Advanced workbench outputs

The notebook writes these files under Git-ignored `outputs/`:

```text
workbench_cleaned_monthly.csv
workbench_test_predictions.csv
workbench_test_metrics.csv
workbench_future_forecast.csv
workbench_model.joblib
```

When the Transformer is enabled, `workbench_test_metrics.csv` and `workbench_test_predictions.csv` include it, and `workbench_transformer_forecast.csv` contains its refitted future forecasts.

The `.ipynb` file in Git contains code and explanatory text only, with no run outputs. Review every file before publishing changes. The advanced workbench generator is [`scripts/build_workbench_notebook.py`](../scripts/build_workbench_notebook.py); rerun it only when you intend to replace notebook edits with the maintained version.

## Use the API without Jupyter

```python
from mfg_forecast.core import load_history
from mfg_forecast.workbench import (
    FeatureConfig, build_supervised, split_time, tune_forest,
    fit_forest, score_holdout,
)

history = load_history("path/to/monthly_history.csv")
features = FeatureConfig(lags=(1, 3, 12, 24), rolling_windows=(3, 12))
rows = build_supervised(history, horizon=1, features=features)
split = split_time(rows, test_origins=12)
search = tune_forest(split.train, features, trials=8)
model = fit_forest(split.train, features, dict(search.iloc[0]["params"]))
predictions, metrics = score_holdout(model, split.test, features)
print(metrics)
```

The framework does not currently handle future-known promotions, prices, stockout corrections, item hierarchy reconciliation, calibrated uncertainty intervals, or automatic deployment. Add a driver only if its value would truly have been known at each forecast origin, then recheck the time boundary and baselines.
