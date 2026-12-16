# Demand Forecast Lab

[![CI](https://github.com/Yu-ChangCheng/manufacturing-forecasting-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/Yu-ChangCheng/manufacturing-forecasting-framework/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)
[![License MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A packaging supplier needs next month’s case count before all the orders are in. The planner starts with what sold in the same month last year. **For which products would a machine-learning forecast have made a smaller miss?**

Demand Forecast Lab replays that decision on past months. Each model sees only the history available on the forecast date. The lab compares the forecasts on identical item-months and expresses the difference in the units the planner actually orders.

[Try the guided app](#start-here-guided-local-app) · [Run the eight-model notebook](notebooks/monthly_demand_workbench.ipynb) · [Use your own data](#train-on-your-own-data)

![Cursor tour of the app with synthetic sales. Set the test window, compare models, inspect item-level errors, and download a forecast.](docs/forecasting-app-tour.gif)

## How many cases did the model miss?

$$
G_i = \sum_{t\in T_i}\bigl(\lvert y_{it}-b_{it}\rvert - \lvert y_{it}-\hat y_{it}\rvert\bigr)
$$

For item $i$ in the test months $T_i$, compare actual sales $y$ with the same-month-last-year baseline $b$ and the model forecast $\hat y$. **A positive $G_i$ means the model reduced absolute error.** If the data are in cases, the answer is in cases.

## What the planner discovers

The tour above shows how to change the test window. For the worked example below, keep the default six forecast dates. In this fictional run, the team forecasts six items one month ahead. Random Forest reduced the overall miss, yet **only two of the six items improved**.

| Across the six test months | Same month last year | Random Forest | Error reduction |
|---|---:|---:|---:|
| All six items | 812 units | 734 units | +78 units |
| DEMO-01 | 38 units | 82 units | −44 units |

*Absolute errors, rounded to whole units.* For DEMO-01, the planner has a reason to keep the seasonal rule in the next trial. Across the portfolio, the forest merits a closer look. That distinction is easy to miss in a single accuracy score. The notebook shows the same actual-demand line in every model panel so you can see when each method missed. [View the eight-model chart](docs/planning-demo-forecasts.png) · [Reproduce the comparison](notebooks/monthly_demand_workbench.ipynb)

## Follow one decision tree

At the end of September, the packing team has to estimate October demand for DEMO-04. Last October it sold 265 units. A decision tree looks for past examples with similar seasonal sales and recent demand, then uses the quantities that followed to estimate October orders.

![Animated path through one fitted regression tree for fictional product DEMO-04. Historical sales lead to a leaf estimate of 171 units. Averaging 120 trees gives 186.1 units for October.](docs/decision-tree-tour.gif)

The animation follows four actual splits in tree 118 of the demo’s 120-tree forest. Its leaf estimates **171 units**. Across the full forest the estimate is **186.1 units**. When October closes at **164 units**, the forest misses by **22.1 units**, compared with **101 units** for the seasonal rule. That is one fictional product-month. The six-item results above show why the same check matters for every product.

## Why forecast quality matters on the factory floor

- **Food production.** A condiment manufacturer in Thailand used sales-team forecasts to plan production. For one product, its existing method had a **10.14% mean absolute percentage error** on the test set. A hybrid time-series and neural-network model recorded **5.15%**. That product-level comparison is a useful starting point for a packaging team deciding where to trial a different forecast. [Phumchusri & Sirimak, 2024, Table 3](https://www.ijml.org/vol14/IJML-V14N1-1149.pdf)
- **Automotive components.** An engine-component supplier needed monthly demand estimates **six weeks in advance**. In its published comparison, a random forest had a **mean absolute scaled error of 0.29**, versus **0.88** for a three-month moving average. Lower values indicate smaller scaled errors. The lead time matters because a forecast must arrive while buyers can still change an order. [Automotive OEM Demand Forecasting, 2021, Table 6](https://www.mdpi.com/2076-3417/11/15/6787)

Those studies evaluated their own models and manufacturers. Demand Forecast Lab gives another plant a way to run that test with its own sales history before changing purchasing practice. To measure operational impact, a team can pilot selected items and record forecast misses alongside excess packaging, expedited orders and stockouts.

## Start here: guided local app

On Windows, install Python 3.11 or newer and double-click **START_APP.bat**. It installs the app on first use and opens it in your browser. [Windows launcher](START_APP.bat) · [Setup and troubleshooting](docs/getting-started.md)

| At the planning meeting | In the app |
|---|---|
| **Replay the last six decisions.** What could we have known when we ordered? | Choose **Seasonal demo**, set **Forecast horizon** to **1 month** and **Past forecast dates** to **6**. Include **Random Forest** and select **Run backtest**. |
| **Check the portfolio.** Was the improvement consistent across months? | Open **Model comparison**. Read the weighted error (WAPE), then inspect **Error over time** for the months behind the ranking. |
| **Investigate an exception.** Why stick with last year’s number for DEMO-01? | Open **Error analysis**, choose **Random Forest**, and find DEMO-01 in the item table. In **Past forecasts**, select that item to see the misses against actual demand. |
| **Record the next decision.** What will we check when orders close? | Open **Future forecast** and select **Download forecast CSV**. Keep the dated estimates and record any planner override separately. When actuals arrive, score both on the same items. |

<details>
<summary>Launch manually from PowerShell</summary>

From the repository root, run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[app]"
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Press `Ctrl+C` in PowerShell to stop the app.

</details>

## Train on your own data

Start with one product family and the lead time of a real decision. In **Use my own file**, map your date, item ID, and quantity columns from a CSV or the first sheet of an Excel workbook. If your rows are shipments, select transaction aggregation to sum them by item and month. Check missing months before filling zeros. A month with no recorded shipments during a stockout can understate demand. Files are processed locally when you run the app on your computer. [Data preparation guide](docs/getting-started.md)

If your sales team already saves forecasts, use those as another benchmark. The framework matches the item, forecast date and target month before scoring. For a command-line example, run the following from the repository root.

```sh
python -m pip install -e .
mfg-forecast backtest --data examples/hf_car_parts_sample.csv --horizon 3 --origins 6 --models seasonal_naive,ridge,seasonal_ridge,random_forest
```

Replace the example path with monthly data containing `month,item_id,quantity`, using the first day of each month. Add `--benchmark your_saved_forecasts.csv` to compare an archived forecast, or use `mfg-forecast forecast` to generate estimates from the latest history.

## Follow the evidence further

- **See what each model learns.** Seasonal residual ridge starts with last year’s quantity $b$ and learns a correction $\Delta$ in units, giving $\hat y=\max(0,b+\Delta)$. An 80-case starting forecast and a +12-case correction yield 92 cases. The planning notebook puts each model’s formula beside runnable code and checks that removing later sales leaves the earliest forest predictions unchanged. [Planning notebook](notebooks/monthly_demand_workbench.ipynb) · [Methods and papers](docs/methodology.md)
- **Test the lead time that matters.** On the public car-parts sample, direct ridge had the lowest WAPE of four tested methods one month ahead. Random Forest led at three and six months on the same target item-months. Reproduce the comparison with `python scripts/compare_horizons.py --data examples/hf_car_parts_sample.csv`. [Research experiments](docs/research-experiments.md) · [Data provenance](docs/public-data.md)
- **Tune and save a model.** The advanced notebook lets you change lag features, tune Random Forest on earlier time periods, and save a reloadable model. Install `.[notebook,transformer]` for the planning notebook’s full eight-model run, including LSTM and Transformer. [Advanced workbench](notebooks/random_forest_workbench.ipynb) · [Notebook setup](docs/technical-workbench.md)

## License and verification

The code is distributed under the MIT license. To run the tests, install `python -m pip install -e ".[test]"` and run `python -m pytest -q tests`. [License](LICENSE) · [Cite the software](CITATION.cff) · [Research references](docs/references.md)
