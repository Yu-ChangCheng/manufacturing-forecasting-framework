# Demand Forecast Lab

[![CI](https://github.com/Yu-ChangCheng/manufacturing-forecasting-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/Yu-ChangCheng/manufacturing-forecasting-framework/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)
[![License MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A packaging buyer has to order cases before next month’s demand is known. Last year’s sales are on her desk. A model offers a second estimate. **Which number would she use for the product she’s about to order?**

Demand Forecast Lab lets her replay that decision on earlier months, then save both estimates for the next purchasing cycle. Every model sees only the history available on the forecast date.

[Help me pick a forecast](#which-forecast-should-i-try) · [Open the app](#start-here-guided-local-app) · [Use my own sales file](#train-on-your-own-data) · [Troubleshoot a forecast](#forecast-troubleshooting) · [Run the notebook](notebooks/monthly_demand_workbench.ipynb)

![A buyer replays six fictional months. The forest misses by 734 cases across six products versus 812 for last year’s rule. On DEMO-01 the rule wins, missing by 38 cases versus 82.](docs/packing-line-story.gif)

## How many cases did the model miss?

$$
G_i = \sum_{t\in T_i}\bigl(\lvert y_{it}-b_{it}\rvert - \lvert y_{it}-\hat y_{it}\rvert\bigr)
$$

For item $i$ in the test months $T_i$, compare actual sales $y$ with the same-month-last-year baseline $b$ and the model forecast $\hat y$. **A positive $G_i$ means the model reduced absolute error.** If the data are in cases, the answer is in cases.

## Which forecast should I try?

You need to know **what you order, how much you sold each month, and how far ahead you must decide**. The app can handle the model choice. Open **Seasonal demo**, leave **Guide me** selected and click **Run backtest**. Your answer appears under **Which forecast should I try?**

| With the default settings | What the app picked on the earlier months | What happened in the three later months |
|---|---|---|
| Six fictional packaging items | **Direct ridge** uses the recent sales history to adjust for changes in demand. Its comparison was the same month last year. | **347 units** of total absolute error versus **465** for last year’s rule. The challenger missed by fewer units in **3 of 3** months. |
| Five items from the public car-parts sample | **Intermittent-demand SBA** estimates how large orders are and how far apart they arrive. Its comparison was the last observed month. | **8.2 units** of total absolute error versus **12.0** for last month’s rule. It improved **3 of 3** months, a small difference worth tracking over a longer period. |

Both runs forecast one month ahead. The app uses earlier results to choose a challenger and then checks it on later months that played no part in that choice. A pilot requires a smaller total miss **and** wins in a majority of the later months, as well as a lead in the earlier comparison. If the gains fail to repeat, the app recommends keeping the reference. If you supply your team’s saved forecasts, those become the reference. [Try both datasets](docs/getting-started.md) · [Car-parts data and limitations](docs/public-data.md)

**Did one good month carry the result?** In the packaging demo, October accounts for about 82 of the 118 units of improvement. Leave October out and direct ridge still misses by **36 fewer units** across November and December. The app runs this check whenever the challenger reduces total error. The buyer can then try the pair on the next real order.

## Try a purchasing pilot

In a separate fictional pilot, the buyer commits to 120 cartons. When December’s orders close, she takes the original forecast sheet back to the planning meeting. The cartons and the trays tell different stories.

![A carton buyer saves forecasts of 90 and 120 before demand closes at 116. The model cuts the carton miss by 22 units but adds 12 units of error on trays.](docs/purchasing-pilot-story.gif)

Open **Review a saved pilot → Try the fictional example**. Change the tray’s actual demand from 62 to 48. Would you make the same choice for trays now? [View the completed sheet](docs/pilot-review.png)

| When | What to do with your own data |
|---|---|
| Before ordering | Run the guided comparison. In **Future forecast → Save a pilot**, record the units ordered and download the dated sheet with both forecasts. |
| When orders close | Open **Review a saved pilot → Open my sheet**. Enter actual demand. Record any rush orders and stock left if you track them. |
| At the next planning meeting | Compare the item-level misses with the order you placed and any rush orders you recorded. Download the review, including pending items. You can reopen it as more orders close. |

## What the planner discovers

To replay the opening story, keep the default six forecast dates and a one-month lead. Random Forest reduced the overall miss, yet **only two of the six items improved**.

| Across the six test months | Same month last year | Random Forest | Error reduction |
|---|---:|---:|---:|
| All six items | 812 units | 734 units | +78 units |
| DEMO-01 | 38 units | 82 units | −44 units |

*Absolute errors, rounded to whole units.* For DEMO-01, the planner has a reason to keep the seasonal rule in the next trial. Across the portfolio, the forest merits a closer look. That distinction is easy to miss in a single accuracy score. The notebook shows the same actual-demand line in every model panel so you can see when each method missed. [View the eight-model chart](docs/planning-demo-forecasts.png) · [Reproduce the comparison](notebooks/monthly_demand_workbench.ipynb)

## Forecast troubleshooting

**The model has a high R². Why would I keep last year's forecast for one product?** A model can distinguish a high-volume product from a low-volume one and still miss the seasonal swings that matter to a buyer. On the six-item demo, the forest leads across the portfolio. For DEMO-01, last year's forecast follows demand more closely and misses by **38 cases** across six months, compared with **82** for the forest. Open **Past forecasts**, pick your item, then expand **Inspect this item's R² and unusual misses**.

![Six-month packaging example. The forest leads on pooled R², while last year's forecast leads for DEMO-01 on both R² and total absolute error.](docs/r2-product-comparison.png)

**One month missed badly. Should I retrain?** Start with the miss in units. The **error z-score** shows how far that miss was from this item's usual signed error for the same method and lead time. Check the order ledger for a promotion, delayed shipment, stockout or unit change. A one-off event may call for a dated planner override. A repeated shift deserves a new comparison using later orders.

**Can a z-score near zero hide a problem?** Yes. Suppose the model usually forecasts 15 to 25 cases too few, averaging 20. The next time it underestimates demand by 20 cases, the error z-score is zero. Look at the signed errors in cases and the **Bias (%)** column to see the recurring shortfall.

**Why is my score blank or negative?** R² needs variation in the actual quantities. With flat sales, compare misses in units. A negative R² means the forecasts had more squared error than the average actual quantity over the scored period. That average is known only afterward. A blank z-score means the app lacks five eligible prior errors or those errors were all identical. [Formulas and worked example](docs/methodology.md#reading-the-two-scores)

**Our test looked great. Why did the next order disappoint?** Recreate the day the purchase order was due. Use the lead time the buyer actually had. Remove any inputs learned later, including revised sales estimates. Compare the methods on the same products and months. If you chose settings after seeing the test results, save the new forecast now and check it against fresh orders. [Run a purchasing pilot](#try-a-purchasing-pilot)

**Sales dropped to zero. Should I enter zero demand?** Ask whether the customer could actually buy the part that month. A confirmed month with no demand can be recorded as zero. A stockout or a missing transaction file needs investigation. Filling either with zero can teach the model that demand disappeared.

## Follow one decision tree

At the end of September, the packing team has to estimate October demand for DEMO-04. Last October it sold 265 units. A decision tree looks for past examples with similar seasonal sales and recent demand, then uses the quantities that followed to estimate October orders.

![Animated path through one fitted regression tree for fictional product DEMO-04. Historical sales lead to a leaf estimate of 171 units. Averaging 120 trees gives 186.1 units for October.](docs/decision-tree-tour.gif)

The animation follows four actual splits in tree 118 of the demo’s 120-tree forest. Its leaf estimates **171 units**. Across the full forest the estimate is **186.1 units**. When October closes at **164 units**, the forest misses by **22.1 units**, compared with **101 units** for the seasonal rule. That is one fictional product-month. The six-item results above show why the same check matters for every product.

## Why forecast quality matters on the factory floor

NIST reports that roughly **91% of U.S. manufacturing establishments have fewer than 100 employees**. For a plant where the buyer also manages inventory, a forecasting tool has to fit into the time between receiving orders and committing to the next run. This lab starts with a spreadsheet the buyer already understands and gives them a forecast they can challenge in cases or parts. [NIST Manufacturing Extension Partnership](https://www.nist.gov/blogs/manufacturing-innovation-blog/manufacturers-identify-top-challenges-they-expect-face)

- **Food production.** A condiment manufacturer in Thailand used sales-team forecasts to plan production. For one product, its existing method had a **10.14% mean absolute percentage error** on the test set. A hybrid time-series and neural-network model recorded **5.15%**. That product-level comparison is a useful starting point for a packaging team deciding where to trial a different forecast. [Phumchusri & Sirimak, 2024, Table 3](https://www.ijml.org/vol14/IJML-V14N1-1149.pdf)
- **Automotive components.** An engine-component supplier needed monthly demand estimates **six weeks in advance**. In its published comparison, a random forest had a **mean absolute scaled error of 0.29**, versus **0.88** for a three-month moving average. Lower values indicate smaller scaled errors. The lead time matters because a forecast must arrive while buyers can still change an order. [Automotive OEM Demand Forecasting, 2021, Table 6](https://www.mdpi.com/2076-3417/11/15/6787)

Those studies evaluated their own models and manufacturers. Demand Forecast Lab gives another plant a way to run that test with its own sales history before changing purchasing practice. To measure operational impact, a team can pilot selected items and record forecast misses alongside excess packaging, expedited orders and stockouts.

## Start here: guided local app

On Windows, install Python 3.11 or newer and double-click **START_APP.bat**. It installs the app on first use and opens it in your browser. [Windows launcher](START_APP.bat) · [Setup and troubleshooting](docs/getting-started.md)

![Cursor tour of the app with synthetic sales. Set the test window, compare methods, inspect item-level errors, and download a forecast.](docs/forecasting-app-tour.gif)

| At the planning meeting | In the app |
|---|---|
| **Replay the last six decisions.** What could we have known when we ordered? | Choose **Seasonal demo**, set **Forecast horizon** to **1 month** and **Past forecast dates** to **6**. Keep **Guide me** and select **Run backtest**. |
| **Check the portfolio.** Was the improvement consistent across months? | Open **Model comparison**. Read the weighted error (WAPE), then inspect **Error over time** for the months behind the ranking. |
| **Investigate an exception.** Why stick with last year’s number for DEMO-01? | Open **Error analysis**, choose **Random Forest**, and find DEMO-01 in the item table. In **Past forecasts**, select that item to see the misses against actual demand. |
| **Record the next decision.** What will we check when orders close? | Open **Future forecast → Save a pilot** to follow the pair into the next order cycle. **Download forecast CSV** also exports estimates from every method. |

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
