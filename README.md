# Demand Forecast Lab

[![CI](https://github.com/Yu-ChangCheng/manufacturing-forecasting-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/Yu-ChangCheng/manufacturing-forecasting-framework/actions/workflows/ci.yml)
[![License MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A packaging buyer forecasts demand of 120 cartons next month. There are 30 on the shelf and 20 due from a supplier. She orders 70. **If the supplier runs late, what is it worth paying to get those 20 cartons on time?**

Demand Forecast Lab helps manufacturing teams turn a sales spreadsheet into a decision they can check. Compare a model with your current forecast, test a late delivery, then come back after the month closes and see how the forecasts held up.

**[See a year of public results](docs/car-parts-replay/README.md)** · **[Run the local app](#start-here-guided-local-app)** · **[Try your data in the notebook](notebooks/monthly_demand_workbench.ipynb)**

## Try a purchasing pilot

![Six scenes take a buyer from the carton forecast to an order, a delayed shipment and a break-even freight quote.](docs/purchasing-pilot-story.gif)

In this fictional order, demand closes at 116. Without the receipt the buyer is **16 cartons short**. Waiting costs $128 at the assumed $8 per unit short. Rushing the receipt costs $60 in extra freight plus $8 to carry the four cartons left. **At $3 a carton, expedite. At $6, the two options tie. At $7, wait.** In **Pilot review → Try the fictional example**, change the quote or the demand and watch the decision move. [See the cost breakdown](docs/order-cost-comparison.png)

$$
C = h\,\max(A-D,0) + p\,\max(D-A,0) + eE
$$

For the target month, $A$ is supply available on time, $D$ is demand and $E$ is the quantity expedited. Enter your own rates for stock left ($h$), unmet demand ($p$) and extra freight ($e$). The comparison covers one order cycle. [Order assumptions and formulas](docs/methodology.md#single-cycle-order-cost)

## Which forecast should I try?

Start with the rule your team uses today. In **Run seasonal demo**, the app chooses a challenger using earlier months, then checks it on later ones. If you have your sales team's dated forecasts, use those as the reference. Check the item you're about to order: one model can win overall and still lose on that item.

![Five scenes show how a Random Forest reduces total error across six fictional products but last year's rule forecasts DEMO-01 more closely.](docs/packing-line-story.gif)

**A test on public data.** Across 2,674 spare parts and 12 monthly decisions, direct ridge missed by about **276 fewer units** than repeating last month. It won **7 of 12 months**. Forecasting zero every time produced the smallest total absolute error, yet missed every unit sold. For a parts planner, what it costs to forecast too low can change which method is worth piloting. [Inspect the full replay, chart and downloadable forecasts](docs/car-parts-replay/README.md)

## Start here: guided local app

Download and extract the [repository ZIP](https://github.com/Yu-ChangCheng/manufacturing-forecasting-framework/archive/refs/heads/main.zip). On Windows with Python 3.11 or newer, double-click **START_APP.bat**. The first run installs the app and opens it in your browser. On macOS or Linux, run these commands in a Python environment from the extracted folder:

```sh
python -m pip install -e ".[app]"
python -m streamlit run streamlit_app.py
```

| What you want to do | Where to go |
|---|---|
| Try a forecast with no setup decisions | **Workspace → Run seasonal demo** |
| See where a model wins and loses over a year | **Workspace → Explore the public car-parts replay** |
| Check inventory and a supplier quote | **Forecast results → Order check** |
| Record an upcoming decision | **Future forecast → Save a pilot** before demand is known |
| Check whether the gains lasted | **Pilot review → Compare saved months** and open one reviewed sheet per month |

<details>
<summary>Watch the seven-step app tour</summary>

![Highlighted controls in the app show how to run a forecast, account for stock, save a pilot and compare freight quotes.](docs/forecasting-app-tour.gif)

</details>

## Train on your own data

Bring a CSV or Excel sheet with a date, an item and a quantity. Start with one product family in a common unit, such as cartons. Choose **Use my own file**, map the columns and set the lead time to the month when you actually have to place the order. If a stockout prevented sales, investigate the missing demand before recording a zero. Files stay on your computer when you run the app locally. [Walk through data preparation](docs/getting-started.md) · [Example CSV](examples/synthetic_rf_demo.csv)

## Forecast troubleshooting

If one month drives the result, inspect the gain after leaving that month out. If R² is high but one item keeps running short, check its signed errors in units. To track what happens next, save both forecasts before you order and record actual demand, rush orders and closing stock when the month ends. [Troubleshooting Q&A](docs/getting-started.md#forecast-troubleshooting) · [How to review several months](docs/getting-started.md#review-several-months-together)

## Explore the models

| To understand… | Open |
|---|---|
| How a tree turns past sales into a forecast | [Animated decision tree](docs/decision-tree-tour.gif) and [worked example](docs/random-forest-demo.md) |
| How methods perform on the same item-months | [Planning notebook with formulas and visual comparisons](notebooks/monthly_demand_workbench.ipynb) |
| How to select features, tune and save a Random Forest | [Advanced workbench](notebooks/random_forest_workbench.ipynb) |
| How the lead time changes the model ranking | [Reproducible experiments](docs/research-experiments.md) and [manufacturing studies and method references](docs/references.md) |

Software is licensed under MIT. The public car-parts data has separate attribution. [Software license](LICENSE) · [Data provenance](docs/public-data.md) · [Cite the software](CITATION.cff)
