# Demand Forecast Lab

[![CI](https://github.com/Yu-ChangCheng/manufacturing-forecasting-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/Yu-ChangCheng/manufacturing-forecasting-framework/actions/workflows/ci.yml)
[![License MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**You have to book packaging on Friday. Last year's sales suggest 265 cases. The Random Forest expects 186. Which number would you take to the buyer?**

![Replay of twelve fictional months. Three forecasts appear before demand is revealed. The clip pauses in June and October so you can make your own call.](docs/forecast-card-forecasts.gif)

Watch **October** in this fictional replay. With 79 cases between those estimates, a rep has a good reason to call the customer. Was last October unusually busy? The white dot lands at **164 cases**. Now watch **June**. Customers needed **283**. Last year's rule called for **285**.

Demand Forecast Lab lets a manufacturing team replay that conversation with its own sales history. Open a spreadsheet, choose a product, and see the forecasts you could have made before orders arrived. Sales brings what it knows about the customer. Purchasing can test how much to order with the stock on hand and a supplier's freight quote.

**[Watch the app walkthrough](#walk-through-the-app)** · **[Try it with your spreadsheet](#start-here-guided-local-app)** · **[Download the forecast replay (MP4)](https://raw.githubusercontent.com/Yu-ChangCheng/manufacturing-forecasting-framework/main/docs/forecast-replay.mp4)** · **[Read the replay in numbers](docs/random-forest-demo.md#the-four-cards-in-numbers)**

## Walk through the app

<img src="docs/parcel-hop.gif" width="48" alt="" /> Follow the orange parcel from a forecast to a purchase order.

![Seven screens from the live app show the seasonal demo, product selector, shortage weight, demand reveal, order comparison, pilot download and the same CSV reopened for review.](docs/forecasting-app-tour.gif)

Choose **Run seasonal demo**, then **DEMO-04** under **Planning item**. Follow that product from **Model comparison** to **Past forecasts** and **Order check**. Once the team chooses an order, save the dated estimates in **Future forecast → Save a pilot**. Reopen the CSV in **Pilot review → Open my sheet** when actual demand arrives. [Read the walkthrough at your own pace](docs/getting-started.md)

## Try a purchasing pilot

Open **Pilot review → Try the fictional example**. On trays, the buyer ordered **60** and demand reached **62**. On cartons, the model forecast **120** against last year's **90**, and customers needed **116**. Looking at both lines, the team can see which estimate came closer on the product each person buys or sells.

![The orange parcel hops toward the loading dock at a $3 freight quote, pauses at the $6 tie and stays put at $7. Waiting costs $128 in all three scenarios.](docs/parcel-freight-tour.gif)

**What would you pay to keep a delivery on time?** In **Order check**, try a different carton order. With 30 on the shelf and 20 due, buying 70 would cover the model's forecast of 120. If the delivery slips and demand reaches 116, the buyer is 16 cartons short. At an assumed $8 per carton short and $2 per carton left over, paying $3 per carton to rush the delivery makes sense. At $6 the two options tie. Try your supplier's quote and see where your decision changes. [See the cost breakdown](docs/order-cost-comparison.png)

<details>
<summary>Follow the carton order from the shelf to the loading dock</summary>

![Six scenes take a buyer from the carton forecast to an order, a delayed shipment and a break-even freight quote.](docs/purchasing-pilot-story.gif)

</details>

$$
C = h\,\max(A-D,0) + p\,\max(D-A,0) + eE
$$

For the target month, $A$ is supply available on time, $D$ is demand and $E$ is the quantity expedited. Enter your own rates for stock left ($h$), unmet demand ($p$) and extra freight ($e$). The comparison covers one order cycle. [Order assumptions and formulas](docs/methodology.md#single-cycle-order-cost)

## Which forecast should I try?

Start with the rule your team uses today. In **Run seasonal demo**, the app chooses a challenger using earlier months, then checks it on later ones. If you have your sales team's dated forecasts, use those as the reference. Compare both on the same products and months, then look at the item you're about to order. [Research on when planners improve a forecast](docs/references.md#sales-knowledge-and-the-model-forecast)

![Our orange parcel follows the penalty score. Ridge wins on DEMO-04 at equal weights and at three points per unit too low. At eight points, last year's rule wins.](docs/forecast-priority-tour.gif)

**Try the switch.** For DEMO-04, set **Which miss matters more? → Custom** to **8**. Last year's rule had more excess forecast units, but it never forecast too low in the three check months. With shortages weighted that heavily, it earns **216.0 points** against ridge's **230.8**. Lower is better. [See the quantities behind the scores](docs/getting-started.md#decide-which-miss-matters)

<details>
<summary><strong>Inside the forest</strong> · Follow one tree, then watch 120 estimates form a forecast</summary>

![A path through one fitted tree opens into a dot plot. As all 120 tree estimates appear, their running average settles near 159 cases.](docs/forecast-card-forest.gif)

</details>

<details>
<summary><strong>Backtest the decision</strong> · Move the cutoff and reveal the next six outcomes</summary>

![A rolling backtest advances from January to December. Cumulative absolute errors grow as the three methods face the same 72 item-months.](docs/forecast-card-backtest.gif)

</details>

<details>
<summary><strong>Estimate time for customer work</strong> · Try three monthly review budgets</summary>

![Three lines track illustrative hours freed across twelve cycles. With ten reps and one hour of monthly upkeep, 15-, 30- and 45-minute reviews return 78, 48 and 18 hours per year.](docs/forecast-card-time.gif)

Suppose ten reps each spend an hour entering forecasts every month. If a prepared forecast takes each rep 30 minutes to review and a planner spends one extra hour maintaining it, **four hours a month** become available for customer follow-up. Time a pilot from preparation through review to see what your team could use.

</details>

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
| See which forecast ran low or high on one product | Choose a **Planning item**, then try **Model comparison → Which miss matters more?** |
| Pause or scrub the featured replay | Use the player at the top of **Workspace** |
| Make the same comparison for your own product | **Forecast results → Past forecasts → Replay one month at a time** |
| Play a model, backtest or planning-time clip | **Workspace → More planning clips** |
| See where a model wins and loses over a year | **Workspace → Explore the public car-parts replay** |
| Compare waiting with paying for rush freight | **Order check → Supplier quote** shows each option's cost, shortage and stock left |
| Record an upcoming decision | **Future forecast → Save a pilot** before demand is known |
| Check whether the gains lasted | **Pilot review → Compare saved months** and open one reviewed sheet per month |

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
