# A plain-language guide to the forecasting app

You do not need to write code to use the app. You need a CSV or Excel `.xlsx` file with dates and actual quantities. The app helps you put those columns into a monthly table, compare methods on past months, and download a future estimate. It reads the first sheet of an Excel workbook.

![Five steps from CSV to forecast](workflow.svg)

## 1. Open the app

Install Python 3.11 or newer. On Windows, double-click [`START_APP.bat`](../START_APP.bat). It creates a local environment, installs the app packages, and opens the browser. The first run needs internet access for the package installation. You can inspect the short batch file before running it.

If you prefer PowerShell, open it in the repository folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[app]"
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

The browser opens a page served on your computer. Use **Workspace**, **Forecast**, and **Pilot review** to move around the app. A completed comparison stays under **View result** on the workspace during the current session. Download the forecast or pilot sheet to keep a copy after closing the browser. Keep PowerShell open while using it. To stop, press `Ctrl+C`. If your computer has more than one Python version, replace `python` in the first line with `py -3.13` or another installed version. The command-line workflow remains available in the [README](../README.md).

## 2. Learn with the fictional Random Forest example

Play the featured forecast replay on **Workspace**. It pauses in June and October while actual demand is still hidden. Choose the estimate you would take to the buyer, then watch the white dot appear. To do the same with your own spreadsheet, choose **Use my own file**, run a backtest, and open **Past forecasts**. Pick a product, turn on **Replay one month at a time**, then choose **Reveal actual demand** when you have made your call.

On the workspace, choose **Run seasonal demo**. It opens a completed comparison for six fictional items with a repeating yearly pattern and random noise. Choose **New forecast** on the results page to open the settings. Move **Past forecast dates** to **12** and click **Run backtest** to test every month of 2025 and reproduce the [illustrated result](random-forest-demo.md). Random Forest performs well on this designed example because its inputs include the calendar month and recent demand. Its score does not predict how well it will perform on your data.

Choose **New forecast → Public car-parts data** to see a less regular public dataset. Keep the default items, one-month horizon, and six past forecast dates. Click the same run button. This small Monash car-parts sample from Hugging Face contains intermittent demand and some zeros that the source originally inserted for missing observations. Random Forest does not lead on the ±25% hit rate here; inspect both the metric table and chart. Read the [source and attribution note](public-data.md) before quoting any result.

![A backtest hides later actuals until scoring](backtest-explained.svg)

## 3. Prepare your own CSV

Choose **Use my own file**. A simple CSV can look like this:

```csv
month,item_id,quantity
2022-01-01,PART-A,105
2022-02-01,PART-A,98
2022-03-01,PART-A,113
```

The app also accepts a file with separate `year` and `month` columns. If you have individual daily sales or transaction rows, choose **A transaction or daily record** so the app sums rows for each item and month. If your file already has one item-month row, choose **One item in one month**; duplicates will be flagged instead of silently summed. If you do not distinguish items, choose **All rows are one total**.

Use actual sold or demanded **quantities**, not dollar revenue or existing forecasts, in the quantity column. Resolve returns, canceled orders, nonnumeric cells, and negative values before uploading. A stockout can hide true demand, so sold quantity may be lower than demand.

**Missing months require your decision.** The app stops if an item skips a month. Check the source. Only check the zero-fill box when that item was active and its true demand was zero. Do not use zero to represent an unknown observation, a product not yet launched, or an unavailable record. The downloaded prepared CSV shows exactly which monthly history the model used.

Each selected item needs at least 24 months of earlier history plus later months to test. A one-month-ahead backtest at six forecast dates needs at least 31 consecutive months. More history and more varied time periods make the comparison more useful. Selected items must end in the same month in this beginner interface.

## 4. Read the backtest

**If you are choosing a forecast for the first time**, leave **Guide me** selected. Choose the lead time of a real order. If you commit to packaging in March for a June delivery, select three months. Click **Run backtest**, then read **Which forecast should I try?** in **Model comparison**. The suggested method is also named above the future forecast table and in the downloadable report.

The app tries last month, last year, a method for occasional orders, and regression and tree methods when enough training examples exist. It picks the strongest alternative using earlier results. On the default demo, it chooses with July–September sales and checks the choice on October–December. At longer lead times, any earlier sales still unknown when the check began are excluded from selection. Each method forecasts the same items at the same lead time.

**Pilot** means the challenger beat the reference on the selection period, had a smaller total miss on the later period and won more than half of those later months. **Keep** means the reference remains the starting point. If too few months are available, the app gives no recommendation. Three later months can reveal a fragile choice, but a short run can still favor a method by chance. Keep the choice fixed for the next purchasing cycle and save both forecasts before actual orders arrive. Repeatedly changing settings after viewing the later results turns them into development data.

The app compares:

| Method | Plain meaning |
| --- | --- |
| Last month | Predict the same quantity as the latest known month. |
| Same month last year | Predict the quantity from the corresponding month a year earlier. |
| Intermittent-demand SBA | Estimate the size and spacing of orders for parts that often have zero sales. |
| Random Forest | Learn patterns from preceding months and item IDs. It still uses only past information. |
| Direct ridge | Learn monthly demand with a regularized linear regression. |
| Seasonal residual ridge | Learn a correction to the same month last year. |
| Transformer (optional) | Learn how to weigh the past 24 months using self-attention. |
| Your saved forecast (optional) | A forecast recorded before the actual quantity was known. |

To enable the Transformer, run `python -m pip install -e ".[app,transformer]"` in the same environment that launches Streamlit. Restart the app, select **Transformer**, and begin with a few forecast dates. The app refits the model at each forecast date.

The **±25% hit rate** counts item-month forecasts whose error is no more than one-quarter of the actual quantity. If actual demand is zero, only a zero forecast is a hit. **WAPE** adds all absolute errors and divides by all actual quantities; lower is better. It gives high-volume observations more influence than the hit rate. **Bias** shows the overall direction of error: positive means overforecasting, negative means underforecasting.

The methods can rank differently under these measures. Use **Model comparison** to rank methods by weighted error and inspect the monthly trend. In **Error analysis**, choose a model to compare its misses item by item with the seasonal baseline. Download the comparison to keep the unit-level differences. Use **Past forecasts** to inspect one item against observed quantities, and **Future forecast** to read estimates for the same item across methods. Keep future forecasts saved before outcomes happen to measure real-world performance.

For a fair comparison with a sales team, expand **Optional: compare a forecast saved by your team**. Download its template. Each row needs the last month known when the forecast was made (`origin_month`), the month predicted (`target_month`), `item_id`, and `forecast_qty`. Both date columns use the first of the month, such as `2025-01-01`. The app scores all methods only on item, origin, and target combinations present in that saved file. A forecast reconstructed after actual sales became known is not a valid prospective comparison.

Check the coverage above the score table. If your saved file matches 12 of 36 available item-months, the scores describe those 12 observations. Open **See which months your saved forecast covered** to find dates with partial or zero coverage. The **Planning item** selector keeps all selected products available for ordering. An item with no matched history shows a message in **Past forecasts**.

### Decide which miss matters

Choose **Planning item** once. **Model comparison** first gives the recommendation across the selected products, then shows how many units each method missed in each direction for your item across the paired check months. Pick **Too low** to count a unit of underforecast three times as heavily as a unit of overforecast. **Too high** reverses the weights. The resulting points show how your priority would have changed the historical comparison. **Order check** uses stock, deliveries and dollar costs for the purchasing decision.

Try **DEMO-04** in the seasonal demo. Over the three later months, last year's rule never forecast below actual demand but overshot by 216 units in total. Ridge overshot by about 102 units and undershot by about 16. Ridge scores better when both misses count equally. Choose **Custom** and enter **8** points per unit below demand to see last year's rule come out ahead.

### Test an order

1. In the forecast results, choose your **Planning item**, open **Order check** and choose a forecast. To replay the animated example, open **Pilot review**, leave **Try the fictional example** selected and choose **Carton A**.
2. Enter the stock available at the start of the target month, receipts due that month, and the demand you want to test. Switch forecast methods for the same item to compare the resulting orders with the same demand, stock and freight assumptions. In a saved pilot, the demand starts at the entered actual when available. Trying a different value leaves the pilot record intact.
3. Enter the **Supplier quote** per unit expedited. Under **Delivery and cost assumptions**, set the delayed share and your cost per unit short or left. The two cards compare waiting and expediting for the same order and demand. Open **Check the quantities and costs** for the component chart and full table.
4. Try a supplier quote on each side of the break-even rate, then repeat at higher or lower demand. For the demo, $6 per carton is the tie. The threshold changes with demand, inventory and penalties.

![For the same fictional carton order, waiting costs 128 dollars and leaves 16 units short. Expediting costs 68 dollars and leaves four units in stock.](freight-options.png)

## 5. Download and review

To practice with two fictional products, choose **Pilot review** at the top of the app. The starter example opens with December demand filled in. Clear one actual quantity to see how pending orders affect coverage. Enter a zero to record a completed month with zero demand.

For your own purchasing cycle:

1. In **Future forecast → Save a pilot**, record how many units you ordered, if known. When comparing against your team’s forecast, enter its next dated estimate for each item. Save the original CSV before demand is known. The pilot includes items observed in both the selection and check periods. This option appears when the app has enough scored months for a comparison.
2. After the month closes, choose **Pilot review → Open my sheet**. Open that CSV. Enter actual quantities in the same units. Rush orders are counts. Closing stock is the quantity on hand at month end. Leave unknown values blank. The paired errors use only items with an actual quantity.
3. Select **Save pilot review** to keep your progress. Reopen that file to complete pending items later. The app recalculates the scores each time. Keep the original alongside the review so you can check what was known when you placed the order.

Save the report from **Model comparison**, historical predictions from **Past forecasts**, and the forecast CSV from **Future forecast**. Before placing an order, check the estimate against known promotions, supply interruptions, launches and unusual orders. When available, the planning range shows how widely earlier forecasts missed.

For private company data, run the app on a trusted local computer with approval to use the data. Keep the original file and downloaded results out of the public Git repository. Hosting the app on a shared server changes who may have access to uploaded information.

## Review several months together

Choose **Pilot review → Compare saved months**. Select one reviewed CSV per target month, using the same two methods, lead time and unit of measure across the same operation. If a sheet has been edited, choose its latest copy. The reviewer rejects overlapping months and mixed method pairs or leads. It recomputes errors from the saved forecasts and entered outcomes.

Each bar compares forecasts on paired items within a month. Only months with an actual for every listed item contribute to the headline. If the item mix changes or a month is missing, interpret the sequence accordingly. A zero actual is counted. A blank stays pending. **Download monthly results** includes over- and underforecast units, completion counts, and any fully reported rush-order and closing-stock totals for the individual month. Closing stock is a point-in-time quantity.

To try this without private data, choose **Explore public replay** in Pilot review. Change the reference to **Always zero** and the challenger to **Direct ridge**. Open **What if forecasting too low matters more?** and change the weight from 1 to 3. [Read the public replay](car-parts-replay/README.md)

## Forecast troubleshooting

**The model has a high R². Why would I keep last year's forecast for one product?** A model can distinguish a high-volume product from a low-volume one and still miss the seasonal swings that matter to a buyer. On the six-item demo, the forest leads across the portfolio. For DEMO-01, last year's forecast follows demand more closely and misses by **38 cases** across six months, compared with **82** for the forest. Open **Past forecasts**, pick your item, then expand **Inspect this item's R² and unusual misses**.

![Six-month packaging example. The forest leads on pooled R², while last year's forecast leads for DEMO-01 on both R² and total absolute error.](r2-product-comparison.png)

**One month missed badly. Should I retrain?** Start with the miss in units. The **error z-score** shows how far that miss was from this item's usual signed error for the same method and lead time. Check the order ledger for a promotion, delayed shipment, stockout or unit change. A one-off event may call for a dated planner override. A repeated shift deserves a new comparison using later orders.

**Can a z-score near zero hide a problem?** Yes. Suppose the model usually forecasts 15 to 25 cases too few, averaging 20. The next time it underestimates demand by 20 cases, the error z-score is zero. Look at the signed errors in cases and the **Bias (%)** column to see the recurring shortfall.

**Why is my score blank or negative?** R² needs variation in the actual quantities. With flat sales, compare misses in units. A negative R² means the forecasts had more squared error than the average actual quantity over the scored period. That average is known only afterward. A blank z-score means the app lacks five eligible prior errors or those errors were all identical. [Formulas and worked example](methodology.md#reading-the-two-scores)

**Our test looked great. Why did the next order disappoint?** Recreate the day the purchase order was due. Use the lead time the buyer actually had. Remove any inputs learned later, including revised sales estimates. Compare the methods on the same products and months. If you chose settings after seeing the test results, save the new forecast now and check it against fresh orders. [Run a purchasing pilot](../README.md#try-a-purchasing-pilot)

**Sales dropped to zero. Should I enter zero demand?** Ask whether the customer could actually buy the part that month. A confirmed month with no demand can be recorded as zero. A stockout or a missing transaction file needs investigation. Filling either with zero can teach the model that demand disappeared.

## Common problems

| Message | What to do |
| --- | --- |
| Duplicate item and month | Confirm whether rows are transactions that should be summed or a duplicate data error. |
| Missing month | Check the source; explicitly fill zero only when zero demand is true. |
| Not enough months | Add earlier history, reduce the test period, or choose a shorter forecast horizon. |
| Different last months | Select items whose records end in the same month. |
| Invalid quantity | Remove text, blanks, negative returns, and infinity values from the quantity column. |
