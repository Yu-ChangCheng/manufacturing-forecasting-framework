# Forecasting methods and evaluation

Suppose a planner has sales through March and needs a June forecast. Every method receives the same cutoff and three-month lead time. What changes is how each turns the available history into a quantity.

| Method | How it produces the June estimate | Where to try it |
|---|---|---|
| Last month | Carries March demand forward. | App, CLI, notebook |
| Same month last year | Reuses last June's demand. | App, CLI, notebook |
| Intermittent-demand SBA | Combines typical order size with the typical gap between orders. | App, CLI, notebook |
| Direct ridge | Learns a weighted sum of the last 24 monthly quantities plus an intercept. | App, CLI, planning notebook |
| Seasonal residual ridge | Starts from last June and learns how much to add or subtract. | App, CLI, planning notebook |
| Random Forest | Averages estimates from trees trained on historical examples with similar features. | App, CLI, notebook |
| LSTM | Reads demand in sequence, updating a learned memory each month. | CLI and planning notebook with TensorFlow |
| Transformer encoder | Learns how much weight to give each observed month when combining information across the window. | App, CLI, notebook with the Transformer extra |

## Forecast origin, target, and features

Let $y_{i,t}$ be the observed nonnegative quantity for item $i$ in month $t$. An **origin** $o$ is the last month with known actuals. A **horizon** $h$ is 1–12 months, giving target month $o+h$. Only data dated at or before $o$ may enter a forecast for that target.

## Random Forest

A regression tree splits historical examples into groups using questions about their features. For example, a split on calendar month followed by a split on recent average demand can distinguish items with similar recent sales but different seasonal peaks. Each leaf estimates demand from its training examples. The forest averages trees trained on bootstrap samples, reducing dependence on any single partition. [Breiman (2001)](references.md#random-forests)

The app and CLI feature vector $x_{i,o,h}$ contains an item identifier, target calendar month, horizon, selected lags, and rolling means. With `lag_1` defined as the most recent known quantity:

$$
\operatorname{lag}_{\ell}(i,o)=y_{i,o-\ell+1}, \qquad
\operatorname{mean}_{w}(i,o)=\frac{1}{w}\sum_{j=0}^{w-1}y_{i,o-j}.
$$

The command-line tool uses lags 1, 2, 3, 6, 12, and 24 and rolling windows 3, 6, and 12. The [workbench notebook](technical-workbench.md) lets you change them. The item identifier is one-hot encoded. The fitted forest of $B$ regression trees produces a nonnegative point forecast:

$$
\hat y_{i,o+h}=\max\!\left(0,\frac{1}{B}\sum_{b=1}^{B} T_b(x_{i,o,h})\right).
$$

Here $T_b(x)$ is tree $b$'s estimate in units. The app and CLI fit 120 trees with at least two training examples per leaf. Because each leaf averages observed targets, a sustained rise above all previous demand levels is difficult for the forest to extrapolate. The notebook exposes the tree settings for experiments.

## Direct and seasonal residual ridge

Both regressions use the same 24 consecutive observations per item, the same ridge penalty of one, and an unpenalized intercept. Each training window and its target are divided by the mean of the last 12 values in that window, with a minimum scale of one. Windows are pooled across items with complete histories at the origin. A training label is available only after its target month has been observed.

Let $s_j$ be the scale of training window $j$, $x_j$ its 24 quantities divided by $s_j$, and $y_j$ the observed target in units. Choose a starting forecast $b_j$ in units. **Direct ridge** sets $b_j=0$. **Seasonal residual ridge** sets $b_j$ to the quantity from the same calendar month one year before the target. Each model fits its own intercept $a$ and lag weights $w$ by minimizing

$$
\sum_j \left(\frac{y_j-b_j}{s_j}-a-w^\top x_j\right)^2
+ \lambda \lVert w\rVert_2^2,\qquad \lambda=1.
$$

The penalty shrinks the lag weights, which helps when neighboring months carry similar information. With a new window $x$, scale $s$, and starting forecast $b$, the forecast in units is $\hat y=\max(0,b+s(a+w^\top x))$. For example, if last June sold 80 units, the scale is 100 units, and the fitted residual model predicts a normalized correction of 0.12, the June estimate is **92 units**. This example illustrates the arithmetic. The research guide reports measured results for both versions. [Ridge regression](references.md#ridge-regression) · [Side-by-side experiment](research-experiments.md)

## Long short-term memory (LSTM)

The LSTM reads the 24 observed quantities in order. At each month $t$, learned gates decide how much previous memory to retain and how much new information to write. Its central update is

$$
c_t=f_t\odot c_{t-1}+i_t\odot g_t.
$$

Here $c_t$ is the memory vector, $f_t$ and $i_t$ are forget and input gates with values between zero and one, $g_t$ is candidate content, and $\odot$ denotes elementwise multiplication. A spike can therefore affect memory differently from a sustained increase. An output gate controls how much of the updated memory appears in the hidden state. [LSTM paper and Keras layer](references.md#long-short-term-memory)

The CLI divides each window by its 24-month mean (floored at one unit) and feeds it to a 24-unit LSTM. A linear layer maps the final hidden state to a forecast-to-scale ratio. Training minimizes mean squared error on that ratio. Prediction restores units and clips at zero. The CLI requires at least 24 labeled windows pooled across items and defaults to 15 training epochs.

## Transformer encoder

Each input month contributes four features: demand divided by the known window's mean (floored at 1), sine and cosine of the calendar month, and relative position in the window. The app and CLI use 24 months. The advanced Random Forest workbench uses the lookback selected for the forest so both models can score the same rows. A shared encoder learns across items from one training example per historical window.

A learned projection maps each month's features to a vector. In one attention head, the rows of $Q$, $K$, and $V$ are learned query, key, and value vectors for the observed months. The head computes

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V.
$$

The dot products measure how well one month's query matches each month's key. Dividing by the square root of the key dimension $d_k$ sets the scale. Row-wise softmax turns the scores into weights that sum to one. Each output is a weighted combination of the value vectors, giving the encoder a way to use a distant seasonal peak alongside recent demand. [Vaswani et al. (2017)](references.md#transformer)

The default encoder uses four heads and a 32-dimensional representation. Residual connections, normalization, and a feed-forward layer refine the representations. A linear layer reads the last encoded month and predicts normalized target demand. Training minimizes mean squared error on that ratio. Prediction restores units and clips at zero. The encoder can attend across the entire input because all input months have already been observed at the forecast origin.

## Baselines

The **last-month** forecast is $y_{i,o}$. It asks what would happen if the current level persisted. The **same-month-last-year** forecast is $y_{i,o+h-12}$ for the supported horizons of one through twelve months. It asks what would happen if the annual pattern repeated.

**Syntetos–Boylan approximation (SBA).** A spare part may sell in batches separated by months of zero demand. Whenever a positive sale occurs, SBA updates its smoothed size $z$ in units and smoothed interval $p$ in months. It estimates monthly demand as $\hat y=(1-\alpha/2)z/p$. With the default $\alpha=0.1$, a smoothed order size of 20 units and an interval of four months give **4.75 units per month**. The same rate applies at each horizon. An all-zero history returns zero. [Syntetos and Boylan (2005)](references.md#intermittent-demand)

## Demand-pattern profile

For an item observed over $T$ months with $n_+$ positive-demand months, the app reports

$$
\operatorname{ADI}=\frac{T}{n_+}, \qquad
\operatorname{CV}^2=\left(\frac{\operatorname{sd}(y\mid y>0)}{\operatorname{mean}(y\mid y>0)}\right)^2.
$$

Using the [Syntetos–Boylan–Croston categorization](references.md#intermittent-demand), ADI 1.32 and CV² 0.49 divide the sample into smooth, erratic, intermittent, and lumpy patterns. The values are descriptive and can change with the observation window. The software never chooses a model from the label alone; every candidate still needs a time-respecting backtest.

## Two evaluation paths

**Guided app, planning notebook and command-line backtest.** For each selected origin and horizon, the tool forms training rows whose target labels were observed by that origin, fits a new model, makes forecasts, then scores them against later actuals. This is a rolling-origin retrospective test. When an external forecast CSV is supplied, every method is compared on the same item, origin, and target rows. Historical external forecasts should have been saved before the corresponding actuals were known.

**Advanced Random Forest workbench.** The notebook reserves the last `TEST_ORIGINS` as a final holdout. Training labels must have target dates on or before the **first** test origin. Optional hyperparameter search uses earlier rolling validation folds only. It then fits **one model** on the pre-holdout training data and scores that fixed model across the holdout origins. Later holdout origins can use actuals that became known by those origins as lag inputs, but model parameters stay fixed during the holdout. After evaluation, a separate final model may be trained on all observed history for future use. Changing settings after looking at the holdout score uses up that holdout as an unbiased test; evaluate on new later data before making a strong performance claim.

For either path, publish the item and month coverage, forecast horizon, number of origins, model settings, baseline definitions, and the date each input would have been available. Tashman's [rolling-origin review](references.md#rolling-origin-evaluation) motivates evaluating forecasts at multiple historical decision points. A prospective test with forecasts archived before outcomes occur is stronger evidence of operating performance than a retrospective simulation.

## Metrics on matched rows

For $N$ matched item-origin-target rows, let $y_j$ be the actual quantity and $\hat y_j$ the forecast. This project's **within ±25% hit rate** is:

$$
\operatorname{Hit}_{25}=\frac{1}{N}\sum_{j=1}^{N}
\mathbf{1}\!\left\{|\hat y_j-y_j|\leq 0.25|y_j|\right\}.
$$

Each row gets equal weight. If $y_j=0$, only an exact zero forecast counts as a hit (subject to a tiny numerical tolerance in the code). A percentage such as “80% versus 65%” needs its two hit counts, common denominator, same item-month rows, horizon, time period, and zero rule to be meaningful.

**Weighted absolute percentage error (WAPE)** and **signed bias ratio** are:

$$
\operatorname{WAPE}=\frac{\sum_{j=1}^{N}|\hat y_j-y_j|}{\sum_{j=1}^{N}|y_j|},
\qquad
\operatorname{Bias}=\frac{\sum_{j=1}^{N}(\hat y_j-y_j)}{\sum_{j=1}^{N}|y_j|}.
$$

WAPE gives high-volume rows more influence than the unweighted hit rate. Positive bias means aggregate overforecasting; negative bias means underforecasting. Both ratios are undefined when the total absolute actual quantity is zero, and the tool leaves them blank. No single metric describes every planning cost. Hyndman and Koehler's [forecast-accuracy review](references.md#forecast-accuracy-measures) is useful context for metric choice; it does not establish this repository's ±25% rule.

## Reading the two scores

**R² asks how large the squared misses were relative to the variation in actual demand.** For the rows being inspected, let $\bar y$ be their mean actual quantity. The score is

$$
R^2=1-\frac{\sum_j(y_j-\hat y_j)^2}{\sum_j(y_j-\bar y)^2}.
$$

A perfect forecast scores 1 when actuals vary. Matching the squared error of that period's mean scores 0. A worse forecast scores below 0. The mean is a retrospective point of comparison. Buyers can test a usable alternative by comparing against last year's sales or a forecast saved by their team. The framework leaves R² undefined for a single observation or constant actuals. The portfolio table pools all scored rows. The item view recomputes both sums for that product. Products with very different demand levels can give those comparisons different rankings. [Scikit-learn R² definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html)

**The error z-score asks whether a completed month's miss was unusual for that forecast.** Define the signed error $e=y-\hat y$ in units. Positive means demand exceeded the estimate. For each item, method and lead time, take only earlier errors whose actual quantities were known by the current forecast origin. With their mean $\bar e$ and sample standard deviation $s_e$, the app displays

$$
z=\frac{e-\bar e}{s_e}.
$$

Suppose the last five eligible misses were −4, −2, 0, +2 and +4 cases. They average zero and their sample standard deviation is about 3.16 cases. A new miss of +8 cases gives **z ≈ +2.53**. That gives a planner a reason to inspect the order. It supplies no probability that the model failed. Persistent underforecasting can produce an ordinary z-score because centering subtracts the historical bias. Check **Bias (%)** and the original case counts as well. The app leaves z blank until at least five prior errors are available with positive spread. Five is a display threshold; short and intermittent histories can produce unstable scores. [Standard score definition](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.zscore.html)

## Residual planning ranges

For nominal coverage $c$ and $n$ archived absolute errors $e_j=|y_j-\hat y_j|$, the framework selects the conservative order statistic

$$
q_c=e_{(\min\{n,\lceil(n+1)c\rceil\})}
$$

and reports $[\max(0,\hat y-q_c),\hat y+q_c]$. The forecast origin is the last observed month. At origin $o$, historical and future ranges use only finite errors with target month $t \le o$, pooled across items for the same model. For example, a forecast issued in January for April first contributes an error at the April origin. Until enough targets have been observed, the range stays blank. When using the Python API with historical forecasts, supply both `origin_month` and `target_month`.

This procedure is influenced by [conformal time-series forecasting](references.md#forecast-uncertainty), but the app does **not** claim exact 90% conditional or item-level coverage. Dependence, distribution shift, pooled heterogeneous items, small calibration samples, and retrospective model selection can all change observed coverage. Treat the output as a transparent historical-error range for planning and scenario discussion.

## Single-cycle order cost

The buyer commits before knowing demand. Given forecast $F$, opening stock $S$ and scheduled receipts $R$, the net order is $Q=\max(0,\lceil F-S-R\rceil)$. The full-forecast comparison orders $\lceil F\rceil$ units. Both new orders arrive on time.

If $L$ receipt units are delayed and $E$ of them are expedited, supply available by the deadline is $A=S+Q+R-L+E$. At tested demand $D$, closing stock is $I=\max(A-D,0)$ and unmet demand is $U=\max(D-A,0)$. The chart prices **one cycle** as $hI+pU+eE$ using your holding, shortage and extra freight rates. The wait and expedite rows restore zero or all of the delayed units, respectively.

Purchase price, standard freight, safety stock, later recovery and order minimums are outside this comparison. The receipt scenario holds the original order fixed. The break-even quote is the holding and shortage cost avoided by restoring the receipt, divided by the units restored. With zero delayed units there is no freight decision.

## Limits of this example

- The synthetic sample is designed to teach the workflow, not validate performance on a real factory. The public car-parts subset is also a teaching sample, not an independent adoption study.
- The code requires complete monthly histories. It does not automatically handle product launches, discontinuations, stockouts, promotions, price changes, hierarchy reconciliation, or causal drivers beyond the target month.
- Intermittent demand and zero months deserve separate analysis. SBA and demand-pattern labels are diagnostic baselines, not an inventory policy. A good WAPE can coexist with a weaker hit rate, and vice versa.
- The residual ranges summarize past errors; they are not guaranteed confidence intervals and do not encode asymmetric overstock and shortage costs.
- Production use needs source-data governance, monitoring, retraining rules, access control, and human review. Forecast quality can drift as demand changes.

To extend the framework, first record a baseline and prospective predictions. Add a feature only if its value would truly have been known at each origin. Keep added complexity when it improves the chosen out-of-sample measure on comparable rows.
