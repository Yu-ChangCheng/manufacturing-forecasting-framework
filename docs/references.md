# Research and data references

These sources explain the methods and provenance behind this educational implementation. They do **not** validate this repository's demonstration scores or imply that its authors studied, endorsed, or used this software. The software has its own [citation file](../CITATION.cff).

## Sales knowledge and the model forecast

A sales rep may learn about a promotion weeks before it appears in a shipment record. How often does acting on that information improve the forecast? In a study of more than 60,000 forecasts and outcomes at four supply-chain companies, planners' adjustments improved accuracy on average at three companies. Small adjustments often made forecasts worse. [Fildes, Goodwin, Lawrence & Nikolopoulos, 2009](https://doi.org/10.1016/j.ijforecast.2008.11.010)

A later analysis covered roughly 147,000 forecasts from six studies. Across datasets, the typical result was that adjustments improved accuracy and bias for just over half the items. For a local pilot, save the team's independent estimate and the model's before orders close. Compare misses on the same items and months. If the goal is to give time back to the team, also record minutes spent preparing and reviewing each cycle. Accuracy scores alone cannot tell you how much work the team saved. [Fildes, Goodwin & De Baets, 2025](https://doi.org/10.1016/j.ijforecast.2024.07.006)

## Random Forests

Breiman, L. (2001). Random Forests. *Machine Learning, 45*, 5–32. [https://doi.org/10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324).

This is the original Random Forest paper. The framework uses scikit-learn's `RandomForestRegressor` with lag, rolling-mean, item, and calendar features. The paper does not establish a particular accuracy level for this data or this implementation.

## Ridge regression

Hoerl, A. E., & Kennard, R. W. (1970). Ridge Regression: Biased Estimation for Nonorthogonal Problems. *Technometrics, 12*(1), 55–67. The app uses the squared-error objective with an L2 penalty and fits an unpenalized intercept. The direct and seasonal residual variants change the response supplied to the same estimator. [Original paper](https://doi.org/10.1080/00401706.1970.10488634) · [scikit-learn Ridge](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)

## Long short-term memory

Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation, 9*(8), 1735–1780. The paper introduced the recurrent memory architecture. The CLI uses the modern Keras LSTM layer with input, forget, and output gates. [Original paper](https://doi.org/10.1162/neco.1997.9.8.1735) · [Keras LSTM layer](https://keras.io/api/layers/recurrent_layers/lstm/)

## Transformer

Vaswani, A., et al. (2017). Attention Is All You Need. *Advances in Neural Information Processing Systems, 30*. [Paper](https://papers.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html).

The paper introduces the Transformer. This project applies an encoder block to numeric demand windows using Keras multi-head self-attention. [Keras MultiHeadAttention](https://keras.io/api/layers/attention_layers/multi_head_attention/)

## Rolling-origin evaluation

Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: An analysis and review. *International Journal of Forecasting, 16*(4), 437–450. [https://doi.org/10.1016/S0169-2070(00)00065-0](https://doi.org/10.1016/S0169-2070(00)00065-0).

The review discusses out-of-sample evaluation and rolling origins. Our app and CLI refit at each test origin; the notebook instead tunes on earlier folds and holds out later origins for one fixed model. [Methodology](methodology.md#two-evaluation-paths) specifies both protocols.

## Intermittent demand

Syntetos, A. A., & Boylan, J. E. (2005). The accuracy of intermittent demand estimates. *International Journal of Forecasting, 21*(2), 303–314. [https://doi.org/10.1016/j.ijforecast.2004.10.001](https://doi.org/10.1016/j.ijforecast.2004.10.001).

The paper compares approaches for intermittent demand and develops the approximately bias-corrected Croston estimate now commonly called the Syntetos–Boylan approximation (SBA). This repository includes SBA as a baseline, not as an automatic replacement for empirical backtesting.

Syntetos, A. A., Boylan, J. E., & Croston, J. D. (2005). On the categorization of demand patterns. *Journal of the Operational Research Society, 56*(5), 495–503. [https://doi.org/10.1057/palgrave.jors.2601841](https://doi.org/10.1057/palgrave.jors.2601841).

The app reports the paper's descriptive demand-pattern categories using average inter-demand interval (ADI) and squared coefficient of variation (CV²). Categories depend on the observed period and do not prove which model will win on future data.

## Forecast uncertainty

Stankevičiūtė, K., Alaa, A. M., & van der Schaar, M. (2021). Conformal time-series forecasting. *Advances in Neural Information Processing Systems, 34*. [Paper](https://papers.neurips.cc/paper_files/paper/2021/hash/312f1ba2a72318edaaa995a67835fad5-Abstract.html).

The paper motivates lightweight uncertainty estimates for time-series forecasts. This repository uses a simpler, transparent absolute-residual range: each forecast uses errors from backtest targets observed by its origin month. Because item-level errors are pooled and serial dependence or drift may violate conformal assumptions, the app deliberately calls these **planning ranges**, not guaranteed confidence intervals.

Romano, Y., Patterson, E., & Candès, E. J. (2019). Conformalized quantile regression. *Advances in Neural Information Processing Systems, 32*. [Paper](https://proceedings.neurips.cc/paper_files/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html).

This paper provides broader background on finite-sample conformal calibration and adaptive interval width. The present implementation does not reproduce conformalized quantile regression.

## Forecast accuracy measures

Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting, 22*(4), 679–688. [https://doi.org/10.1016/j.ijforecast.2006.03.001](https://doi.org/10.1016/j.ijforecast.2006.03.001).

This review explains limitations of common error measures and proposes MASE. We cite it as background for reporting more than one score and checking zero-demand cases. **The ±25% hit rule, its threshold, and the specific WAPE and bias definitions in this project are our stated evaluation choices, not results attributed to this paper.**

## Public demonstration data

Godahewa, R., Bergmeir, C., Webb, G. I., Hyndman, R. J., & Montero-Manso, P. (2021). Monash Time Series Forecasting Archive. *NeurIPS Datasets and Benchmarks 2021*. [Paper](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/file/eddea82ad2755b24c4e168c5fc2ebd40-Paper-round2.pdf).

The archive includes the Car Parts Sales dataset. This repository contains a five-series teaching subset and a separate [full-archive replay](car-parts-replay/README.md) prepared from its [Hugging Face copy and data card](public-data.md), which includes transformation notes and license details. The paper documents the archive, not our demo's model performance.

## Implementation tutorial

scikit-learn developers. [Lagged features for time series forecasting](https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html). Accessed 2026-10-07.

This official example illustrates lag construction and the need for a time-aware evaluation. Its model and exact split differ from ours; our own code and [methodology](methodology.md) define this repository's behavior.

## Why forecast quality matters on the factory floor

NIST reports that roughly **91% of U.S. manufacturing establishments have fewer than 100 employees**. For a plant where the buyer also manages inventory, a forecasting tool has to fit into the time between receiving orders and committing to the next run. This lab starts with a spreadsheet the buyer already understands and gives them a forecast they can challenge in cases or parts. [NIST Manufacturing Extension Partnership](https://www.nist.gov/blogs/manufacturing-innovation-blog/manufacturers-identify-top-challenges-they-expect-face)

- **Food production.** A condiment manufacturer in Thailand used sales-team forecasts to plan production. For one product, its existing method had a **10.14% mean absolute percentage error** on the test set. A hybrid time-series and neural-network model recorded **5.15%**. That product-level comparison is a useful starting point for a packaging team deciding where to trial a different forecast. [Phumchusri & Sirimak, 2024, Table 3](https://www.ijml.org/vol14/IJML-V14N1-1149.pdf)
- **Automotive components.** An engine-component supplier needed monthly demand estimates **six weeks in advance**. In its published comparison, a random forest had a **mean absolute scaled error of 0.29**, versus **0.88** for a three-month moving average. Lower values indicate smaller scaled errors. The lead time matters because a forecast must arrive while buyers can still change an order. [Automotive OEM Demand Forecasting, 2021, Table 6](https://www.mdpi.com/2076-3417/11/15/6787)

Those studies evaluated their own models and manufacturers. Demand Forecast Lab gives another plant a way to run that test with its own sales history before changing purchasing practice. To measure operational impact, a team can pilot selected items and record forecast misses alongside excess packaging, expedited orders and stockouts.
