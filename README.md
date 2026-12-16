# Demand Forecast Lab

[![CI](https://github.com/Yu-ChangCheng/manufacturing-forecasting-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/Yu-ChangCheng/manufacturing-forecasting-framework/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

Compare machine-learning forecasts with simple planning rules on the same item-months. See how accuracy changes with lead time and which products account for the largest misses.

![Walkthrough of the local forecasting lab using synthetic sales. Set the test window, run the models, explore item errors and past forecasts, then download the estimates.](docs/forecasting-app-tour.gif)

[Run the app](#start-here-guided-local-app) · [Try a research experiment](docs/research-experiments.md) · [Run the planning notebook](notebooks/monthly_demand_workbench.ipynb)

## Start here: guided local app

On Windows, install Python 3.11 or newer and double-click [START_APP.bat](START_APP.bat). It installs the app on first use and opens it in your browser. Uploaded files are processed locally.

On Windows PowerShell, from this repository folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[app]"
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Choose **Seasonal demo**, set **Past forecast dates** to **12**, and select **Run backtest** to reproduce the [demo results](docs/random-forest-demo.md). In **Future forecast**, select **Download forecast CSV** to save the estimates. Press `Ctrl+C` in PowerShell to stop the app.

## What can you learn?

| Question | Where to look |
|---|---|
| Does ML improve on a simple forecast? | **Model comparison** ranks models by weighted error and shows how it varies by month. |
| Which items explain the difference? | **Error analysis** compares each model with last year's quantity. Read the change in units or download the full table. |
| Does last year's demand help the model learn? | Add **Direct ridge** alongside **Seasonal residual ridge**. Both use the same 24 monthly lags. |
| What should I plan for? | Inspect **Past forecasts**, then open **Future forecast** for item estimates and historical-error ranges. |

The bundled seasonal demo uses fictional sales. The [public car-parts sample](docs/public-data.md) offers a harder test with irregular demand. On the six-month evaluation window in the research guide, direct ridge had the lowest one-month WAPE among the four tested methods on car parts. Random Forest led at three and six months. [Reproduce the experiment and see all scores](docs/research-experiments.md).

## Train on your own data

In the app, choose **Use my own file** and map the date, item, and quantity columns. CSV and Excel are supported. The CLI expects one row per item per calendar month with columns `month,item_id,quantity`. Use the first day of the month and resolve missing quantities before training. [Data preparation and troubleshooting](docs/getting-started.md)

```sh
python -m pip install -e .
mfg-forecast backtest --data examples/hf_car_parts_sample.csv --horizon 3 --origins 6 --models seasonal_naive,ridge,seasonal_ridge,random_forest
mfg-forecast forecast --data examples/hf_car_parts_sample.csv --horizon 3 --models seasonal_ridge
```

To compare a previously saved forecast, pass `--benchmark your_saved_forecasts.csv` to the backtest. For a rolling multi-horizon comparison, run `python scripts/compare_horizons.py --data examples/hf_car_parts_sample.csv` from the repository root.

## Workbench and methods

Seasonal residual ridge starts with last year's demand for the target month, $b$, and learns a correction in units, $\Delta$. Its forecast is $\hat y=\max(0,b+\Delta)$. If last June sold 80 units and the estimated correction is +12 units, the June forecast is **92 units**. The methods guide works through how the correction is learned and how trees, recurrent memory, and attention approach the same forecast. [Model explanations and equations](docs/methodology.md)

- Start with the [manufacturing planning notebook](notebooks/monthly_demand_workbench.ipynb). Run each model beside its formula, compare the same six decisions, and inspect the items where last year’s forecast won. [Preview the eight-model comparison](docs/planning-demo-forecasts.png) · [Notebook setup](docs/technical-workbench.md)
- Use the [advanced workbench](notebooks/random_forest_workbench.ipynb) to select features, tune Random Forest on chronological folds, and save a reloadable model.
- Install the optional attention model with `python -m pip install -e ".[app,transformer]"` and select **Transformer** in the app. The CLI also supports the optional LSTM.
- Read the [methodology](docs/methodology.md) for equations, calibration and evaluation limits, the [research references](docs/references.md) for sources, or the [Random Forest tutorial](docs/random-forest-demo.md) for a worked example.
- Run the test suite with `python -m pip install -e ".[test]"` and `python -m pytest -q tests`.

## License and data

The framework is [MIT licensed](LICENSE). See [CITATION.cff](CITATION.cff) to cite it and [public data attribution](docs/public-data.md) for the car-parts sample. Use the app locally for private files and keep those records out of version control.
