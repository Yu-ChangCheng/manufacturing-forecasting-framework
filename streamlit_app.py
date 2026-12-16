"""Local, guided CSV workflow for people who do not use Python day to day."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

from mfg_forecast.core import (
    LOOKBACK,
    add_benchmark_frame,
    backtest,
    benchmark_coverage,
    evaluate,
    forecast_at_origin,
    load_history,
)
from mfg_forecast.diagnostics import (
    add_error_z_scores,
    add_future_intervals,
    add_prequential_intervals,
    compare_item_errors,
    demand_profiles,
    replay_window,
)
from mfg_forecast.prepare import prepare_monthly_data
from mfg_forecast.pilot_ui import review_pilot, save_pilot
from mfg_forecast.order_ui import order_check
from mfg_forecast.selection import ModelCheck, check_models, guided_models
from mfg_forecast.tradeoff_ui import item_tradeoff
from mfg_forecast.transformer import TransformerConfig
from mfg_forecast.workspace_ui import masthead, workspace


ROOT = Path(__file__).resolve().parent
PUBLIC_SAMPLE = ROOT / "examples" / "hf_car_parts_sample.csv"
RF_DEMO = ROOT / "examples" / "synthetic_rf_demo.csv"
MODEL_NAMES = {
    "naive": "Last month",
    "seasonal_naive": "Same month last year",
    "croston_sba": "Intermittent-demand SBA",
    "random_forest": "Random Forest",
    "ridge": "Direct ridge",
    "seasonal_ridge": "Seasonal residual ridge",
    "transformer": "Transformer",
    "external_benchmark": "Your saved forecast",
}
METHOD_EXPLANATIONS = {
    "naive": "Repeat the latest observed month's quantity.",
    "seasonal_naive": "Use sales from the same calendar month one year earlier.",
    "croston_sba": "Estimate the usual size of a nonzero order and how many months pass between orders.",
    "ridge": "Weight the last 24 monthly quantities to estimate demand at your chosen lead time.",
    "seasonal_ridge": "Start with the same month last year and learn an adjustment from recent history.",
    "random_forest": "Average estimates from trees that group past months with similar demand patterns.",
    "transformer": "Learn how much attention to give each of the last 24 months when estimating demand.",
    "external_benchmark": "Continue with the forecast your team prepares before orders close.",
}


@dataclass
class ForecastRun:
    source: str
    note: str
    history: pd.DataFrame
    items: list[str]
    horizon: int
    origins: int
    models: tuple[str, ...]
    config: TransformerConfig | None
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    future: pd.DataFrame
    coverage: pd.DataFrame | None


def _guess(columns: list[str], names: tuple[str, ...]) -> int:
    lowered = [column.lower().strip() for column in columns]
    for name in names:
        if name in lowered:
            return lowered.index(name)
    return 0


def _read_table(data: bytes, name: str) -> pd.DataFrame:
    try:
        if name.lower().endswith(".xlsx"):
            return pd.read_excel(BytesIO(data), sheet_name=0, dtype="string", engine="openpyxl")
        return pd.read_csv(BytesIO(data), dtype="string")
    except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError, ValueError, OSError) as exc:
        raise ValueError("Could not read this file. Use a UTF-8 CSV or an ordinary .xlsx workbook and try again") from exc


def seasonal_history():
    return load_history(RF_DEMO), "Fictional packaging demo", "Fixed seasonal pattern plus random noise."


def _history() -> tuple[pd.DataFrame, str, str]:
    source = st.segmented_control(
        "Data source",
        ["Seasonal demo", "Public car-parts data", "Use my own file"],
        default=st.session_state.get("initial_source", "Seasonal demo"),
    )
    if source is None:
        st.info("Choose a data source to continue.")
        st.stop()
    if source == "Seasonal demo":
        st.caption("Synthetic monthly sales with repeating seasonal peaks and random variation.")
        return seasonal_history()
    if source == "Public car-parts data":
        st.info(
            "This is a five-item sample from the Monash car-parts monthly sales data on Hugging Face. "
            "The source dataset replaced missing observations with zeros, so treat the scores as a learning example."
        )
        st.markdown(
            "[Hugging Face source](https://huggingface.co/datasets/AutonLab/Timeseries-PILE/blob/main/forecasting/monash/car_parts_dataset_without_missing_values.tsf)"
            " · [Original Monash dataset](https://huggingface.co/datasets/Monash-University/monash_tsf)"
        )
        return load_history(PUBLIC_SAMPLE), "Monash car-parts teaching sample", "Original missing observations were replaced with zero by the source dataset."

    st.caption("Run this app on your own computer for private data. The app does not send your file to Hugging Face or another service.")
    uploaded = st.file_uploader("Choose a CSV or Excel file with dates and quantities", type=["csv", "xlsx"])
    if uploaded is None:
        st.info("Start with a file containing a date (or year and month), an item ID if needed, and a quantity. For Excel, the app reads the first sheet.")
        st.stop()
    if uploaded.size > 20 * 1024 * 1024:
        st.error("This beginner interface accepts files up to 20 MB. Narrow the file or use the command line for larger data.")
        st.stop()
    try:
        raw = _read_table(uploaded.getvalue(), uploaded.name)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    if raw.empty:
        st.error("This CSV has no rows.")
        st.stop()
    with st.expander("Preview source rows"):
        st.dataframe(raw.head(8), hide_index=True)
    columns = list(raw.columns)
    date_layout = st.radio("Where is the date?", ["One date column", "Separate year and month columns"], horizontal=True)
    if date_layout == "One date column":
        date_col = st.selectbox("Date column", columns, index=_guess(columns, ("date", "month", "invoice_date", "invoicedate")))
        year_col = month_col = None
    else:
        date_col = None
        year_col = st.selectbox("Year column", columns, index=_guess(columns, ("year",)))
        month_col = st.selectbox("Month number column", columns, index=_guess(columns, ("month", "month_num")))
    item_choice = st.selectbox("What identifies each item?", ["All rows are one total"] + columns,
                               index=columns.index("item_id") + 1 if "item_id" in columns else 0)
    item_col = None if item_choice == "All rows are one total" else item_choice
    quantity_col = st.selectbox("Which column is the quantity sold or demanded?", columns,
                                index=_guess(columns, ("quantity", "qty", "sales", "units")))
    source_shape_label = st.radio(
        "What does each row represent?",
        ["One item in one month", "A transaction or daily record (sum rows within each month)"],
    )
    fill_missing = st.checkbox(
        "I confirm missing months mean zero demand; fill them with 0",
        value=False,
        help="Leave this unchecked if a missing month may mean missing records, a stockout, or an item that was not yet offered.",
    )
    try:
        prepared, summary = prepare_monthly_data(
            raw,
            quantity_col=quantity_col,
            date_col=date_col,
            year_col=year_col,
            month_col=month_col,
            item_col=item_col,
            source_shape="monthly" if source_shape_label.startswith("One") else "transactions",
            fill_missing_with_zero=fill_missing,
        )
    except (ValueError, TypeError) as exc:
        st.error(str(exc))
        st.stop()
    st.success(
        f"Prepared {summary['monthly_rows']:,} monthly rows from {summary['source_rows']:,} source rows. "
        f"Added {summary['zero_filled_months']:,} explicitly approved zero months."
    )
    with st.expander("Inspect or download the prepared history"):
        st.dataframe(prepared.head(8), hide_index=True)
        st.download_button("Download prepared monthly CSV", prepared.to_csv(index=False),
                           file_name="prepared_monthly_history.csv", mime="text/csv")
    note = f"User CSV: {summary['source_rows']} rows; {summary['zero_filled_months']} missing months filled with zero."
    return prepared, uploaded.name, note


@st.fragment
def _chart(predictions: pd.DataFrame, item: str) -> None:
    subset = predictions[predictions["item_id"].astype(str) == item]
    actual = subset.drop_duplicates("target_month").set_index("target_month")["actual_qty"].rename("Actual")
    model_lines = subset.assign(model=subset["model"].map(MODEL_NAMES)).pivot(
        index="target_month", columns="model", values="forecast_qty"
    )
    chart = actual.to_frame().join(model_lines).sort_index()
    if st.toggle("Replay one month at a time"):
        months = chart.index.tolist()
        if len(months) > 1:
            month = st.select_slider("Month to replay", options=months,
                                     format_func=lambda date: date.strftime("%b %Y"))
        else:
            month = months[0]
            st.caption(f"Month to replay · {month:%B %Y}")
        estimates = chart.loc[month].drop("Actual").dropna()
        actual_qty = chart.at[month, "Actual"]
        origin = subset.loc[subset.target_month.eq(month), "origin_month"].iloc[0]
        st.caption(f"Forecasts for {month:%B %Y} use history through {origin:%B %Y}.")
        show = st.toggle("Reveal actual demand", key=f"reveal_{item}_{origin:%Y%m}_{month:%Y%m}")
        chart = replay_window(chart, origin, month, reveal_actual=show)
        if show:
            misses = (estimates - actual_qty).abs()
            closest = ", ".join(misses.index[misses.eq(misses.min())])
            st.write(f"Actual demand was **{actual_qty:,.1f} units**. "
                     f"**{closest}** came closest, with an absolute error of {misses.min():,.1f} units.")
        elif len(estimates) > 1:
            st.write(f"The estimates range from **{estimates.min():,.1f}** to **{estimates.max():,.1f} units**. "
                     "Which would you take to the buyer?")
        else:
            st.write(f"The forecast is **{estimates.iloc[0]:,.1f} units**. Would you plan around that quantity?")
        st.dataframe(estimates.rename("Forecast units").rename_axis("Method").reset_index(),
                     hide_index=True)
    plot = st.scatter_chart if len(chart) == 1 else st.line_chart
    plot(chart, x_label="Month forecasted", y_label="Quantity")


def _show_scores(metrics: pd.DataFrame, predictions: pd.DataFrame) -> None:
    ranked = metrics.sort_values("wape", na_position="last")
    table = ranked.assign(
        Method=ranked["model"].map(MODEL_NAMES),
        **{"Error (%)": ranked["wape"] * 100, "Hit rate (%)": ranked["hit_rate_25"] * 100,
           "Bias (%)": ranked["bias_ratio"] * 100, "Pooled R²": ranked["r2"], "Forecasts": ranked["n"]},
    )
    st.dataframe(table[["Method", "Error (%)", "Hit rate (%)", "Bias (%)", "Pooled R²", "Forecasts"]],
                 hide_index=True, use_container_width=True, column_config={
                     **{col: st.column_config.NumberColumn(format="%.1f") for col in
                        ["Error (%)", "Hit rate (%)", "Bias (%)"]},
                     "Pooled R²": st.column_config.NumberColumn(format="%.3f"),
                 })
    st.caption("Lower error is better. Error (WAPE) divides total absolute error by total actual demand. "
               "A hit falls within 25% of actual demand. Positive bias means overforecasting.")
    st.caption("R² compares squared misses with variation around the mean of all scored actuals. "
               "Different product sizes can lift this score. Open Past forecasts to check one item.")
    st.markdown("[Forecast troubleshooting Q&A](https://github.com/Yu-ChangCheng/manufacturing-forecasting-framework#forecast-troubleshooting)")
    monthly = predictions.assign(error=(predictions["actual_qty"] - predictions["forecast_qty"]).abs())
    totals = monthly.groupby(["target_month", "model"])[["error", "actual_qty"]].sum()
    trend = (100 * totals["error"] / totals["actual_qty"].where(totals["actual_qty"] > 0)).unstack()
    trend = trend.rename(columns=MODEL_NAMES)
    st.subheader("Error over time")
    if trend.notna().any().any():
        plot = st.scatter_chart if len(trend) == 1 else st.line_chart
        plot(trend, x_label="Target month", y_label="Weighted error (%)", height=225)
        with st.expander("Monthly error table"):
            st.dataframe(trend.round(1), use_container_width=True)
    else:
        st.caption("Weighted error is undefined for these months because actual demand totals zero.")


def _item_diagnostics(predictions: pd.DataFrame, item: str) -> None:
    rows = predictions[predictions["item_id"].astype(str) == item]
    options = list(rows.model.unique())
    model = st.selectbox("Method to inspect", options, format_func=MODEL_NAMES.get,
                         index=options.index("random_forest") if "random_forest" in options else 0)
    detail = rows[rows.model == model].sort_values("target_month", ascending=False)
    score = evaluate(detail).iloc[0].r2
    st.metric("R² for this item", f"{score:.3f}" if pd.notna(score) else "Undefined")
    st.caption("1 is a perfect forecast. At 0 the squared miss equals that of the item's test-period mean. "
               "A negative value means a larger squared miss. R² needs at least two distinct actual quantities.")
    st.write("Did a month close far above or below the forecast? Compare its miss with the earlier misses "
             "for this item, method and lead time. A positive z-score means actual minus forecast "
             "was above its own historical average.")
    view = detail[["target_month", "actual_qty", "forecast_qty", "error_units", "error_history_n", "error_z"]].copy()
    view["target_month"] = view["target_month"].dt.strftime("%b %Y")
    view.columns = ["Month", "Actual", "Forecast", "Actual − forecast", "Earlier misses", "Error z-score"]
    st.dataframe(view.round(2), hide_index=True)
    st.caption("A blank z-score means fewer than five earlier misses had closed by the forecast date, "
               "or their spread was zero. Inspect unusual orders and data quality before changing the model.")


def _model_guide(check: ModelCheck | None) -> str:
    st.subheader("Which forecast should I try?")
    if check is None:
        message = ("Too few scored months for a recommendation. Increase Past forecast dates or add history. "
                   "We need three earlier results known by the first check date and three later results.")
        st.info(message)
        return message
    candidate, reference = MODEL_NAMES[check.candidate], MODEL_NAMES[check.reference]
    decision = f"Pilot {candidate}" if check.pilot else f"Keep {reference}"
    early, later = check.selection_months, check.errors.index
    wins = int(check.gain.gt(0).sum())
    advantage = "beat" if check.led_earlier else "tied or trailed"
    summary = (
        f"{candidate} {advantage} {reference} across the selection months "
        f"({early.min():%b %Y} to {early.max():%b %Y}). With that pairing fixed, "
        f"{candidate} made the smaller total miss in {wins} of {len(later)} later months "
        f"({later.min():%b %Y} to {later.max():%b %Y})."
    )
    with st.container(key="verdict"):
        st.html(f'<h3 class="verdict-title">{decision}</h3>')
        st.write(f"Across the selected products, {candidate} won {wins} of {len(later)} later months "
                 f"against {reference}.")
    left, middle, right = st.columns(3)
    for column, method in [(left, check.reference), (middle, check.candidate)]:
        column.metric(f"{MODEL_NAMES[method]} · units missed", f"{check.errors[method].sum():,.1f}")
    change = check.gain.sum()
    right.metric("Challenger error reduction", f"{change:+,.1f} units",
                 help=f"Positive means {candidate} had less total error than {reference} during the later months.")
    stress_check = ""
    if check.gain.sum() > 0:
        best = check.gain.idxmax()
        balance = check.gain_without_best_month
        if balance > 0:
            sensitivity = f"the challenger still misses by {balance:,.1f} fewer units in total"
        elif balance < 0:
            sensitivity = f"the reference leads by {abs(balance):,.1f} units of total error"
        else:
            sensitivity = "the two methods tie on total error"
        stress_check = (f"Leave out {best:%B %Y}, the challenger's strongest month, and {sensitivity} "
                        f"across the remaining {len(later) - 1} months.")
    with st.expander("See the later months and the decision rule"):
        st.write(summary)
        st.write(METHOD_EXPLANATIONS[check.choice])
        if stress_check:
            st.write(stress_check)
            summary += " " + stress_check
        st.caption("Positive bars mean fewer units missed by the challenger. A zero is a tie.")
        st.bar_chart(check.gain.rename("Units of error avoided").rename_axis("Target month"),
                     y_label="Units of error avoided")
        st.write("Your saved forecast is the reference when supplied. Otherwise we use the better "
                 "of last month and last year on the earlier dates. We lock in the strongest alternative "
                 "from those dates. To suggest a pilot, it must beat the reference there, reduce total "
                 "error on the later dates, and win more than half of those later months.")
    return (f"{decision}. {summary} Later total absolute error in units: "
            f"{reference} {check.errors[check.reference].sum():.1f}, "
            f"{candidate} {check.errors[check.candidate].sum():.1f}.")


def _error_analysis(predictions: pd.DataFrame) -> None:
    options = [model for model in predictions["model"].unique() if model != "seasonal_naive"]
    default = options.index("seasonal_ridge") if "seasonal_ridge" in options else 0
    model = st.selectbox("Compare with the same month last year", options, index=default,
                         format_func=MODEL_NAMES.get)
    items = compare_item_errors(predictions, model)
    error = items["absolute_error"].sum()
    gain = items["improvement"].sum()
    total = items["actual_units"].sum()
    absolute, difference, rate = st.columns(3)
    absolute.metric("Absolute error · units", f"{error:,.1f}")
    difference.metric("Error reduction · units", f"{gain:+,.1f}",
                      help="Baseline absolute error minus model absolute error. Positive means the model improved.")
    rate.metric("Weighted error", f"{error / total:.1%}" if total else "Undefined",
                help="WAPE is undefined when all actual quantities are zero.")
    st.subheader("Where did the model help?")
    st.caption("Positive values mean fewer units of error than the seasonal baseline. "
               "The chart shows up to ten items with the largest absolute change.")
    largest = items.loc[items["improvement"].abs().nlargest(10).index]
    st.bar_chart(largest.set_index("item_id")["improvement"], horizontal=True,
                 color="#197366", x_label="Error reduction (units)", y_label="Item")
    detail = items.rename(columns={"item_id": "Item", "forecasts": "Forecasts", "actual_units": "Actual units",
                                  "absolute_error": "Model error", "reference_error": "Baseline error",
                                  "improvement": "Error reduction", "signed_error": "Net overforecast"})
    st.dataframe(detail.round(1), hide_index=True, use_container_width=True)
    st.download_button("Download item comparison", detail.to_csv(index=False), file_name="item_error_comparison.csv",
                       mime="text/csv", icon=":material/download:")


def _report(source: str, note: str, history: pd.DataFrame, items: list[str], horizon: int,
            origins: int, metrics: pd.DataFrame, coverage_summary: str | None,
            transformer_config: TransformerConfig | None) -> str:
    lines = [
        "Monthly demand forecasting: retrospective teaching report",
        f"Data source: {source}",
        f"Data note: {note}",
        f"Selected items ({len(items)}): {', '.join(items)}",
        f"Observed months: {history['month'].min():%Y-%m} through {history['month'].max():%Y-%m}",
        f"Forecast horizon: {horizon} month(s); backtest origins: {origins}",
    ]
    if coverage_summary is not None:
        lines.append(coverage_summary)
    if transformer_config is not None:
        lines.append(f"Transformer: {LOOKBACK} months of input, {transformer_config.epochs} epochs per fit.")
    lines.extend([
        "Hit: absolute error is at most 25% of actual quantity; when actual is zero, only a zero forecast hits.",
        "WAPE: total absolute error divided by total actual quantity; lower is better.",
        "These are retrospective scores and do not establish future performance.",
        "",
        "Method | item-month forecasts | hits within 25% | WAPE | signed bias | pooled R²",
    ])
    for row in metrics.itertuples(index=False):
        wape = f"{row.wape:.1%}" if pd.notna(row.wape) else "n/a"
        bias = f"{row.bias_ratio:+.1%}" if pd.notna(row.bias_ratio) else "n/a"
        r2 = f"{row.r2:.3f}" if pd.notna(row.r2) else "n/a"
        lines.append(
            f"{MODEL_NAMES.get(row.model, row.model)} | {row.n} | {row.hit_rate_25:.1%} | {wape} | {bias} | {r2}"
        )
    return "\n".join(lines) + "\n"


def forecast_setup() -> None:
    st.html('<h1 class="route-title">Prepare a forecast</h1>'
            '<p class="route-intro">Choose the items you order and how far ahead you need an estimate.</p>')
    if "latest_run" in st.session_state and st.button("Back to latest result"):
        st.session_state.forecast_view = "results"
        st.rerun()
    st.subheader("Demand history", anchor="demand-history")
    history, source, note = _history()
    summary, overview = st.columns([1, 2.5])
    summary.metric("Items in history", f"{history['item_id'].nunique():,}")
    summary.metric("Monthly observations", f"{len(history):,}")
    with overview:
        monthly = history.groupby("month")["quantity"].sum().rename("Quantity")
        st.caption(f"Total demand across loaded items · {monthly.index.min():%b %Y} – {monthly.index.max():%b %Y}")
        st.area_chart(monthly, color="#197366", height=155, x_label="Month", y_label="Units")
    totals = history.groupby("item_id")["quantity"].sum().sort_values(ascending=False)
    all_items = list(totals.index.astype(str))
    default_items = all_items if len(all_items) <= 10 else all_items[:10]
    chosen = st.multiselect("Items to analyze", options=all_items, default=default_items,
                            help="For a large file, begin with the ten highest-volume items. Results describe selected items only.")
    if not chosen:
        st.info("Select at least one item to continue.")
        st.stop()
    if len(chosen) < len(all_items):
        st.warning(f"This run covers {len(chosen)} of {len(all_items)} items. The reported scores are for this selection only.")
    chosen_history = history[history["item_id"].astype(str).isin(chosen)].copy()
    spans = chosen_history.groupby("item_id")["month"].agg(["min", "max", "count"])
    if spans["max"].nunique() != 1:
        st.error("Selected items end in different months. Choose items with the same last observed month for this simple comparison.")
        st.stop()
    with st.expander("Understand these items' demand patterns"):
        profiles = demand_profiles(chosen_history)
        counts = profiles["demand_pattern"].value_counts()
        st.write(
            "ADI measures how far apart positive-demand months are; CV² measures how much positive order "
            "sizes vary. These descriptive labels help identify intermittent items, but they do not choose "
            "the best forecast automatically."
        )
        st.write(" · ".join(f"{name.title()}: {count}" for name, count in counts.items()))
        profile_view = profiles.rename(columns={
            "item_id": "Item", "months": "Months", "nonzero_months": "Positive months",
            "zero_share": "Zero share", "adi": "ADI", "cv2_nonzero": "CV²",
            "demand_pattern": "Pattern",
        })
        st.dataframe(
            profile_view.style.format({"Zero share": "{:.1%}", "ADI": "{:.2f}", "CV²": "{:.2f}"}, na_rep="n/a"),
            hide_index=True,
        )

    st.subheader("Backtest settings", anchor="backtest-settings")
    timing, window = st.columns(2)
    horizon = int(timing.selectbox("Forecast horizon", [1, 2, 3, 6, 12], index=0,
                               format_func=lambda value: f"{value} month{'s' if value != 1 else ''}"))
    min_months = int(spans["count"].min())
    max_origins = min(36, min_months - LOOKBACK - horizon)
    if max_origins < 1:
        st.error(f"These items need at least {LOOKBACK + horizon + 1} consecutive months for a backtest at this horizon. Choose more history or a shorter horizon.")
        st.stop()
    if max_origins == 1:
        st.caption("This history allows one past forecast date at the selected horizon.")
        origins = 1
    else:
        origins = window.slider("Past forecast dates", 1, max_origins, min(horizon + 5, max_origins))
    st.caption("Choose how many months before delivery you must commit to materials or production. "
               "Keep the suggested settings for a first run.")
    selected = guided_models(spans["count"], origins, horizon)
    mode = st.radio("How would you like to choose a model?", ["Guide me", "Choose methods myself"], horizontal=True)
    if mode == "Choose methods myself":
        selected = st.multiselect("Models to test", ["random_forest", "seasonal_ridge", "ridge", "croston_sba", "transformer"],
                                  default=selected, format_func=MODEL_NAMES.get)
    else:
        st.write("Click **Run backtest** to compare simple rules with methods that can train on your history. "
                 "The app will tell you which forecast to try and show the months behind its choice.")
        st.caption("Methods in this run · " + " · ".join(MODEL_NAMES[m] for m in ["naive", "seasonal_naive", *selected]))
    with st.expander("How the models learn"):
        st.markdown(
            "**Direct ridge** weights the last 24 monthly quantities. **Seasonal residual ridge** "
            "uses those same inputs to estimate a correction Δ to last year's quantity b, both in units."
        )
        st.latex(r"\hat y=\max(0,\,b+\Delta)")
        st.markdown(
            "**Random Forest** averages decision trees. **SBA** estimates units per month from "
            "order sizes and gaps. The **Transformer** learns which observed months to weight together. "
            "[Read the model explanations and equations](https://github.com/Yu-ChangCheng/manufacturing-forecasting-framework/blob/main/docs/methodology.md)"
        )
        st.markdown("[Explore three research experiments](https://github.com/Yu-ChangCheng/manufacturing-forecasting-framework/blob/main/docs/research-experiments.md)")
    models = ["naive", "seasonal_naive", *selected]
    transformer_config = None
    if "transformer" in selected:
        with st.expander("Transformer training settings"):
            epochs = st.number_input("Epochs per fit", min_value=1, max_value=100, value=TransformerConfig.epochs)
            st.caption(
                "The app trains the Transformer at each forecast date and again for the future forecast. "
                "Try fewer dates or epochs for a quicker first run."
            )
        transformer_config = TransformerConfig(epochs=epochs)
    model_ids = tuple(models)
    with st.expander("Optional: compare a forecast saved by your team"):
        st.write("Only upload forecasts recorded before their actual quantities were known. Dates must be the first of the month.")
        st.download_button(
            "Download comparison template",
            "origin_month,target_month,item_id,forecast_qty\n2025-01-01,2025-02-01,ITEM-A,112\n",
            file_name="saved_forecast_template.csv", mime="text/csv",
        )
        benchmark_upload = st.file_uploader("Saved forecast CSV", type="csv", key="benchmark")
    if st.button("Run backtest", type="primary", icon=":material/play_arrow:"):
        try:
            with st.spinner("Testing earlier months and preparing the next forecast..."):
                st.session_state.latest_run = run_forecast(
                    chosen_history, source, note, chosen, horizon, origins, model_ids,
                    transformer_config, benchmark_upload,
                )
        except (ValueError, TypeError, RuntimeError) as exc:
            st.error(str(exc))
            return
        st.session_state.forecast_view = "results"
        st.rerun()


def run_forecast(chosen_history, source, note, chosen, horizon, origins, model_ids,
                 transformer_config=None, benchmark_upload=None) -> ForecastRun:
    predictions = backtest(
        chosen_history, horizon=horizon, origins=origins, models=model_ids,
        transformer_config=transformer_config,
    )
    coverage = None
    if benchmark_upload is not None:
        compared = add_benchmark_frame(predictions, _read_table(benchmark_upload.getvalue(), benchmark_upload.name))
        coverage = benchmark_coverage(predictions, compared)
        predictions = compared
    metrics = evaluate(predictions)
    predictions = add_error_z_scores(predictions)
    future = forecast_at_origin(
        chosen_history, chosen_history["month"].max(), horizon, model_ids,
        transformer_config=transformer_config,
    )
    predictions = add_prequential_intervals(
        predictions, coverage=0.9, min_calibration=5,
    )
    future = add_future_intervals(
        predictions, future, coverage=0.9, min_calibration=5,
    )
    return ForecastRun(
        source, note, chosen_history, chosen, horizon, origins, model_ids, transformer_config,
        predictions, metrics, future, coverage,
    )


def forecast_results(run: ForecastRun) -> None:
    predictions, metrics, future, coverage = run.predictions, run.metrics, run.future, run.coverage
    chosen, source = run.items, run.source
    intro, actions = st.columns([4, 1], vertical_alignment="center")
    intro.html('<h1 class="route-title">Forecast results</h1>')
    if actions.button("New forecast", icon=":material/add:"):
        st.session_state.forecast_view = "setup"
        st.rerun()
    st.caption(f"{source} · {len(chosen)} items · {run.horizon}-month lead · {run.origins} test dates")
    coverage_summary = None
    if coverage is not None:
        matched = coverage["matched_items"].sum()
        available = coverage["available_items"].sum()
        covered_dates = coverage["matched_items"].gt(0).sum()
        coverage_summary = (
            f"Saved forecast matched {matched:,} of {available:,} available item-months "
            f"({matched / available:.1%}) across {covered_dates} of {len(coverage)} forecast dates. "
            "All reported scores use those same matched rows."
        )
        st.info(coverage_summary)
        with st.expander("See which months your saved forecast covered"):
            coverage_view = coverage.assign(
                origin_month=coverage["origin_month"].dt.strftime("%Y-%m"),
                target_month=coverage["target_month"].dt.strftime("%Y-%m"),
            ).rename(columns={
                "origin_month": "Last known month",
                "target_month": "Month forecasted",
                "available_items": "Available items",
                "matched_items": "Items scored",
            })
            st.dataframe(coverage_view, hide_index=True)
    scored_items = set(predictions["item_id"].astype(str))
    start_index = next((i for i, item in enumerate(chosen) if item in scored_items), 0)
    item = st.selectbox("Planning item", chosen, index=start_index,
                        help="Carry this product from its forecast history to the order check.")
    scores_tab, past_tab, order_tab, future_tab, errors_tab = st.tabs(
        ["Model comparison", "Past forecasts", "Order check", "Future forecast", "Error analysis"])
    with errors_tab:
        _error_analysis(predictions)
    with scores_tab:
        check = check_models(predictions)
        guide_summary = _model_guide(check)
        if check is not None:
            item_tradeoff(predictions, item, check, MODEL_NAMES)
        with st.expander("All model scores and monthly errors", expanded=check is None):
            _show_scores(metrics, predictions)
        st.download_button("Download report", _report(
            source, run.note, run.history, chosen, run.horizon, run.origins, metrics, coverage_summary, run.config,
        ) + "\n" + guide_summary + "\n", file_name="forecast_report.txt", mime="text/plain", icon=":material/download:")
    with past_tab:
        if item in scored_items:
            st.subheader(f"Past forecasts for {item}")
            _chart(predictions, item)
            with st.expander("Inspect this item's R² and unusual misses"):
                _item_diagnostics(predictions, item)
        else:
            st.info("No matched forecast for this item in the test period. Choose another planning item to replay its history.")
        st.download_button("Download past predictions", predictions.to_csv(index=False),
                           file_name="backtest_predictions.csv", mime="text/csv", icon=":material/download:")
    with order_tab:
        st.subheader(f"{item} · {future.target_month.iloc[0]:%B %Y} order")
        methods = list(run.models)
        if run.coverage is not None:
            methods.append("external_benchmark")
        preferred = check.choice if check and check.choice in methods else methods[0]
        method = st.selectbox("Forecast to order against", methods, index=methods.index(preferred),
                              format_func=MODEL_NAMES.get)
        if method == "external_benchmark":
            estimate = st.number_input("Team forecast for the target month", min_value=0., value=None,
                                       key=f"order_team_{source}_{item}_{future.target_month.iloc[0]}")
        else:
            estimate = future.loc[(future.item_id == item) & (future.model == method), "forecast_qty"].iloc[0]
        if estimate is not None:
            target = future.target_month.iloc[0]
            order_check(estimate, None, key=f"forecast_cost_{source}_{item}_{run.horizon}_{target:%Y%m}",
                        demo=source == "Fictional packaging demo")
    with future_tab:
        st.subheader(f"Estimated demand · {future['target_month'].iloc[0]:%B %Y}")
        if check is not None:
            if check.choice == "external_benchmark":
                st.info("Keep using your team's dated forecast. Enter the next estimate in your planning records.")
            else:
                forecast_row = future.loc[(future.item_id == item) & (future.model == check.choice)].iloc[0]
                st.metric(f"{item} · {MODEL_NAMES[check.choice]}", f"{forecast_row.forecast_qty:,.1f} units")
            with st.expander("Save a pilot"):
                earlier = predictions.loc[predictions.target_month.isin(check.selection_months), "item_id"]
                later = predictions.loc[predictions.target_month.isin(check.errors.index), "item_id"]
                eligible = set(earlier) & set(later)
                if eligible:
                    st.caption(f"Includes {len(eligible)} of {len(chosen)} selected items observed in both comparison periods.")
                    save_pilot(future[future.item_id.isin(eligible)], check, MODEL_NAMES, source)
                else:
                    st.info("No item was scored in both periods. Try a comparison with more overlapping items.")
        future_view = future.pivot(index="item_id", columns="model", values="forecast_qty")
        future_view = future_view.reindex(index=chosen, columns=run.models)
        future_view = future_view.rename(columns=MODEL_NAMES).rename_axis(index="Item", columns=None)
        st.dataframe(future_view.round(1).reset_index(), hide_index=True)
        st.download_button("Download forecast CSV", future.to_csv(index=False),
                           file_name="future_forecast.csv", mime="text/csv", icon=":material/download:")
        available_ranges = future.dropna(subset=["interval_lower", "interval_upper"])
        if not available_ranges.empty:
            range_view = available_ranges.assign(
                Method=available_ranges["model"].map(MODEL_NAMES),
                Estimate=available_ranges["forecast_qty"].round(1),
                **{
                    "90% residual range": available_ranges.apply(
                        lambda row: f"{row.interval_lower:.1f} – {row.interval_upper:.1f}", axis=1
                    ),
                    "Backtest errors used": available_ranges["interval_calibration_n"].astype(int),
                },
            ).rename(columns={"item_id": "Item"})
            with st.expander("Planning ranges from earlier backtest errors"):
                st.dataframe(
                    range_view[["Item", "Method", "Estimate", "90% residual range", "Backtest errors used"]],
                    hide_index=True,
                )
                st.caption(
                    "These pooled residual ranges show historical error, not a guaranteed confidence interval. "
                    "Demand drift, short histories, stockouts, and item differences can change future coverage."
                )
        else:
            st.info("At least five archived errors per model are needed before the app shows a planning range.")
        st.caption(
            f"Based on history through {future['origin_month'].iloc[0]:%B %Y}. "
            "Review known promotions, stockouts, and unusual orders before using the estimates."
        )


def forecast_page() -> None:
    intent = st.session_state.pop("forecast_intent", None)
    if intent == "demo":
        history, source, note = seasonal_history()
        items = history.groupby("item_id")["quantity"].sum().sort_values(ascending=False).index.tolist()
        models = guided_models(history.groupby("item_id").size(), origins=6, horizon=1)
        st.html('<h1 class="route-title">Seasonal packaging demo</h1>')
        with st.spinner("Comparing six past order cycles..."):
            st.session_state.latest_run = run_forecast(
                history, source, note, items, 1, 6, ("naive", "seasonal_naive", *models),
            )
        st.session_state.initial_source = "Seasonal demo"
        st.session_state.forecast_view = "results"
        st.rerun()
    elif intent == "upload":
        st.session_state.initial_source = "Use my own file"
        st.session_state.forecast_view = "setup"
    elif intent == "results":
        st.session_state.forecast_view = "results"
    if st.session_state.get("forecast_view") == "results" and "latest_run" in st.session_state:
        forecast_results(st.session_state.latest_run)
    else:
        forecast_setup()


def main() -> None:
    st.set_page_config(page_title="Demand Forecast Lab", page_icon="📦", layout="wide")
    forecast = st.Page(forecast_page, title="Forecast", url_path="forecast")
    pilot = st.Page(lambda: review_pilot(ROOT / "examples" / "packaging_pilot.csv", MODEL_NAMES),
                    title="Pilot review", url_path="pilot")
    home = st.Page(lambda: workspace(forecast, pilot, ROOT / "docs"), title="Workspace", default=True)
    selected = st.navigation([home, forecast, pilot], position="hidden")
    st.html("<style>" + (ROOT / "docs/workspace.css").read_text(encoding="utf-8") + "</style>")
    masthead(home, forecast, pilot)
    selected.run()


if __name__ == "__main__":
    main()
