"""Review repeated purchasing cycles and the paired public car-parts replay."""

import altair as alt
import pandas as pd
import streamlit as st

from .pilot import summarize_cycles


@st.cache_data(max_entries=12, show_spinner=False)
def _public_months(path, reference, challenger):
    panel = pd.read_csv(path, dtype={"item_id": "string"}).assign(
        data_source="Monash car-parts retrospective replay", reference_method=reference,
        challenger_method=challenger, order_qty=float("nan"))
    panel["reference_qty"] = panel[reference]
    panel["challenger_qty"] = panel[challenger]
    return summarize_cycles(rows for _, rows in panel.groupby("target_month"))


def _show_months(months, names):
    first = months.iloc[0]
    ref = names.get(first.reference, first.reference)
    candidate = names.get(first.challenger, first.challenger)
    closed = months.loc[months.complete].copy()
    st.write(f"**{candidate}** compared with **{ref}** · {first.lead_months}-month lead")
    a, b, c = st.columns(3)
    a.metric("Complete months", f"{len(closed)} / {len(months)}")
    if closed.empty:
        st.info("Complete the actual demand column for one month to see a paired result.")
    else:
        gain = closed.units_avoided.sum()
        wins = closed.units_avoided.gt(1e-9).sum()
        b.metric("Months challenger was closer", f"{wins} / {len(closed)}")
        c.metric("Units of error avoided", f"{gain:+,.1f}")
        chart = alt.Chart(closed).mark_bar().encode(
            x=alt.X("target_month:O", title=None, sort="ascending", axis=alt.Axis(labelExpr="slice(datum.label, 0, 7)")),
            y=alt.Y("units_avoided:Q", title="Units of error avoided"),
            color=alt.condition(alt.datum.units_avoided >= 0, alt.value("#197366"), alt.value("#A3532F")),
            tooltip=["target_month", "scored", alt.Tooltip("units_avoided:Q", format="+,.2f")])
        st.altair_chart(chart.properties(height=205), use_container_width=True)
        st.caption("Above zero favors the challenger. Each bar compares both forecasts against the same reported quantities.")
        with st.expander("What if forecasting too low matters more?"):
            weight = st.number_input("Weight for one unit forecast too low", min_value=0., value=1., step=0.5,
                                     help="One unit forecast too high always counts as 1 point.")
            scores = {label: closed[f"{role}_over"].sum() + weight * closed[f"{role}_under"].sum()
                      for role, label in (("reference", ref), ("challenger", candidate))}
            for label, score in scores.items():
                st.write(f"**{label}** · {score:,.1f} penalty points")
            st.caption("Lower is better. Weights express a planning preference. Measuring dollars requires actual order costs.")
    if len(closed) < len(months):
        st.caption("The headline and chart use complete months. The table includes partial months and their scored counts.")
    st.dataframe(months[["target_month", "items", "scored", "reference_error", "challenger_error", "units_avoided"]]
                 .rename(columns={"target_month": "Month", "items": "Items", "scored": "Scored",
                                  "reference_error": "Reference miss", "challenger_error": "Challenger miss",
                                  "units_avoided": "Units avoided"}).round(2), hide_index=True)
    if months[["rush_orders_reported", "closing_stock_reported"]].to_numpy().any():
        with st.expander("Recorded rush orders and closing stock"):
            st.dataframe(months[["target_month", "rush_orders", "closing_stock", "rush_orders_reported",
                                 "closing_stock_reported", "items"]].rename(columns={
                "target_month": "Month", "rush_orders": "Rush orders", "closing_stock": "Closing stock (units)",
                "rush_orders_reported": "Items reporting rush orders", "closing_stock_reported": "Items reporting stock",
                "items": "Items"}), hide_index=True)
            st.caption("A monthly total appears when every item reports that outcome. These are observations for the "
                       "orders actually placed. A change in stock or rush orders can have several causes.")
    st.download_button("Download monthly results", months.to_csv(index=False), file_name="pilot_monthly_results.csv",
                       mime="text/csv")


def review_history(example, public, names):
    names = {**names, "zero": "Always zero"}
    if public:
        st.subheader("A year of car-parts forecasts")
        st.caption("All 2,674 series · April 2001 to March 2002 · Retrospective replay. "
                   "The source replaced missing observations with zeros.")
        st.write("Reported sales were zero in 79.2% of item-months. Try **Always zero** as the reference, then "
                 "change the penalty for forecasting too low below the chart.")
        keys = ["naive", "ridge", "croston_sba", "zero"]
        left, right = st.columns(2)
        reference = left.selectbox("Reference method", keys, format_func=names.get)
        challenger = right.selectbox("Challenger method", [key for key in keys if key != reference], format_func=names.get)
        months = _public_months(example.parents[1] / "docs/car-parts-replay/forecasts.csv.gz", reference, challenger)
    else:
        st.subheader("Did the improvement last?")
        st.write("Open one saved pilot review per target month. Use the same operation, unit of measure, "
                 "method pair and lead time throughout. Item coverage can change from month to month.")
        files = st.file_uploader("Monthly pilot review CSVs", type=["csv"], accept_multiple_files=True)
        if not files:
            return
        try:
            months = summarize_cycles(pd.read_csv(file, dtype="string", keep_default_na=False) for file in files)
        except (ValueError, UnicodeDecodeError) as exc:
            st.error(str(exc))
            return
    _show_months(months, names)
