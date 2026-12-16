"""Local Streamlit views for saving and checking a purchasing pilot."""

from hashlib import sha256
from html import escape
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

from .pilot_history_ui import review_history
from .pilot import OUTCOMES, pilot_sheet, read_pilot, score_pilot
from .order_ui import order_check
from .selection import ModelCheck


def _columns():
    return {
        "item_id": "Item",
        "reference_qty": st.column_config.NumberColumn("Reference forecast", min_value=0.0),
        "challenger_qty": "Challenger forecast",
        "order_qty": st.column_config.NumberColumn("Units ordered", min_value=0.0),
        "actual_qty": st.column_config.NumberColumn("Actual demand", min_value=0.0),
        "rush_orders": st.column_config.NumberColumn("Rush orders", min_value=0, step=1),
        "closing_stock": st.column_config.NumberColumn("Stock left", min_value=0.0),
    }


def save_pilot(future: pd.DataFrame, check: ModelCheck, names: dict[str, str], source: str) -> None:
    plan = pilot_sheet(future, check.reference, check.candidate, source)
    st.write(f"Compare **{names[check.candidate]}** with **{names[check.reference]}** next cycle. "
             "Enter the units your team decided to order. Save both forecasts before actual demand is known.")
    editable = ["order_qty"]
    if check.reference == "external_benchmark":
        editable.append("reference_qty")
        st.info("Enter the forecast your team has already prepared for this cycle in the reference column.")
    display_cols = ["item_id", "reference_qty", "challenger_qty", "order_qty"]
    key = sha256(plan.to_csv(index=False).encode()).hexdigest()
    edits = st.data_editor(plan[display_cols], hide_index=True, key=f"pilot_plan_{key}",
                           column_config=_columns(), disabled=[c for c in display_cols if c not in editable])
    plan[editable] = edits[editable]
    try:
        sheet = read_pilot(plan)
    except ValueError as exc:
        st.info(str(exc))
        return
    date = sheet["target_month"].iat[0][:7]
    st.download_button("Download pilot sheet", sheet.to_csv(index=False),
                       file_name=f"forecast_pilot_{date}.csv", mime="text/csv")
    st.caption("When orders close, open Pilot review and choose Open my sheet.")


def review_pilot(example: Path, names: dict[str, str]) -> None:
    st.html('<h1 class="route-title">Pilot review</h1>'
            '<p class="route-intro">Open the sheet you saved before ordering and check how each estimate held up.</p>')
    source = st.radio("Pilot sheet", ["Try the fictional example", "Open my sheet", "Compare saved months",
                                      "Explore public replay"], horizontal=True, key="pilot_source")
    if source in {"Compare saved months", "Explore public replay"}:
        review_history(example, source == "Explore public replay", names)
        return
    if source == "Open my sheet":
        upload = st.file_uploader("Open the pilot sheet or a previously saved review", type=["csv"])
        if upload is None:
            st.info("Use the CSV from Future forecast → Save a pilot. You can reopen a partial review here too.")
            return
        content = upload.getvalue()
    else:
        st.write("Imagine a customer moves a store display forward. Last year suggests 60 trays and the model "
                 "expects 48. The buyer orders 60. Check the tray and carton results below. "
                 "You can change actual demand to explore a different ending.")
        content = example.read_bytes()
    try:
        sheet = read_pilot(pd.read_csv(BytesIO(content), dtype="string", keep_default_na=False))
    except (UnicodeDecodeError, ValueError) as exc:
        st.error(str(exc))
        return
    first = sheet.iloc[0]
    reference = names.get(first.reference_method, first.reference_method)
    candidate = names.get(first.challenger_method, first.challenger_method)
    month = pd.Timestamp(first.target_month).strftime("%B %Y")
    st.html(f'<section class="receipt-summary"><p class="section-note">{escape(first.data_source)}</p>'
            f'<h2 class="receipt-title">{month} order sheet</h2><p>{escape(candidate)} compared with '
            f'{escape(reference)} · History through {first.origin_month[:7]}</p></section>')
    st.write("Enter actual demand in the same units as the forecasts. Leave pending items blank. "
             "Rush orders and closing stock are optional observations.")
    visible = ["item_id", "reference_qty", "challenger_qty", "order_qty", *OUTCOMES]
    edits = st.data_editor(sheet[visible], column_config=_columns(), hide_index=True,
                           key="pilot_review_" + sha256(content).hexdigest(),
                           disabled=[c for c in visible if c not in OUTCOMES])
    sheet[OUTCOMES] = edits[OUTCOMES]
    try:
        review = score_pilot(sheet)
    except ValueError as exc:
        st.error(str(exc))
        return
    scored = review.dropna(subset=["actual_qty"])
    st.subheader(f"Results for {len(scored)} of {len(review)} items")
    if scored.empty:
        st.info("Enter at least one actual quantity to compare the two forecasts. Zero is a valid quantity.")
    else:
        a, b, c = st.columns(3)
        a.metric("Reference error · units", f"{scored.reference_error.sum():,.1f}")
        b.metric("Challenger error · units", f"{scored.challenger_error.sum():,.1f}")
        c.metric("Reduction in error · units", f"{scored.error_reduction.sum():+,.1f}")
        changes = scored.set_index("item_id")["error_reduction"]
        st.bar_chart(changes.loc[changes.abs().nlargest(10).index], horizontal=True,
                     height=65 + 28 * min(len(changes), 10), color="#197366",
                     x_label="Units of error avoided", y_label="Item")
        st.caption("Positive bars favor the challenger. The chart shows up to ten items with the largest "
                   "differences. A rush order or leftover stock reflects the purchasing decision and supply "
                   "conditions as well as demand.")
    st.download_button("Save pilot review", review.to_csv(index=False),
                       file_name=f"pilot_review_{first.target_month[:7]}.csv", mime="text/csv")
    st.subheader("Order check")
    item = st.selectbox("Item to stress-test", review.item_id)
    row = review.set_index("item_id").loc[item]
    demand = row.actual_qty if pd.notna(row.actual_qty) else row.challenger_qty
    st.caption("Try a separate order using the stock on hand and your supplier’s freight quote. "
               "The starting demand is the actual quantity above, or the challenger forecast for a pending item.")
    order_check(row.challenger_qty, demand, key=f"pilot_cost_{sha256(content).hexdigest()}_{item}",
                demo=source == "Try the fictional example")
