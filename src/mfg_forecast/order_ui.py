"""Interactive one-cycle order check for the forecast and pilot pages."""

from base64 import b64encode
from functools import lru_cache
from importlib.resources import files

import altair as alt
import streamlit as st

from .order_check import COST_COLORS, COST_LABELS, DEMO_ASSUMPTIONS, STEPS, order_scenarios


@lru_cache(maxsize=1)
def _parcel_src():
    image = files("mfg_forecast").joinpath("assets", "parcel.png").read_bytes()
    return "data:image/png;base64," + b64encode(image).decode("ascii")


@st.fragment
def order_check(forecast: float, demand: float | None, *, key: str, demo: bool):
    st.caption("Count stock and receipts available for the target month. The new order arrives on time.")
    stock, receipt, due = st.columns(3)
    on_hand = stock.number_input("Opening stock", min_value=0, value=DEMO_ASSUMPTIONS["on_hand"] if demo else 0, key=f"{key}_stock")
    inbound = receipt.number_input("Scheduled receipt", min_value=0, value=DEMO_ASSUMPTIONS["inbound"] if demo else 0, key=f"{key}_receipt")
    # Compare methods against one demand scenario. A newly entered pilot actual starts a fresh test.
    demand_key = f"{key}_demand" if demand is None else f"{key}_demand_{demand}"
    if demand_key not in st.session_state:
        st.session_state[demand_key] = float(forecast if demand is None else demand)
    demand = due.number_input("Demand to test", min_value=0., key=demand_key)
    quote = st.number_input("Supplier quote · $ per unit expedited", min_value=0.,
                            value=DEMO_ASSUMPTIONS["expedite"], key=f"{key}_expedite")
    with st.expander("Delivery and cost assumptions"):
        late_percent = st.slider("Share of receipt delayed (%)", 0, 100, 100, key=f"{key}_late")
        cols = st.columns(2)
        rates = {name: col.number_input(label, min_value=0., value=DEMO_ASSUMPTIONS[name], key=f"{key}_{name}")
                 for name, label, col in zip(["holding", "shortage"], ["$/unit left", "$/unit short"], cols)}
        st.caption("Expediting restores the delayed units this cycle. Costs cover closing stock, unmet demand "
                   "and the extra freight charge. Purchase price and ordinary freight are excluded.")
    delayed = round(inbound * late_percent / 100)
    frame = order_scenarios(forecast, demand, on_hand=on_hand, inbound=inbound, delayed=delayed, expedite=quote, **rates)
    net, late, rush = (frame.loc[step] for step in STEPS[1:])
    st.write(f"**Order {net.ordered:,.0f} units** to cover {forecast:,.1f} forecast "
             f"with {on_hand:,} on hand and {inbound:,} due. On time, this leaves "
             f"{net.left:,.1f} units in stock and {net.short:,.1f} units unfilled at the demand you entered.")
    if delayed:
        difference = rush.cost - late.cost
        threshold = (late.cost - rush.holding_cost - rush.shortage_cost) / delayed
        if abs(difference) < .005:
            choice, motion = "Both options cost the same", "parked"
            why = "Both choices have the same modeled cost to the nearest cent."
        elif difference < 0:
            choice, motion = "Expedite the receipt", "moving"
            why = f"Rushing {delayed:,} units costs ${-difference:,.2f} less this cycle."
        else:
            choice, motion = "Wait for delivery", "parked"
            why = f"Waiting for {delayed:,} units costs ${difference:,.2f} less this cycle."
        st.html(f'<section class="order-decision"><div><h3>{choice}</h3><p>{why}</p></div>'
                f'<span class="parcel-track {motion}" aria-hidden="true">'
                f'<img class="parcel-cart" alt="" src="{_parcel_src()}"></span></section>')
        options = []
        for label, row in (("Wait for delivery", late), ("Expedite", rush)):
            options.append(f'<section><h4>{label}</h4><strong>${row.cost:,.2f}</strong>'
                           f'<p>{row.short:,.1f} units short · {row.left:,.1f} left</p>'
                           f'<p>Extra freight ${row.expedite_cost:,.2f}</p></section>')
        st.html(f'<div class="freight-options">{"".join(options)}</div>')
        boundary = (f"Break-even freight is ${threshold:,.2f} per delayed unit."
                    if threshold >= 0 else "Even free rush freight adds more holding cost than it avoids in shortages.")
        st.caption(f"{boundary} Model assumes ${rates['shortage']:g} per unit short and ${rates['holding']:g} per unit left.")
    else:
        st.info("No receipt is delayed in this scenario. To compare freight options, enter an incoming receipt and a delayed share.")
    with st.expander("Check the quantities and costs"):
        _cost_chart(frame)
        st.dataframe(frame.round(2))


def _cost_chart(frame):
    costs = frame[list(COST_LABELS)].rename(columns=COST_LABELS)
    # Keep narrative order on the categorical axis, including when costs tie.
    long = costs.reset_index().melt(id_vars="step", var_name="component", value_name="USD")
    long["sequence"] = long.component.map({label: i for i, label in enumerate(COST_LABELS.values())})
    chart = alt.Chart(long).mark_bar().encode(
        x=alt.X("USD:Q", stack="zero", title="Modeled cost for this cycle ($)"),
        y=alt.Y("step:N", sort=STEPS, title=None),
        color=alt.Color("component:N", title=None, scale=alt.Scale(
            domain=list(COST_LABELS.values()), range=list(COST_COLORS.values()))),
        order=alt.Order("sequence:Q", sort="ascending"),
        tooltip=["step", "component", alt.Tooltip("USD:Q", format=",.2f")],
    ).properties(height=150)
    st.altair_chart(chart, use_container_width=True)
