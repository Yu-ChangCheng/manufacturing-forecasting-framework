"""Interactive one-cycle order check for the forecast and pilot pages."""

import altair as alt
import streamlit as st

from .order_check import COST_COLORS, COST_LABELS, DEMO_ASSUMPTIONS, STEPS, order_scenarios


def order_check(forecast: float, demand: float, *, key: str, demo: bool):
    st.caption("Count stock and receipts available for the target month. The new order arrives on time.")
    stock, receipt, due = st.columns(3)
    on_hand = stock.number_input("Opening stock", min_value=0, value=DEMO_ASSUMPTIONS["on_hand"] if demo else 0, key=f"{key}_stock")
    inbound = receipt.number_input("Scheduled receipt", min_value=0, value=DEMO_ASSUMPTIONS["inbound"] if demo else 0, key=f"{key}_receipt")
    demand = due.number_input("Demand to test", min_value=0., value=float(demand), key=f"{key}_demand_{demand}")
    with st.expander("Delivery and cost assumptions"):
        late_percent = st.slider("Share of receipt delayed (%)", 0, 100, 100, key=f"{key}_late")
        cols = st.columns(3)
        rates = {name: col.number_input(label, min_value=0., value=DEMO_ASSUMPTIONS[name], key=f"{key}_{name}")
                 for name, label, col in zip(["holding", "shortage", "expedite"],
                                            ["$/unit left", "$/unit short", "$/unit expedited"], cols)}
        st.caption("Expediting restores the delayed units this cycle. Costs cover closing stock, unmet demand "
                   "and the extra freight charge. Purchase price and ordinary freight are excluded.")
    delayed = round(inbound * late_percent / 100)
    frame = order_scenarios(forecast, demand, on_hand=on_hand, inbound=inbound, delayed=delayed, **rates)
    full, net, late, rush = (frame.loc[step] for step in STEPS)
    st.write(f"**Order {net.ordered:,.0f} units** to cover a forecast of {forecast:,.1f} "
             f"after counting {on_hand:,} on hand and {inbound:,} scheduled.")
    a, b, c = st.columns(3)
    a.metric("Units left if on time", f"{net.left:,.1f}", help=f"Ordering the full forecast leaves {full.left:,.1f}.")
    b.metric("Units short if delayed", f"{late.short:,.1f}", help=f"{delayed:,} receipt units arrive after the cycle.")
    difference = rush.cost - late.cost
    outcome = "Same cost" if abs(difference) < 0.005 else f"${abs(difference):,.2f} {'less' if difference < 0 else 'more'}"
    c.metric("Expediting vs waiting", outcome, help="Difference in modeled cost for the target month.")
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
    if delayed:
        threshold = (late.cost - rush.holding_cost - rush.shortage_cost) / delayed
        choice = "Both options cost the same"
        if difference <= -0.005:
            choice = "Expedite the receipt"
        elif difference >= 0.005:
            choice = "Wait for delivery"
        detail = (f"Break-even freight is ${threshold:,.2f} per delayed unit."
                  if threshold >= 0 else "Even free rush freight leaves more stock to carry.")
        st.html(f'<section class="order-decision"><h3>{choice}</h3>'
                f'<p>At ${rates["expedite"]:,.2f} per unit to expedite {delayed:,} units. {detail}</p></section>')
    else:
        st.caption("All receipts arrive this cycle. Enter a scheduled receipt and set its delayed share to compare rush freight.")
    with st.expander("Check the quantities and costs"):
        st.dataframe(frame.round(2))
