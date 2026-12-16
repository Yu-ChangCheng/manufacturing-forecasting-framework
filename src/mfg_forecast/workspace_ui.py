"""Home and navigation for the local planning workspace."""

import streamlit as st


def masthead(home, forecast, pilot):
    with st.container(key="masthead"):
        brand, first, second, third = st.columns([5, 1.25, 1.25, 1.7], vertical_alignment="center")
        brand.html('<div class="lab-brand"><span class="lab-mark" aria-hidden="true"><i></i><i></i><i></i></span>Demand Forecast Lab</div>')
        first.page_link(home, label="Workspace")
        second.page_link(forecast, label="Forecast")
        third.page_link(pilot, label="Pilot review")


def workspace(forecast, pilot, docs):
    with st.container(key="feature"):
        copy, art = st.columns([1.18, 1], vertical_alignment="center")
        with copy:
            st.html('<div class="feature-copy"><small>Seasonal packaging demo</small>'
                    '<h1>Plan the next order.</h1><p>Bring two numbers to the planning meeting. '
                    'See where the forecasts disagree, then try the order you would place.</p></div>')
            if st.button("Run seasonal demo", type="primary", icon=":material/play_arrow:"):
                st.session_state.forecast_intent = "demo"
                st.switch_page(forecast)
        art.html('<div class="factory" aria-hidden="true"><div class="bays"></div>'
                 '<i class="lamp"></i><i class="lamp"></i><i class="lamp"></i>'
                 '<div class="cartons">' + '<i></i>' * 12 + '</div>'
                 '<div class="track"></div><div class="legs"></div></div>')

    upload, review = st.columns(2)
    with upload.container(key="upload_card"):
        st.html('<span class="paper-icon" aria-hidden="true"></span><h2 class="card-title">Forecast your demand</h2>'
                '<p class="card-copy">Start with dates, item names and quantities from a CSV or Excel file.</p>')
        if st.button("Use my own file", icon=":material/upload_file:"):
            st.session_state.forecast_intent = "upload"
            st.switch_page(forecast)
    with review.container(key="review_card"):
        st.html('<span class="paper-icon receipt" aria-hidden="true"></span><h2 class="card-title">Review a saved pilot</h2>'
                '<p class="card-copy">Reopen the team’s order. Which forecast came closer on the item you bought?</p>')
        if st.button("Open pilot review", icon=":material/receipt_long:"):
            st.switch_page(pilot)

    if "latest_run" in st.session_state:
        run = st.session_state.latest_run
        with st.container(border=True):
            meta, action = st.columns([3, 1], vertical_alignment="center")
            meta.markdown("**Latest forecast in this session**")
            meta.text(f"{run.source} · {len(run.items)} items · {run.horizon}-month lead")
            if action.button("View result"):
                st.session_state.forecast_intent = "results"
                st.switch_page(forecast)
    if st.button("Explore the public car-parts replay", icon=":material/insights:"):
        st.session_state.pilot_source = "Explore public replay"
        st.switch_page(pilot)
    clips = {"Inside a Random Forest": "forest", "Forecasts and actual demand": "forecasts",
             "Backtest one month at a time": "backtest", "Estimate planning time": "time"}
    with st.expander("Watch a forecast replay"):
        choice = st.selectbox("Animated example", list(clips), index=None, placeholder="Choose a clip")
        if choice:
            st.image(str(docs / f"forecast-card-{clips[choice]}.gif"), width=1064)
        st.caption("[Read the four cards in numbers](https://github.com/Yu-ChangCheng/manufacturing-forecasting-framework/blob/main/docs/random-forest-demo.md#the-four-cards-in-numbers)")
    st.caption("[Getting started](https://github.com/Yu-ChangCheng/manufacturing-forecasting-framework/blob/main/docs/getting-started.md)"
               "   ·   [Model notebook](https://github.com/Yu-ChangCheng/manufacturing-forecasting-framework/blob/main/notebooks/monthly_demand_workbench.ipynb)"
               "   ·   [Forecast troubleshooting](https://github.com/Yu-ChangCheng/manufacturing-forecasting-framework#forecast-troubleshooting)")
