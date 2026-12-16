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
        copy, action = st.columns([2, 1], vertical_alignment="center")
        copy.html('<div class="feature-copy"><h1>Plan the next order.</h1>'
                  '<p>One packaging buyer. Three forecasts. Which would you trust before Friday’s order?</p></div>')
        with action:
            if st.button("Use my own file", type="primary", icon=":material/upload_file:", use_container_width=True):
                st.session_state.forecast_intent = "upload"
                st.switch_page(forecast)
            if st.button("Run seasonal demo", icon=":material/play_arrow:", use_container_width=True):
                st.session_state.forecast_intent = "demo"
                st.switch_page(forecast)
        st.video(str(docs / "forecast-replay.mp4"))
        st.caption("Press play. In June and October, pick a forecast before the white demand dot appears.")

    evidence, review = st.columns(2)
    with evidence.container(key="demo_card"):
        st.html('<span class="paper-icon" aria-hidden="true"></span><h2 class="card-title">A year of spare parts</h2>'
                '<p class="card-copy">See which method missed less demand across 2,674 parts.</p>')
        if st.button("Explore the public car-parts replay", icon=":material/insights:"):
            st.session_state.pilot_source = "Explore public replay"
            st.switch_page(pilot)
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
    clips = {"Inside a Random Forest": "forest", "Backtest one month at a time": "backtest",
             "Estimate planning time": "time"}
    with st.expander("More planning clips"):
        choice = st.selectbox("Animated example", list(clips), index=None, placeholder="Choose a clip")
        if choice:
            st.image(str(docs / f"forecast-card-{clips[choice]}.gif"), width=1064)
        st.caption("[Read the four cards in numbers](https://github.com/Yu-ChangCheng/manufacturing-forecasting-framework/blob/main/docs/random-forest-demo.md#the-four-cards-in-numbers)")
    st.caption("[Getting started](https://github.com/Yu-ChangCheng/manufacturing-forecasting-framework/blob/main/docs/getting-started.md)"
               "   ·   [Model notebook](https://github.com/Yu-ChangCheng/manufacturing-forecasting-framework/blob/main/notebooks/monthly_demand_workbench.ipynb)"
               "   ·   [Forecast troubleshooting](https://github.com/Yu-ChangCheng/manufacturing-forecasting-framework#forecast-troubleshooting)")
