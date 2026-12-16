"""An item-level view of the practical cost of forecasting high or low."""

from html import escape

import pandas as pd
import streamlit as st

from .diagnostics import paired_directional_misses
from .selection import ModelCheck


@st.fragment
def item_tradeoff(predictions: pd.DataFrame, item: str, check: ModelCheck, names: dict[str, str]) -> None:
    later = predictions[predictions.item_id.eq(item) & predictions.target_month.isin(check.errors.index)]
    misses, count = paired_directional_misses(later, check.reference, check.candidate)
    st.subheader("What if a low forecast hurts more?")
    if not count:
        st.info(f"No paired forecasts for {item} in the later check months. Choose another planning item.")
        return
    st.caption(f"{item} · {count} paired {'month' if count == 1 else 'months'} "
               f"· {later.target_month.min():%b %Y} – {later.target_month.max():%b %Y}")
    scale = max(1., misses.to_numpy().max())
    bars = []
    for method, row in misses.iterrows():
        cells = []
        for direction, units in row.items():
            cells.append(f'<td><span>{units:,.1f}</span><div class="miss-track" aria-hidden="true">'
                         f'<i class="{direction}" style="width:{100*units/scale:.3f}%"></i></div></td>')
        bars.append(f'<tr><th scope="row">{escape(names[method])}</th>{"".join(cells)}</tr>')
    st.html('<table class="miss-table"><thead><tr><th scope="col">Method</th>'
            '<th scope="col">Units below demand</th><th scope="col">Units above demand</th></tr></thead>'
            f'<tbody>{"".join(bars)}</tbody></table>')
    presets = {"Equal weight": (1, 1), "Too low": (3, 1), "Too high": (1, 3)}
    priority = st.radio("Which miss matters more?", [*presets, "Custom"], horizontal=True)
    if priority == "Custom":
        below = st.number_input("Points per unit below demand", min_value=0., value=1., step=.5,
                                help="One unit above demand counts as one point.")
        above = 1
    else:
        below, above = presets[priority]
    scores = (below * misses.below + above * misses.above).round(1)
    first, second = scores.sort_values(kind="stable").index
    if scores[first] == scores[second]:
        verdict = f"The two methods tie at {scores[first]:,.1f} points to one decimal place."
    else:
        verdict = (f"{names[first]} had the lower penalty on this item "
                   f"({scores[first]:,.1f} vs {scores[second]:,.1f} points for {names[second]}).")
    st.write(verdict)
    st.caption(f"Each unit below demand counts {below:g} {'point' if below == 1 else 'points'}. "
               f"Each unit above counts {above}.")
    gap = misses.loc[check.candidate] - misses.loc[check.reference]
    if gap.below * gap.above < 0:
        threshold = -gap.above / gap.below
        less_under = names[misses.below.idxmin()]
        st.write(f"**Where the choice changes.** The two methods break even when a unit below demand "
                 f"carries about **{threshold:,.2f}×** the penalty of a unit above. "
                 f"Above that threshold, {less_under} scores better on these months.")
