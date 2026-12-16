"""Single-period purchasing scenarios, all scored against the same demand."""

from math import ceil, isfinite

import pandas as pd


STEPS = ["Order full forecast", "Use stock and receipts", "Receipt arrives late", "Expedite delayed units"]
COST_COLORS = {"holding_cost": "#197366", "shortage_cost": "#A3532F", "expedite_cost": "#526879"}
COST_LABELS = {"holding_cost": "Closing stock", "shortage_cost": "Unmet demand", "expedite_cost": "Extra freight"}
DEMO_ASSUMPTIONS = dict(on_hand=30, inbound=20, delayed=20, holding=2., shortage=8., expedite=3.)


def order_scenarios(forecast: float, demand: float, *, on_hand: float, inbound: float,
                    delayed: float, holding: float, shortage: float, expedite: float) -> pd.DataFrame:
    """Place a whole-unit order before demand is known. Only the existing receipt can slip."""
    if any(not isfinite(v) or v < 0 for v in (forecast, demand, on_hand, inbound, delayed, holding, shortage, expedite)):
        raise ValueError("Quantities and unit costs must be finite and nonnegative.")
    if delayed > inbound:
        raise ValueError("Delayed units cannot exceed the scheduled receipt.")
    full_order = ceil(forecast)
    net_order = max(0, ceil(forecast - on_hand - inbound))
    rows = []
    for step, ordered, late, recovered in zip(
        STEPS, [full_order, net_order, net_order, net_order], [0, 0, delayed, delayed], [0, 0, 0, delayed]
    ):
        received = inbound - late + recovered
        available = on_hand + ordered + received
        left = max(0., available - demand)
        short = max(0., demand - available)
        rows.append(dict(step=step, ordered=ordered, receipt_available=received, expedited=recovered,
                         available=available, left=left, short=short, holding_cost=holding * left,
                         shortage_cost=shortage * short, expedite_cost=expedite * recovered))
    result = pd.DataFrame(rows).set_index("step")
    result["cost"] = result[["holding_cost", "shortage_cost", "expedite_cost"]].sum(axis=1)
    return result
