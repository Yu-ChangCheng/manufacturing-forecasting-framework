import pytest

from mfg_forecast.order_check import DEMO_ASSUMPTIONS, STEPS, order_scenarios


def scenarios(forecast=120, demand=116, **updates):
    return order_scenarios(forecast, demand, **(DEMO_ASSUMPTIONS | updates))


def test_carton_story_reconciles_units_and_costs():
    results = scenarios()
    assert results.index.tolist() == STEPS
    assert results.ordered.tolist() == [120, 70, 70, 70]
    assert results.left.tolist() == [54, 4, 0, 4]
    assert results.short.tolist() == [0, 0, 16, 0]
    assert results.cost.tolist() == [108, 8, 128, 68]
    assert results.expedite_cost.tolist() == [0, 0, 0, 60]


@pytest.mark.parametrize(("quote", "difference"), [(3, -60), (6, 0), (7, 20)])
def test_freight_decision_changes_at_the_quote(quote, difference):
    waiting, rushing = scenarios(expedite=quote).iloc[-2:].cost
    assert rushing - waiting == difference


def test_order_is_set_before_demand_and_rounded_up():
    low = scenarios(120.2, 0)
    high = scenarios(120.2, 200)
    assert low.ordered.tolist() == high.ordered.tolist() == [121, 71, 71, 71]
    assert scenarios(4).ordered.tolist() == [4, 0, 0, 0]


def test_no_delay_makes_recovery_unnecessary():
    assert scenarios(delayed=0).cost.tolist() == [108, 8, 8, 8]


@pytest.mark.parametrize("updates", [{"delayed": 21}, {"holding": -1}, {"demand": float("nan")},
                                     {"forecast": float("inf")}, {"on_hand": -3}])
def test_rejects_impossible_inputs(updates):
    with pytest.raises(ValueError):
        scenarios(**updates)
