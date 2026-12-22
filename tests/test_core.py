import gurobipy as gp
import numpy as np

from src.policy import Rules, apply_rules, optimize_orders
from src.simulate import simulate


def check_rules(q, position, rules):
    assert (q % rules.case_pack == 0).all()
    assert ((q == 0) | (q >= rules.case_pack * rules.min_cases)).all()
    assert q.sum() <= max(rules.capacity - position.sum(), 0)


def test_heuristic_and_optimizer_obey_rules():
    rng = np.random.default_rng(0)
    scen = rng.uniform(100, 400, size=(6, 15))
    pos = rng.uniform(0, 100, size=6)
    rules = Rules(capacity=900)
    with gp.Env(params={"OutputFlag": 0}) as env:
        check_rules(optimize_orders(scen, pos, rules, 0.35, 2.0, env), pos, rules)
    check_rules(apply_rules(scen.mean(axis=1), pos, rules), pos, rules)


def test_simulation_conserves_demand_and_respects_lead_time():
    demand = np.full((10, 1), 5.0)
    r = simulate(demand, lambda w, d, p: np.array([100.0]) if w == 0 else np.zeros(1),
                 np.zeros(1), np.array([3, 3]))
    assert r["lost"] == 15  # days 0-2, before the delivery
    assert r["sold"] == 35
    assert r["sold"] + r["lost"] == demand.sum()


def test_optimizer_spreads_shortage_when_capacity_binds():
    mean = np.linspace(200, 900, 20)
    scen = mean[:, None] * np.linspace(0.95, 1.05, 15)
    pos = mean * 0.4
    rules = Rules(capacity=mean.sum() * 0.8)
    with gp.Env(params={"OutputFlag": 0}) as env:
        q = optimize_orders(scen, pos, rules, 0.35, 2.0, env)
    check_rules(q, pos, rules)
    assert ((pos + q) / mean).min() > 0.65
