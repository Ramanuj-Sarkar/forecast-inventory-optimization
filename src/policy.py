"""Ordering policies. All of them obey the same business rules."""
from __future__ import annotations

from dataclasses import dataclass

import gurobipy as gp
import numpy as np
from gurobipy import GRB


@dataclass(frozen=True)
class Rules:
    case_pack: int = 12        # orders come in whole cases
    min_cases: int = 4         # minimum order per item, if it is ordered at all
    capacity: float = np.inf   # limit on total units on hand plus on order


def apply_rules(target: np.ndarray, position: np.ndarray, rules: Rules) -> np.ndarray:
    """Order-up-to heuristic: round to cases, apply the minimum, then trim to capacity."""
    need = np.maximum(target - position, 0)
    cases = np.ceil(need / rules.case_pack).astype(int)
    small = (cases > 0) & (cases < rules.min_cases)
    cases[small] = np.where(cases[small] * 2 >= rules.min_cases, rules.min_cases, 0)
    room = max(rules.capacity - position.sum(), 0)
    # Over capacity: remove a case from the item that is best covered, until it fits.
    while cases.sum() * rules.case_pack > room:
        cover = (position + cases * rules.case_pack) / np.maximum(target, 1)
        i = int(np.argmax(np.where(cases > 0, cover, -np.inf)))
        cases[i] = 0 if cases[i] <= rules.min_cases else cases[i] - 1
    return cases * rules.case_pack


def optimize_orders(scenarios: np.ndarray, position: np.ndarray, rules: Rules,
                    holding: float, shortage: float, env: gp.Env,
                    spread: float = 0.01) -> np.ndarray:
    """Mixed-integer program choosing all item orders together.

    scenarios: (items, S) equally likely demand over lead time plus review period.
    Minimizes expected holding plus lost-sale cost subject to the rules.

    When capacity binds, a unit short costs the same for every item, so the plain
    model may leave some items empty. ``spread`` adds a small, increasing penalty
    for deep shortages so that they are shared across items.
    """
    n_items, n_s = scenarios.shape
    max_cases = np.ceil(np.maximum(scenarios.max(axis=1) - position, 0) / rules.case_pack)
    max_cases = np.maximum(max_cases, rules.min_cases)
    with gp.Model(env=env) as m:
        cases = m.addMVar(n_items, vtype=GRB.INTEGER, lb=0)
        ordered = m.addMVar(n_items, vtype=GRB.BINARY)
        over = m.addMVar((n_items, n_s), lb=0)
        under = m.addMVar((n_items, n_s), lb=0)
        m.addConstr(cases <= max_cases * ordered)
        m.addConstr(cases >= rules.min_cases * ordered)
        for s in range(n_s):
            m.addConstr(over[:, s] - under[:, s]
                        == position + rules.case_pack * cases - scenarios[:, s])
        if np.isfinite(rules.capacity):
            m.addConstr(rules.case_pack * cases.sum() <= max(rules.capacity - position.sum(), 0))
        mean = scenarios.mean(axis=1)
        deep = m.addMVar((n_items, 4), lb=0)
        for k in range(4):   # shortfall below 90%, 80%, 70%, 60% of mean demand
            m.addConstr(deep[:, k] >= (0.9 - 0.1 * k) * mean - position - rules.case_pack * cases)
        m.setObjective((holding * over.sum() + shortage * under.sum()) / n_s
                       + spread * shortage * deep.sum(), GRB.MINIMIZE)
        m.Params.MIPGap = 0.001
        m.Params.TimeLimit = 10
        m.optimize()
        if m.SolCount == 0:
            raise RuntimeError(f"no solution, status {m.Status}")
        return np.rint(cases.X).astype(int) * rules.case_pack
