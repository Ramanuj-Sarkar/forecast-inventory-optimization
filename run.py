"""Forecast -> optimize -> simulate on Kaggle store-item sales (store 1, 50 items).

Timeline: error scenarios come from 2016 forecasts by a model trained through 2015;
the 2017 test year uses a model trained through 2016. Costs, lead times, case
sizes and capacity are assumptions, not data.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import NormalDist

import gurobipy as gp
import numpy as np
import pandas as pd

from src.load_data import load_data
from src.models import fit_lightgbm, predict_with_lags
from src.policy import Rules, apply_rules, optimize_orders
from src.simulate import simulate

HERE = Path(__file__).resolve().parent
LEAD, REVIEW = 7, 7
H = LEAD + REVIEW
N_SCEN = 15
HOLD_DAY = 0.05                 # $ per unit per day
LOST = 2.00                     # $ per unit of unmet demand
HOLD_WEEK = HOLD_DAY * REVIEW   # holding cost used when choosing orders


def forecasts(df, train_end, origins):
    """(origins, items) forecast of total demand over the next H days."""
    model = fit_lightgbm(df[df.date <= train_end], yearly_lags=True)
    groups = [g for _, g in df.groupby("item")]
    return np.array([[predict_with_lags(model, g, o, H, yearly_lags=True).sum() for g in groups]
                     for o in origins])


def main(data_path, store=1):
    df = load_data(data_path)
    df = df[df.store == store].copy()
    tag = f"store{store}"
    wide = df.pivot(index="date", columns="item", values="sales")

    # Forecast errors on 2016 become demand scenarios.
    cal = pd.date_range("2015-12-31", "2016-12-17", freq="7D")
    cal_fc = forecasts(df, "2015-12-31", cal)
    actual = np.array([wide.loc[o + pd.Timedelta(days=1): o + pd.Timedelta(days=H)].sum() for o in cal])
    q = (np.arange(N_SCEN) + 0.5) / N_SCEN
    err_q = np.quantile(actual / cal_fc, q, axis=0).T        # (items, S) multiplicative errors

    test = wide.loc["2017-01-01":"2017-12-31"]
    origins = [test.index[d] - pd.Timedelta(days=1) for d in range(0, len(test), REVIEW)]
    fc = forecasts(df, "2016-12-31", origins)
    test_actual = np.array([wide.loc[o + pd.Timedelta(days=1): o + pd.Timedelta(days=H)].sum() for o in origins])
    complete = [i for i, o in enumerate(origins) if o + pd.Timedelta(days=H) <= test.index[-1]]
    wape = float(np.abs(fc[complete] - test_actual[complete]).sum() / test_actual[complete].sum())

    ratio = LOST / (LOST + HOLD_WEEK)
    base_capacity = float(wide.loc["2016"].mean().sum() * H * 1.15)
    initial = np.ceil(wide.loc["2016-12-25":"2016-12-31"].mean().to_numpy() * H)

    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()

    def policies(rules):
        def reorder_point(week, day, position):
            # Baseline: trailing 90-day mean and standard deviation, no forecast model.
            past = wide.loc[:origins[week]].tail(90)
            z = NormalDist().inv_cdf(ratio)
            target = past.mean().to_numpy() * H + z * past.std().to_numpy() * np.sqrt(H)
            return apply_rules(target, position, rules)

        def forecast_rule(week, day, position):
            target = fc[week] * np.quantile(err_q, ratio, axis=1)
            return apply_rules(target, position, rules)

        def forecast_optimizer(week, day, position):
            return optimize_orders(fc[week][:, None] * err_q, position, rules,
                                   HOLD_WEEK, LOST, env)

        return {"reorder_point": reorder_point, "forecast_rule": forecast_rule,
                "forecast_optimizer": forecast_optimizer}

    def run_case(cap_mult, seed):
        rules = Rules(capacity=base_capacity * cap_mult)
        rng = np.random.default_rng(seed)
        leads = rng.integers(5, 10, size=len(origins)) if seed else np.full(len(origins), LEAD)
        out = {}
        for name, fn in policies(rules).items():
            r = simulate(test.to_numpy(), fn, initial, leads, REVIEW)
            r.pop("order_log")
            r["cost"] = r["held_unit_days"] * HOLD_DAY + r["lost"] * LOST
            out[name] = r
        return out

    rows = []
    for cap in (0.9, 1.0, 1.2):
        for seed in (0, 1, 2, 3):
            for name, r in run_case(cap, seed).items():
                rows.append(dict(capacity=cap, lead_seed=seed, policy=name, **r))
            print(f"done capacity {cap} seed {seed}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(HERE / "results" / f"runs_{tag}.csv", index=False)
    summary = res.groupby(["capacity", "policy"])[["cost", "fill_rate", "stockout_item_days",
                                                    "held_unit_days"]].mean()
    print(summary.round(3).to_string())
    cost = summary["cost"].unstack()
    saving = {c: {p: float(1 - cost.loc[c, p] / cost.loc[c, "reorder_point"])
                  for p in ("forecast_rule", "forecast_optimizer")} for c in cost.index}
    out = dict(forecast_wape_14d=wape, base_capacity=base_capacity, cost_saving_vs_reorder_point=saving)
    (HERE / "results" / f"summary_{tag}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    store = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    path = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "data" / "train.csv"
    main(path, store)
