"""Discrete-event simulation of weekly ordering with lost sales and delivery delays."""
from __future__ import annotations

import numpy as np
import simpy


def simulate(demand: np.ndarray, order_fn, initial_stock: np.ndarray,
             lead_times: np.ndarray, review_days: int = 7) -> dict:
    """demand: (days, items). order_fn(week, day, position) -> units per item.

    lead_times holds one delivery delay (days) per review, shared by all items, so
    every policy compared on the same array faces the same delays. Deliveries
    arrive before that day's sales.
    """
    env = simpy.Environment()
    stock = initial_stock.astype(float).copy()
    on_order = np.zeros_like(stock)
    total = dict(sold=0.0, lost=0.0, held_unit_days=0.0, stockout_item_days=0, orders=0, units_ordered=0.0)
    log = []

    def delivery(qty, delay):
        yield env.timeout(delay)
        stock[:] += qty
        on_order[:] -= qty

    def reviewer():
        week = 0
        while env.now < len(demand):
            qty = order_fn(week, int(env.now), stock + on_order)
            log.append(qty)
            if qty.sum() > 0:
                on_order[:] += qty
                total["orders"] += int((qty > 0).sum())
                total["units_ordered"] += float(qty.sum())
                env.process(delivery(qty, int(lead_times[week])))
            week += 1
            yield env.timeout(review_days)

    def sales():
        yield env.timeout(0.5)  # after the day's deliveries and review
        for d in demand:
            sold = np.minimum(stock, d)
            stock[:] -= sold
            total["sold"] += float(sold.sum())
            total["lost"] += float((d - sold).sum())
            total["stockout_item_days"] += int((d > sold).sum())
            total["held_unit_days"] += float(stock.sum())
            yield env.timeout(1)

    env.process(reviewer())
    env.process(sales())
    env.run(until=len(demand))
    total["fill_rate"] = total["sold"] / (total["sold"] + total["lost"])
    total["order_log"] = log
    return total
