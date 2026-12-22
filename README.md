# Forecast → optimize → simulate

Weekly inventory ordering for 50 items on the Kaggle Store Item Demand data.

1. **Forecast** 14-day demand (7-day lead time + 7-day review) with LightGBM. Code in `src/models.py` and `src/load_data.py` is copied from demand-forecasting-benchmark.
2. **Optimize** all 50 orders together with a Gurobi mixed-integer program over 15 demand scenarios built from 2016 forecast errors.
3. **Apply rules:** 12-unit cases, 4-case minimum order, shared limit on units on hand plus on order.
4. **Simulate** 2017 day by day in SimPy with lost sales and fixed or random (5–9 day) delivery delays.

Policies: `reorder_point` (90-day average, no model), `forecast_rule` (LightGBM + order-up-to), `forecast_optimizer` (LightGBM + Gurobi).

## Results
Cost saving against `reorder_point`, mean of one fixed and three random lead-time runs:

| Capacity | Rule, store 1 | Optimizer, store 1 | Rule, store 2 | Optimizer, store 2 |
|----------|---------------|--------------------|---------------|--------------------|
| 0.9×     | 8.2%          | 7.2%               | 9.0%          | 8.1%               |
| 1.0×     | 14.0%         | 13.6%              | 15.1%         | 14.6%              |
| 1.2×     | 21.4%         | 21.4%              | 22.4%         | 22.3%              |

**The optimizer does not beat the simple forecast rule.** The saving comes from the forecast.

### A change made after seeing results
The first optimizer lost to the reorder point at 0.9× capacity (−7.5%): every short unit cost the same, so it left some items with no order. A small penalty on deep shortages fixed this. It was diagnosed on the store 1 test year, so store 1 optimizer figures are not a clean holdout; store 2 was run only after the change. `results/runs_store1_without_spread.csv` keeps the first run.

## Limitations
- Costs ($0.05 per unit per day held, $2 per lost sale), lead times, case sizes and capacity are assumed.
- Sales data is treated as true demand, and it is a competition dataset, not a company's records.
- The optimizer plans one 14-day total, not day-by-day arrivals.

## Run
```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python run.py 1   # store 1, reads data/train.csv
.venv/bin/python run.py 2   # store 2
```
The data is not included: download `train.csv` from the [Kaggle competition](https://www.kaggle.com/c/demand-forecasting-kernels-only) into `data/`, or pass its path as a second argument. Gurobi's bundled pip license is size-limited and for non-production use.
