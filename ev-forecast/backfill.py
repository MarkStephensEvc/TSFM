# One-off, in a notebook or a script, before the first live run
import pandas as pd
from pipeline import storage
from pipeline.forecast import CFG, forecast

sales = storage.read_csv("data/monthly_sales.csv", parse_dates=["timestamp"])
first_live = sales["timestamp"].max()                            # the first live origin
rows = []
for j in range(CFG["correction"]["k"], 0, -1):
    origin = first_live - pd.offsets.MonthEnd(j)
    fc = forecast(sales[sales["timestamp"] <= origin])           # only the data known at that origin
    rows.append(fc.assign(q10_raw=fc["q10"], q50_raw=fc["q50"], q90_raw=fc["q90"], correction=0.0,
                          origin=origin, run_id="backfill", model_version=CFG["model_version"]))
storage.append_csv(pd.concat(rows, ignore_index=True), "forecasts/history.csv")