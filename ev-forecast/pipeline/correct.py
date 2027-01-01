import numpy as np
import pandas as pd
from pipeline import storage

HISTORY = "forecasts/history.csv"

def correction_factor(origin, sales, cfg):
    """Log correction at this origin from the last k one-month-ahead misses (0 = no correction).
    Misses compare the actual with the saved *uncorrected* median, so the correction never corrects itself."""
    c = cfg["correction"]
    if not storage.exists(HISTORY):
        return 0.0
    past = storage.read_csv(HISTORY, parse_dates=["origin", "timestamp"])
    one_step = (past[(past['h']==1) &
                (past['model_version'] ==  cfg["model_version"])]
                .drop_duplicates("timestamp", keep="last") 
                .merge(sales[["timestamp","ev"]],
                       on = "timestamp"))
    recent = one_step[(one_step["timestamp"] > origin - pd.offsets.MonthEnd(c["k"]))
                      & (one_step["timestamp"] <= origin)]  
    if recent.empty:
        return 0.0
    misses = np.log(recent["ev"].clip(lower=1) / recent["q50_raw"].clip(lower=1))
    return float(np.clip(c["damping"] * misses.mean(), -c["clip"], c["clip"]))

def apply_correction(fc, corr):
    """Keep the uncorrected quantiles, then scale every quantile and horizon by exp(corr)."""
    fc = fc.copy()
    for q in ("q10", "q50", "q90"):
        fc[f"{q}_raw"] = fc[q]
        fc[q] = fc[q] * np.exp(corr)
    return fc.assign(correction=corr)