import logging
import numpy as np
import pandas as pd
from pipeline import storage

HISTORY, PERF = "forecasts/history.csv", "logs/performance.csv"
QUANTILES = {"q10": 0.1, "q50": 0.5, "q90": 0.9}

def pinball(y, q, tau):
    e = y - q
    return np.maximum(tau * e, (tau - 1) * e)

def check_alerts(perf):
    """The rules. Each failure is one ERROR line, which the Azure Monitor alert watches for."""
    one_step = perf[perf["h"] == 1].sort_values("timestamp")
    problems = []
    last3 = one_step.tail(3)
    if len(last3) == 3 and not last3["inside"].astype(bool).any():
        problems.append("actual outside the 80% range 3 months running")
    last6 = one_step.tail(6)
    if len(last6) == 6:
        skill = 1 - last6["ql"].sum() / last6["ql_snaive"].sum()
        if skill < 0:
            problems.append(f"6-month skill vs seasonal naive is {skill:.2f}")
        bias = ((last6["q50"] - last6["y"]) / last6["y"]).mean()
        if abs(bias) > 0.20:
            problems.append(f"6-month bias is {bias:+.0%}")
    for p in problems:
        logging.error("MONITOR ALERT: %s", p)
    return problems

def score_new_actual(hist, month, run_id):
    """Score every earlier forecast for `month`, now its actual is known. Safe to rerun."""
    if not storage.exists(HISTORY):
        return                                                   # first ever run: nothing to score
    perf = storage.read_csv(PERF, parse_dates=["timestamp", "origin"]) if storage.exists(PERF) else None
    if perf is not None and (perf["timestamp"] == month).any():
        return                                                   # already scored on an earlier run
    y = hist.set_index("timestamp")["ev"]
    past = storage.read_csv(HISTORY, parse_dates=["timestamp", "origin"])
    due = past[past["timestamp"] == month]
    due = due.drop_duplicates(["origin", "timestamp"], keep="last").copy()   # a rerun saves an origin twice
    due["y"] = y[month]
    due["h"] = (due["timestamp"].dt.to_period("M") - due["origin"].dt.to_period("M")).apply(lambda d: d.n)
    due["ql"] = sum(pinball(due["y"], due[c], t) for c, t in QUANTILES.items()) * 2 / len(QUANTILES)
    due["ql_snaive"] = abs(due["y"] - y.get(month - pd.offsets.MonthEnd(12), np.nan))  # shadow baseline
    due["inside"] = due["y"].between(due["q10"], due["q90"])
    due["scored_by"] = run_id
    perf = pd.concat([perf, due], ignore_index=True) if perf is not None else due
    storage.write_csv(perf, PERF)
    check_alerts(perf)