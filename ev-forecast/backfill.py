# One-off, in a notebook or a script, before the first live run
import json, os, sys
from pathlib import Path
import pandas as pd

TEST = False                                      # True: check access only. False: run the backfill
PRODUCTION_CONTAINER = "datanew"

root = Path(r"C:\dev\projects\TSFM - Monthly EV Sales forecast\ev-forecast")
os.chdir(root)                                   # so model_config.json is found
sys.path.insert(0, str(root))                    # so pipeline can be imported

values = json.loads((root / "local.settings.json").read_text())["Values"]
for name, value in values.items():
    os.environ.setdefault(name, value)
if not TEST:
    os.environ["BLOB_CONTAINER"] = PRODUCTION_CONTAINER   # the container the live run reads
    # os.environ["BLOB_PREFIX"] = "ev-forecast"           # if production uses one

from pipeline import storage                     # only now: both read the settings on import
from pipeline.forecast import CFG, forecast

HISTORY = "forecasts/history.csv"
print("Container:", os.environ["BLOB_CONTAINER"], "| prefix:", os.environ.get("BLOB_PREFIX") or "(none)")

if TEST:
    storage.write_text("ok", "logs/access_test.txt")
    print(storage.read_text("logs/access_test.txt"),
          storage.exists("data/monthly_sales.csv"), storage.exists("data/events.csv"))
else:
    sales = storage.read_csv("data/monthly_sales.csv", parse_dates=["timestamp"])
    today = pd.Timestamp.now(tz="Australia/Sydney").normalize().tz_localize(None)
    first_live = today - pd.offsets.MonthEnd(1)  # the first live run's origin, as run.py works it out
    origins = [first_live - pd.offsets.MonthEnd(j) for j in range(CFG["correction"]["k"], 0, -1)]
    print(sales["timestamp"].tail(3).tolist())
    print("origins:", origins)
    print("First live origin:", f"{first_live:%b %Y}", "| backfill origins:", [f"{o:%b %Y}" for o in origins])
    assert max(origins) <= sales["timestamp"].max(), "the sales file doesn't reach the last backfill origin yet"

    if storage.exists(HISTORY):
        past = storage.read_csv(HISTORY)
        if ((past["run_id"] == "backfill") & (past["model_version"] == CFG["model_version"])).any():
            raise RuntimeError("This model_version is already backfilled; delete those rows first to redo it")

    rows = []
    for origin in origins:
        fc = forecast(sales[sales["timestamp"] <= origin])         # only the data known at that origin
        rows.append(fc.assign(q10_raw=fc["q10"], q50_raw=fc["q50"], q90_raw=fc["q90"], correction=0.0,
                              origin=origin, run_id="backfill", model_version=CFG["model_version"]))
        print(f"{origin:%b %Y}: notes {fc['notes'].iloc[0]}, h=1 median {fc['q50'].iloc[0]:,.0f}")
    storage.append_csv(pd.concat(rows, ignore_index=True), HISTORY)