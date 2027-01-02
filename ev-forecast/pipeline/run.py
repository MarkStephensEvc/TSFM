import json, logging, uuid, os
import numpy as np
import pandas as pd
from pathlib import Path
from pipeline import storage
from pipeline.correct import correction_factor, apply_correction
from pipeline.ingest import fetch_month, validate
from pipeline.events import fetch_events, validate_event, to_rows
from pipeline.evaluate import collect
from pipeline.forecast import CFG, forecast
from pipeline.monitor import score_new_actual          

SALES, EVENTS = "data/monthly_sales.csv", "data/events.csv"
LATEST, HISTORY, REVIEWS = "forecasts/latest.csv", "forecasts/history.csv", "logs/reviews.csv"

VERSION_FILE = Path(__file__).resolve().parents[1] / "VERSION"
CODE_VERSION = VERSION_FILE.read_text().strip() if VERSION_FILE.exists() else "local"                   

def run_monthly():
    if os.environ.get("MONITOR_TEST_ALERT") == "1":
        logging.error("MONITOR ALERT: test alert; remove the MONITOR_TEST_ALERT setting")
    run_id = uuid.uuid4().hex[:8]
    today = pd.Timestamp.now(tz="Australia/Sydney").normalize().tz_localize(None)
    month = today - pd.offsets.MonthEnd(1)             # last complete month = the new origin
    hist = storage.read_csv(SALES, parse_dates=["timestamp"])

    # 1-2. Sales: search, check, review, retry with feedback. A rejection stops the run
    if month not in set(hist["timestamp"]):
        def fetch_sales(feedback):
            rec = fetch_month(month, feedback)
            if not rec.published:                       # retrying won't help: stop and rerun later
                raise RuntimeError(f"{month:%b %Y} figures aren't published yet")
            return [rec]
        ok, rejected, log = collect(fetch_sales, lambda rec: validate(rec, hist, month), "monthly sales figures")
        storage.append_csv(pd.DataFrame(log).assign(run_id=run_id, origin=month), REVIEWS)
        if rejected:
            rec, problems = rejected[0]
            storage.write_text(rec.model_dump_json(indent=2), f"quarantine/{month:%Y-%m}_{run_id}.json")
            raise RuntimeError(f"{month:%b %Y} not ingested: {problems}")   # no forecast from bad data
        rec = ok[0]
        row = {"timestamp": month, "ev": rec.ev_sales, "tesla": rec.tesla_sales,
               "byd": rec.byd_sales, "total_cars": rec.total_sales,
               "sources": " ".join(map(str, rec.sources)), "run_id": run_id}
        hist = pd.concat([hist, pd.DataFrame([row])], ignore_index=True).sort_values("timestamp")
        storage.write_csv(hist, SALES)

    # 3-4. Events, if a deployed model uses notes. A rejected event is quarantined; the run goes on
    done = f"logs/events_{month:%Y-%m}.done"
    if CFG["use_notes"] and not storage.exists(done): 
        existing = storage.read_csv(EVENTS, dtype=str)
        try:
            ok, rejected, log = collect(lambda fb: fetch_events(month, today, existing, fb),
                                        lambda ev: validate_event(ev, existing, month, today), "events")
        except Exception as e:                         # a failed search never stops the forecast
            logging.warning("Events not updated for %s: %s", f"{month:%b %Y}", e)
        else:
            storage.append_csv(pd.DataFrame(log).assign(run_id=run_id, origin=month), REVIEWS)
            if ok:
                storage.write_csv(pd.concat([existing, to_rows(ok, existing, run_id)], ignore_index=True), EVENTS)
            if rejected:
                bad = [{"event": ev.model_dump(mode="json"), "problems": p} for ev, p in rejected]
                storage.write_text(json.dumps(bad, indent=2), f"quarantine/events_{month:%Y-%m}_{run_id}.json")
            storage.write_text(run_id, done)            # a rerun doesn't search again

    # Score earlier forecasts against the new actual (Part 15)
    score_new_actual(hist, month, run_id)

    # 5-6. Forecast the next 6 months with the evaluated context and settings (and the updated events), and export
    raw = forecast(hist)                                   # the model's own forecast, with h
    corr = correction_factor(month, hist, CFG)             # from misses known at this origin, before this run is saved
    logging.info("Correction for %s: x%.3f", f"{month:%b %Y}", np.exp(corr))
    fc = apply_correction(raw, corr).assign(origin=month, run_id=run_id, model_version=CFG["model_version"],
                                            code_version=CODE_VERSION)
    storage.write_csv(fc, LATEST)
    storage.append_csv(fc, HISTORY)
    return {"run_id": run_id, "origin": f"{month:%Y-%m}", "months_of_context": len(hist)}