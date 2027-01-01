import json, logging, os, tempfile
from functools import lru_cache
from pathlib import Path
import boto3
import numpy as np
import pandas as pd
from botocore.config import Config
from chronos import Chronos3Pipeline
from chronos.chronos3.text import BedrockTranslator, ForecastTexts
from pipeline import storage
from pipeline.features import CFG, build_target_covariates_at, add_future_total_cars, load_events, note_at

EVENTS = "data/events.csv"
ITEM_ID = "au"  

TEXT_OFF = {"cross_learning": False, "symmetric_averaging": False,
            "trend_differencing": False, "context_upsampling": False}

@lru_cache(maxsize=1)
def get_model():
    """Loaded once per instance, and reused on warm starts."""
    return Chronos3Pipeline.from_pretrained(CFG["hf_model_id"], device_map="cpu",revision=CFG["hf_revision"])

@lru_cache(maxsize=1)
def get_translator():
    """The translator you evaluated. boto3 reads the AWS keys from the app settings (Key Vault references)."""
    t = CFG["translator"]
    bedrock = boto3.client("bedrock-runtime", region_name=os.environ["AWS_REGION"],
                           config=Config(read_timeout=180, retries={"max_attempts": 2, "mode": "standard"}))
    return BedrockTranslator(t["model_id"], client=bedrock, max_tokens=t["max_tokens"],
                             request_fields=t["request_fields"], max_attempts=t["max_attempts"],
                             context_length=get_model().model_context_length)
    
def build_frames(hist):
    """Context and future frames at the latest month, exactly as the evaluation built them."""
    hist = hist.assign(item_id=ITEM_ID)               # the CSV in Blob has no item_id column
    ctx, fut = build_target_covariates_at(hist, origin=hist["timestamp"].max(), horizon=CFG["horizon"])
    fut = add_future_total_cars(ctx, fut)
    cols = ["item_id", "timestamp"] + CFG["exog_cols"]
    ctx = ctx.tail(CFG["train_window"]) if CFG["train_window"] else ctx   # null for Chronos-3: full history
    return ctx[cols + [CFG["target"]]], fut[cols]

def predict(ctx, fut, **kw):
    """One Chronos-3 forecast: an array with one row per month and the columns q10, q50, q90."""
    p = get_model().predict_df(
        ctx, future_df=fut, prediction_length=CFG["horizon"], quantile_levels=CFG["quantiles"],
        id_column="item_id", timestamp_column="timestamp", target=CFG["target"], **kw)
    return p[[str(q) for q in CFG["quantiles"]]].to_numpy()

def translation_at(ctx, origin):
    """This origin's note, translated once and saved in Blob. Returns (translation or None, status)."""
    note = note_at(origin, load_events(storage.read_csv(EVENTS)), horizon=CFG["horizon"], **CFG["notes"])
    if not note:
        return None, "no note"
    path = f"notes/{origin:%Y-%m}"                     # .txt: the note; .json: its translation
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "translation.json"
        if storage.exists(f"{path}.json") and storage.read_text(f"{path}.txt") == note:
            file.write_text(storage.read_text(f"{path}.json"))     # a rerun: same note, same translation
            ft = ForecastTexts.load(file)
        else:
            try:
                ft = get_translator().translate_df(
                    ctx[["item_id", "timestamp", CFG["target"]]], note, prediction_length=CFG["horizon"],
                    target=CFG["target"], freq="ME", strict=True)
            except Exception as e:                                  # nothing is saved, so a rerun tries again
                logging.warning("Note for %s not translated, forecasting without it: %s", f"{origin:%b %Y}", e)
                return None, "failed"
            ft.save(file)
            storage.write_text(note, f"{path}.txt")                 # the note first, then its translation
            storage.write_text(file.read_text(), f"{path}.json")
    item = ft.items.get(ITEM_ID)
    if item is None or not item.statements:                         # an empty translation still moves a forecast
        return None, "no statements"
    return ft, "used"

def forecast(hist):
    """The chosen model, before the correction: native + (with notes - without notes)."""
    ctx, fut = build_frames(hist)
    origin = ctx["timestamp"].max()
    q = predict(ctx, fut)                                           # 1. native: Chronos-3's own settings
    ft, notes = translation_at(ctx, origin) if CFG["use_notes"] else (None, "off")
    if ft is not None:
        try:
            with_notes = predict(ctx, fut, text=ft)                 # 2. with the notes (text turns the four off)
            without = predict(ctx, fut, **TEXT_OFF)                 # 3. the same settings, no notes
        except Exception as e:                                      # a bad translation never stops the forecast
            logging.warning("Notes forecast failed for %s, using the native one: %s", f"{origin:%b %Y}", e)
            notes = "failed"
        else:
            q = np.sort(q + (with_notes - without), axis=1)         # 1 + the notes' effect, q10 <= q50 <= q90
    return pd.DataFrame({"timestamp": fut["timestamp"].values, "h": np.arange(1, len(fut) + 1),
                         "q10": q[:, 0], "q50": q[:, 1], "q90": q[:, 2], "notes": notes})