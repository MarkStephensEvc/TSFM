import pandas as pd
import numpy as np
import json
import re

CFG = json.load(open("model_config.json"))
PROFILE_START, DATA_START = CFG["profile_start"], CFG["data_start"]
CONTEXT_START = CFG["context_start"] 
MIN_QUARTERS, LAG_QUARTERS = CFG["min_quarters"], CFG["lag_quarters"]
PROFILE_HALFLIFE = CFG["profile_halflife"]

def _quarter_shares(df, oem, start):
    """One row per quarter from `start`, one column per month position (1, 2, 3): that month's
    share of the quarter's deliveries. Incomplete quarters are NaN so they never count."""
    d = df.loc[df["timestamp"] >= pd.Timestamp(start), ["timestamp", oem]].copy()
    d["quarter"] = d["timestamp"].dt.to_period("Q")
    d["pos"] = (d["timestamp"].dt.month - 1) % 3 + 1
    d["share"] = d[oem] / d.groupby("quarter")[oem].transform("sum")
    d.loc[d.groupby("quarter")[oem].transform("count") < 3, "share"] = np.nan  # also drops a quarter cut by `start`
    return d.pivot(index="quarter", columns="pos", values="share").sort_index()


def _expanding(wide, min_quarters, halflife=None):
    """Exponentially weighted mean of past quarters: recent quarters count more.
    NaN (incomplete) quarters are skipped; the three positions add up to 1."""
    halflife = PROFILE_HALFLIFE if halflife is None else halflife
    m = wide.ewm(halflife=halflife, min_periods=min_quarters, ignore_na=True).mean()
    return m.div(m.sum(axis=1), axis=0)                    # the three positions add up to 1


def estimate_oem_profile(df: pd.DataFrame, oem: str, start = PROFILE_START,
                         min_quarters: int = MIN_QUARTERS, lag_quarters = LAG_QUARTERS) -> pd.Series:
    """Month t gets the expanding-mean share of its position in the quarter, from quarters
    at least `lag_quarters` before t's own quarter. Months with no profile yet get 1/3."""
    known = _expanding(_quarter_shares(df, oem, start), min_quarters)
    all_q = pd.period_range(known.index.min(), df["timestamp"].max().to_period("Q"), freq="Q")
    known = known.reindex(all_q).shift(lag_quarters)
    
    q = df["timestamp"].dt.to_period("Q")
    pos = (df["timestamp"].dt.month - 1) % 3 + 1
    lookup = known.stack(future_stack=True)
    vals = [lookup.get((qq, p), np.nan) for qq, p in zip(q, pos)]
    return pd.Series(vals, index=df.index, name=f"{oem}_cycle").fillna(1 / 3)


def oem_profile_at_origin(df: pd.DataFrame, oem: str, origin, start=PROFILE_START, min_quarters=MIN_QUARTERS) -> dict:
    """Profile known at a forecast origin, for the months after it: {1: share, 2: share, 3: share},
    from complete quarters between `start` and the origin. Held flat over the horizon."""
    hist = df[df["timestamp"] <= origin]
    m = _expanding(_quarter_shares(hist, oem, start), min_quarters).dropna()
    return m.iloc[-1].to_dict() if len(m) else {1: 1 / 3, 2: 1 / 3, 3: 1 / 3}

def month_position(ts: pd.Series) -> pd.Series:
    return (ts.dt.month - 1) % 3 + 1          # 1 = Jan/Apr/Jul/Oct, 3 = Mar/Jun/Sep/Dec

def add_calendar_covariates(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    m = out["timestamp"].dt.month
    # End of financial year: orders build in May, deliveries peak in June.
    out["eofy"] = m.map({6: 1.0}).fillna(0.0)
    # Calendar-year clearance in December, holiday lull in January.
    out["december"] = (m == 12).astype(float)
    out["january"] = (m == 1).astype(float)
    return out

def add_oem_cycles(context_df: pd.DataFrame, sales_df: pd.DataFrame, oems, start=PROFILE_START) -> pd.DataFrame:
    """History rows: each month gets its OEM profile as known at that month (point in time)."""
    out = context_df.copy()
    for oem in oems:
        prof = estimate_oem_profile(sales_df, oem, start=start)
        cycle = pd.Series(prof.values, index=sales_df["timestamp"].values)
        out[f"{oem}_cycle"] = out["timestamp"].map(cycle).astype(float)   # matched by date, not row order
    return out

def make_future_df(context_df: pd.DataFrame, sales_df: pd.DataFrame, oems, horizon: int = HORIZON,
                   start=PROFILE_START, min_quarters=MIN_QUARTERS) -> pd.DataFrame:
    """Future rows (no target) with the same covariates. The OEM profile is the one known at the
    origin (the last context month), held flat over the horizon."""
    origin = context_df["timestamp"].max()
    rows = [pd.DataFrame({"item_id": item_id,
                          "timestamp": pd.date_range(origin + pd.offsets.MonthEnd(1), periods=horizon, freq="ME")})
            for item_id in context_df["item_id"].unique()]
    fut = add_calendar_covariates(pd.concat(rows, ignore_index=True))
    pos = month_position(fut["timestamp"])
    for oem in oems:
        prof = oem_profile_at_origin(sales_df, oem, origin, start=start, min_quarters=min_quarters)
        fut[f"{oem}_cycle"] = pos.map(prof).astype(float)
    return fut

def martketshare(df: pd.DataFrame) -> pd.DataFrame:
    """Produces the marketshare feature"""
    out = df.copy()
    out["ev_marketshare"] = (out['ev']/out['total_cars']).astype(float)
    return out

def build_target_covariates_at(df: pd.DataFrame, origin, horizon,oems=("tesla", "byd"), start=PROFILE_START):
    """Context and future frames for one forecast origin, using only data up to the origin."""
    hist = df[(df["timestamp"] <= origin) & (df["timestamp"] >= start)]
    context_df = add_oem_cycles(add_calendar_covariates(hist.drop(columns=list(oems))), hist, oems, start)
    #context_df = martketshare(context_df)
    context_df = context_df[context_df["timestamp"] >= CONTEXT_START]
    future_df = make_future_df(context_df, hist, oems, horizon, start)
    
    return context_df, future_df

def covariates_at(origin, n_future, data = None):
    """Covariates for one origin, from data up to the origin only"""
    d = df if data is None else data
    context_df, future_df = build_target_covariates_at(d, origin, horizon = HORIZON )
    #total cars feature, smoothed average over previous 2 years
    totalcars = context_df.set_index("timestamp")["total_cars"]
    months = future_df["timestamp"]
    last_year = totalcars.reindex(months - pd.offsets.MonthEnd(12)).values
    two_years = totalcars.reindex(months - pd.offsets.MonthEnd(24)).values
    future_df = future_df.assign(total_cars = np.nanmean([last_year,two_years],axis=0))
    x_history = context_df.set_index("timestamp")[EXOG_COLS].asfreq("ME")
    x_future = future_df.set_index("timestamp")[EXOG_COLS].asfreq("ME").iloc[:n_future]
    return x_history, x_future

def load_events(df):
    """events.csv as note_at reads it, parsed exactly as in Part 8."""
    df = df.copy()
    df["announced"] = pd.to_datetime(df["announced"], format="%d/%m/%Y")
    for col in ("effect_start", "effect_end"):
        df[col] = pd.to_datetime(df[col], format="%Y-%m") + pd.offsets.MonthEnd(0)
    df["priority"] = pd.to_numeric(df["priority"])
    return df

def note_at(origin, events, horizon, lookback = 0, max_events=4):
    """Events known by the origin whose effect overlaps [origin - lookback, origin + horizon]."""
    lo = origin - pd.offsets.MonthEnd(lookback)
    hi = origin + pd.offsets.MonthEnd(horizon)
    # Open-ended events (no effect_end) drop out of the note six months after they start
    end = events["effect_end"].fillna(events["effect_start"])
    known = events["announced"] <= origin
    overlaps = (events["effect_start"] <= hi) & (end >= lo)
    pick = events[known & overlaps]
    pick = pick.sort_values(["priority","announced"], ascending = [True, False])
    sentences = []
    for text in pick['text'].head(max_events):
        sentences += [s for s in re.split(r"(?<=\.)\s+", text) if s not in sentences]
    return " ".join(sentences)


