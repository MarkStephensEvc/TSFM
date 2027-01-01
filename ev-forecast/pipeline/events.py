import os
from datetime import date
from functools import lru_cache
from typing import Optional
import pandas as pd
from pydantic import BaseModel, Field, HttpUrl, model_validator
from langchain.agents import create_agent
from langchain_tavily import TavilySearch
from pipeline.llm import chat_model
from pipeline.features import CFG

RULES = """
    Inclusion policy
    Your job is to find every new event that could change Australian new EV sales, and report each one.

    Report an event only if it is one of these kinds:
    - A policy or tax change, including an incentive, rebate or levy starting, changing or ending.
    - A model launch or the start of deliveries in Australia.
    - A price change on EVs sold in Australia.
    - A supply disruption that affects EVs reaching Australia.
    - A fuel-price shock in Australia.

    Report every event of these kinds that you find, whether it would raise or lower EV sales.
    Search as hard for events that would raise sales as for events that would lower them.
    Never leave an event out because its effect seems small or uncertain; report it and size it with the wording rules.

    Do not report:
    - Events of any other kind, such as general economic news, opinion pieces or forecasts of EV sales.
    - Events announced outside the dates you are given.
    - Events already in the list you are given, even if a new source reports them again.
    - Anything a source doesn't state. If the announcement date or the affected months aren't clear from a source, leave the event out.

    If you find no new events, return an empty list.
    """

LABELS = ("category", "direction", "shape", "size")

class Event(BaseModel):
    """One event that could move Australian new EV sales, in the columns of events.csv."""
    announced: date = Field(description="Date the event was first announced publicly")
    effect_start: str = Field(pattern=r"^\d{4}-\d{2}$", description="First month of the effect, YYYY-MM")
    effect_end: Optional[str] = Field(default=None, pattern=r"^\d{4}-\d{2}$",
                                      description="Last month of the effect, YYYY-MM, or empty if open-ended")
    category: str = Field(description="One of the allowed categories")
    direction: str = Field(description="One of the allowed directions")
    shape: str = Field(description="One of the allowed shapes")
    size: str = Field(description="One of the allowed sizes")
    text: str = Field(description="One or two sentences that follow the wording rules")
    sources: list[HttpUrl] = Field(min_length=1, description="Pages that report the event")

    @model_validator(mode = "after")
    def window_in_order(self):
        if self.effect_end and self.effect_end < self.effect_start:
            raise ValueError("effect_end is before effect_start")
        return self

class Events(BaseModel):
    events: list[Event] = Field(description="New events only, or an empty list if there are none")
        
SYSTEM = f"""You are an expert in the EV market and EV Policy in Australia. You keep a list of events
that could change Australian new EV sales in the coming months:
policy and tax changes, incentives, model launches and price changes, supply problems, fuel prices.
Report only what a source states, with the date it was announced. Never estimate a date or a size
that the rules can't support. Follow these rules:
{RULES}"""

@lru_cache(maxsize=1)
def  get_events_agent():
    search = TavilySearch(max_results=8, topic="news", search_depth="advanced", time_range="month")
    return create_agent(model=chat_model("AGENT_MODEL"), tools=[search],
                        system_prompt=SYSTEM, response_format=Events)

def horizon(month):
    """The window note_at reads, with the evaluated settings: lookback months back to horizon months ahead."""
    return (month - pd.offsets.MonthEnd(CFG["notes"]["lookback"]),   # lookback 0: from the origin itself
            month + pd.offsets.MonthEnd(CFG["horizon"]))

def fetch_events(month, today, existing, feedback="") -> list[Event]:
    lo, hi = horizon(month)
    allowed = {c: sorted(existing[c].dropna().unique()) for c in LABELS}
    ask = (f"Events announced between 1 {month:%B %Y} and {today:%d %B %Y} whose effect falls "
           f"between {lo:%B %Y} and {hi:%B %Y}.\nUse only these values: {allowed}.\n"
           f"Already listed, so don't repeat them: {list(existing['text'].tail(20))}")
    if feedback: 
        ask += f"\nA reviewer rejected parts of your last answer. Fix this:\n{feedback}"
    result = get_events_agent().invoke({"messages": [{"role": "user", "content": ask}]})
    return result["structured_response"].events

def validate_event(ev: Event, existing: pd.DataFrame, month, today) -> list[str]:
    """Code checks, after Pydantic's own. An empty list means OK."""
    problems = []
    first_day = month.replace(day=1)
    if not (first_day <= pd.Timestamp(ev.announced) <= today):
        problems.append(f"announced {ev.announced}, outside {first_day:%d %b} to {today:%d %b %Y}")
    for col in LABELS:
        if getattr(ev, col) not in set(existing[col].dropna()):
            problems.append(f"{col} '{getattr(ev, col)}' isn't used in events.csv")
    lo, hi = horizon(month)
    start = pd.to_datetime(ev.effect_start, format="%Y-%m") + pd.offsets.MonthEnd(0)
    end = pd.to_datetime(ev.effect_end or ev.effect_start, format="%Y-%m") + pd.offsets.MonthEnd(0)        
    if start > hi or end < lo:    
        problems.append("effect falls outside the horizon")
    same = (existing["effect_start"] == ev.effect_start) & (existing["category"] == ev.category)
    if ev.text in set(existing["text"]) or same.any():
        problems.append("duplicates an existing row")
    return problems

def to_rows(events: list[Event], existing: pd.DataFrame, run_id: str) -> pd.DataFrame:
    """Approved events as rows of events.csv, in its formats, marked for your review."""
    priority = existing.groupby("size")["priority"].first()      # priority follows size
    return pd.DataFrame([{
        "announced": f"{ev.announced:%d/%m/%Y}", "effect_start": ev.effect_start,
        "effect_end": ev.effect_end, **{c: getattr(ev, c) for c in LABELS},
        "priority": priority[ev.size], "text": ev.text,
        "note": f"agent {run_id}, review: " + " ".join(map(str, ev.sources)),
    } for ev in events])