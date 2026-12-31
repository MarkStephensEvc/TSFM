import os
from datetime import date
from functools import lru_cache
from typing import Optional
import pandas as pd
from pydantic import BaseModel, Field, HttpUrl, model_validator
from langchain.agents import create_agent
from langchain_tavily import TavilySearch
from pipeline.llm import chat_model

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
    """One event that could move Australian new EV sales, in the columns of events_v2.csv."""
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