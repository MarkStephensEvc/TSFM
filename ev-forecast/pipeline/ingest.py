import os
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo
from functools import lru_cache
import pandas as pd
from pydantic import BaseModel, Field, HttpUrl, model_validator
from langchain.agents import create_agent
from langchain_tavily import TavilySearch
from pipeline.llm import chat_model

class MonthlySales(BaseModel):
    """Australian new vehicle sales for one month, as obserbed or determined
    from published figures."""
    month:date = Field(description = "Last day of the month the figures are for, e.g. 2026-12-31")
    ev_sales: int = Field(ge=0, description = "New EV sales, including battery electric vehicle (BEV) and plug-in hybrid electric vehicle (PHEV) combined, for all of Australia")
    tesla_sales: int = Field(ge=0, description=" Tesla new vehicle sales")
    byd_sales: int = Field(ge=0, description="BYD new vehicle sales")
    total_sales: int = Field(ge=0, description="All new vehicle sales")
    heavy_vehicle_sales: int = Field(ge=0, description=" New heavy commercial vehicle sales")
    sources: list[HttpUrl] = Field(description="Pages the figures were read from, at least two")
    notes: str = Field(default="", description="Anything uncertain, e.g. sources that disagree")
    
    @model_validator(mode="after") 
    def figures_are_consistent(self):
        today = datetime.now(ZoneInfo("Australia/Sydney")).date()       # Sydney, like run.py
        last_month = (today.replace(day=1) - timedelta(days=1)).replace(day=1)
        if self.month != last_month:                                   # always: the run is for last month only
            raise ValueError(f"figures are for {self.month:%B %Y}, expected {last_month:%B %Y}")
        if len(self.sources) < 2:
            raise ValueError("need at least two sources")
        if self.ev_sales > self.total_sales:
            raise ValueError("EV sales exceed all sales")
        if (self.tesla_sales + self.byd_sales) > self.ev_sales:   
            raise ValueError("Tesla + BYD exceed EV sales")
        return self

SYSTEM_PROMPT = """
You are an expert in EV sales in Australia. You task is to collect
Australia's official new vehicle sales figures for one month.
Find the monthly industry media reports on VFACTS and the Electric 
Vehicle Council's report (from sources such as https://www.carexpert.com.au,
https://thedriven.io/ and other reputable sources). Report on numbers stated in a 
source: never estimate, but only infer total EV sales from the addition of BEV sales 
and PHEV sales if needed. Use at least two independent sources and note any disagreement."""

@lru_cache(maxsize = 1)
def get_agent():
    """Built on first use, so tests can import this module without API keys."""
    search = TavilySearch(
        max_results = 8,
        topic="news",
        search_depth="advanced",
        time_range="month", 
        include_domains=["fcai.com.au",  "carexpert.com.au",
                         "thedriven.io", "drive.com.au"]
    )
    return create_agent(
        model = chat_model("AGENT_MODEL"),
        tools=[search],
        system_prompt=SYSTEM_PROMPT,
        response_format=MonthlySales  
    )

def fetch_month(month: pd.Timestamp, feedback: str = "") -> MonthlySales:
    ask = f"Australian new vehicle sales for {month:%B %Y}: EV total, Tesla, BYD, heavy commercial vehicles and all vehicles."
    if feedback:   #from evaluation agent
        ask += f"\nA reviewer rejected your last answer. Fix the answer based on the feedback:\n{feedback}"
    result = get_agent().invoke({"message":[{'role':'user',
                                             'content':ask}]})
    return result["structured_response"]

def validate(rec: MonthlySales, hist:pd.DataFrame, expected: pd.Timestamp) -> list[str]:
    """Checks against history, after Pydantic's own checks. An empty list means OK."""
    problems=[]
    if pd.Timestamp(rec.month) != expected:
        problems.append(f'agent returned {rec.month}, expected {expected: %b %Y}')
    # Add other validatyion rules as edge cases appear
    return problems
