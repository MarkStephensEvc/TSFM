import os
from functools import lru_cache
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain_tavily import TavilyExtract
from pipeline.llm import chat_model
from pipeline.events import RULES

class ItemVerdict(BaseModel):
    index: int = Field(description="The item's number in the list you were given, from 0")
    approved: bool
    problem: str = Field(default="", description="What's wrong, if not approved")

class Review(BaseModel):
    items: list[ItemVerdict] = Field(description="One verdict for every item in the list")
    feedback: str = Field(description="For the agent that collected the data: exactly what to fix, "
                                      "re-check or find. Empty if everything is approved")

SYSTEM = f"""You are an Evaluator Agent. You review data that another agent collected from the web. You didn't collect it,
and you don't trust it.
For each item, open every source with the extract tool and check that each number and date is stated there.
Reject an item that its sources don't support, even if it seems plausible. Never correct an item yourself:
say in feedback what the collecting agent must fix or find, specifically.
Give one verdict for every item, using its number in the list.
For events, also apply these rules:
{RULES}"""

@lru_cache(maxsize=1)
def get_evaluator():
    return create_agent(
        model=chat_model("EVAL_MODEL" if os.environ.get("EVAL_MODEL") else "AGENT_MODEL"),   # a different model catches different mistakes
        tools=[TavilyExtract()],
        system_prompt=SYSTEM,
        response_format=Review,
    )

def review(items: list[BaseModel], what: str) -> Review:
    """One evaluator call on a numbered list of items."""
    listing = "\n".join(f"[{n}] {it.model_dump_json()}" for n, it in enumerate(items))
    ask = f"Review these {what}:\n{listing}"
    return get_evaluator().invoke({"messages": [{"role": "user", "content": ask}]})["structured_response"]

def collect(fetch, check, what, rounds=3):
    """Collect, check in code, review, and retry with feedback, for up to `rounds` rounds.
    An approved item is kept and never reviewed again. Returns (approved items,
    [(item, problems)] still rejected in the last round, one log row per round)."""
    kept, feedback, log = {}, "", []                              # kept: approved items, by their JSON
    for r in range(1, rounds + 1):
        items = [it for it in fetch(feedback) if it.model_dump_json() not in kept]  # 1-2. collect, drop approved
        problems = [check(it) for it in items]                    # 3. code checks: free and certain
        to_review = [i for i, p in enumerate(problems) if not p]
        verdict = Review(items=[], feedback="")
        if to_review:                                             # 4. the evaluator sees only what passed
            verdict = review([items[i] for i in to_review], what)
            said = {v.index: v for v in verdict.items}            # its numbers count its own list, from 0
            for n, i in enumerate(to_review):
                v = said.get(n)
                if v is None:
                    problems[i] = ["the evaluator gave no verdict"]       # silence is not approval
                elif not v.approved:
                    problems[i] = [v.problem or "rejected by the evaluator"]
        kept.update({it.model_dump_json(): it for it, p in zip(items, problems) if not p})
        rejected = [(it, p) for it, p in zip(items, problems) if p]
        log.append({"round": r, "what": what, "items": len(items), "rejected": len(rejected),
                    "feedback": verdict.feedback})
        if not rejected:
            break
        feedback = "\n".join(                                     # 5. what to fix, and what not to resend
            [f"Rejected, fix or drop: {it.model_dump_json()}: {'; '.join(p)}" for it, p in rejected]
            + [f"Approved, don't return again: {k}" for k in kept]
            + [verdict.feedback])
    return list(kept.values()), rejected, log