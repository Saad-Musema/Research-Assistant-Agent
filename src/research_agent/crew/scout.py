from research_agent.crew.base import Budget, ToolAgent
from research_agent.crew.prompts import SCOUT_PROMPT
from research_agent.crew.tools import ToolRegistry
from research_agent.llm.base import LLM
from research_agent.trace.recorder import RunRecorder


def make_scout(
    llm: LLM,
    registry: ToolRegistry,
    recorder: RunRecorder,
    budget: Budget,
    max_steps: int = 6,
    temperature: float = 0.2,
) -> ToolAgent:
    return ToolAgent(
        "scout",
        SCOUT_PROMPT,
        ["search_arxiv", "ingest_arxiv", "search_library"],
        llm,
        registry,
        recorder,
        budget,
        max_steps,
        temperature,
    )
