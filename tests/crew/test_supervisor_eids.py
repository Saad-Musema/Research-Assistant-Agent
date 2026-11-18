import json

from research_agent.config import Settings
from research_agent.crew.tools import ToolContext
from research_agent.llm.fake import fake_text
from tests.crew.test_supervisor import gather, plan, run_crew, verdict


def test_crew_survives_malformed_claim_eids(tool_ctx: ToolContext, tmp_settings: Settings) -> None:
    messy = fake_text(
        json.dumps(
            {
                "answer_markdown": "Hopfield networks store patterns [E1].",
                "claims": [{"text": "They store patterns.", "eids": ["[E1]", "e1", "2", "junk"]}],
            }
        )
    )
    brief, _, _ = run_crew([plan(), *gather(), messy, verdict(True)], tool_ctx, tmp_settings)
    assert brief.status == "supported"
    assert [c.eid for c in brief.citations] == ["E1"]
