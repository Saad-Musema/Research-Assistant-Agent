from typing import Any

import pytest

from research_agent.crew.tools import ToolContext
from research_agent.llm.base import ReplayMiss

from .test_novelty import _critic, _direction, _judge, _queries


class _Boom:
    def search(self, *a: Any, **k: Any) -> list[Any]:
        raise RuntimeError("down")


class _NoPapers:
    def search(self, *a: Any, **k: Any) -> list[Any]:
        return []


def test_library_failure_never_yields_novel(tool_ctx: ToolContext) -> None:
    tool_ctx.retriever = _Boom()  # type: ignore[assignment]
    tool_ctx.arxiv = _NoPapers()  # type: ignore[assignment]
    critic, llm, _, _ = _critic([_queries("zzz")], arxiv=True)
    novelty, prior = critic.check(_direction(), tool_ctx)
    assert novelty.verdict == "incremental"
    assert novelty.reason == "not verified: library search failed"
    assert prior == [] and len(llm.calls) == 1


def test_library_failure_with_arxiv_hits_skips_judge(tool_ctx: ToolContext) -> None:
    tool_ctx.retriever = _Boom()  # type: ignore[assignment]
    critic, llm, _, _ = _critic([_queries("replay")], arxiv=True)
    novelty, _ = critic.check(_direction(), tool_ctx)
    assert novelty.reason == "not verified: library search failed"
    assert len(llm.calls) == 1


def test_scope_lists_only_searched_sources(tool_ctx: ToolContext) -> None:
    tool_ctx.arxiv = _Boom()  # type: ignore[assignment]
    critic, _, _, _ = _critic([_queries("hopfield"), _judge()], arxiv=True)
    assert critic.check(_direction(), tool_ctx)[0].scope == "library"


def test_uncited_done_before_is_not_verified(tool_ctx: ToolContext) -> None:
    critic, _, _, _ = _critic(
        [_queries("hopfield"), _judge(verdict="done_before", eids=["E99"])], arxiv=False
    )
    novelty, prior = critic.check(_direction(), tool_ctx)
    assert novelty.verdict == "incremental"
    assert novelty.reason == "not verified: prior work not cited"
    assert novelty.eids == [] and prior == []


def test_incremental_cites_eids_of_kept_prior_work(tool_ctx: ToolContext) -> None:
    prior = [{"eids": ["E1"], "how_it_differs": "good"}]
    critic, _, _, _ = _critic(
        [_queries("hopfield"), _judge(eids=["E99"], prior_work=prior)], arxiv=False
    )
    novelty, kept = critic.check(_direction(), tool_ctx)
    assert novelty.verdict == "incremental" and novelty.reason == "close"
    assert novelty.eids == ["E1"] and len(kept) == 1


def test_replay_miss_propagates(tool_ctx: ToolContext) -> None:
    def miss(_: Any) -> Any:
        raise ReplayMiss("no cached response")

    critic, _, _, _ = _critic([miss], arxiv=False)
    with pytest.raises(ReplayMiss):
        critic.check(_direction(), tool_ctx)
