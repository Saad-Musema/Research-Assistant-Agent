import json
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from research_agent.crew.messages import AgentResult, AgentTask
from research_agent.crew.prompts import JSON_ACTION_INSTRUCTIONS
from research_agent.crew.tools import ToolContext, ToolOutcome, ToolRegistry
from research_agent.llm.base import (
    LLM,
    LLMError,
    LLMResponse,
    Message,
    ReplayMiss,
    ToolCall,
    ToolsUnsupported,
    ToolSpec,
)
from research_agent.llm.structured import chat_structured, extract_json, parse_json_action
from research_agent.trace.recorder import RunRecorder


TOOL_OUTPUT_MAX_CHARS = 6000


class BudgetExceeded(Exception):
    pass


@dataclass
class Budget:
    max_llm_calls: int
    max_tool_steps: int
    llm_calls: int = 0
    tool_steps: int = 0
    tools_supported: bool = True

    def charge_llm(self, overrun: bool = False) -> None:
        """Count one call; raises at the limit unless `overrun` allows going past it."""
        if self.llm_calls >= self.max_llm_calls and not overrun:
            raise BudgetExceeded(f"llm call budget of {self.max_llm_calls} exhausted")
        self.llm_calls += 1

    def charge_tool(self) -> None:
        if self.tool_steps >= self.max_tool_steps:
            raise BudgetExceeded(f"tool step budget of {self.max_tool_steps} exhausted")
        self.tool_steps += 1

    def exhausted(self) -> bool:
        return self.llm_calls >= self.max_llm_calls or self.tool_steps >= self.max_tool_steps


class MeteredLLM:
    """Charges the budget before each call and records one `llm` step per call."""

    def __init__(
        self,
        llm: LLM,
        recorder: RunRecorder,
        budget: Budget,
        agent: str,
        overrun: bool = False,
    ) -> None:
        self.llm = llm
        self.recorder = recorder
        self.budget = budget
        self.agent = agent
        self.overrun = overrun
        self.model = llm.model

    def chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        self.budget.charge_llm(self.overrun)
        with self.recorder.span("llm", self.agent, messages) as handle:
            resp = self.llm.chat(
                messages, tools=tools, json_schema=json_schema, temperature=temperature
            )
            handle.output = resp.model_dump(mode="json")
            handle.usage = resp.usage
        return resp


def structured_call[T: BaseModel](
    llm: LLM,
    recorder: RunRecorder,
    budget: Budget,
    agent: str,
    messages: list[Message],
    schema: type[T],
    allow_overrun: bool = False,
    temperature: float = 0.2,
) -> T:
    """One structured LLM call; a repair attempt is a further charged, recorded call."""
    metered = MeteredLLM(llm, recorder, budget, agent, allow_overrun)
    return chat_structured(metered, messages, schema, temperature)


class ToolAgent:
    """An LLM that calls tools in a loop until it answers in plain text."""

    def __init__(
        self,
        name: str,
        system_prompt: str,
        tool_names: list[str],
        llm: LLM,
        registry: ToolRegistry,
        recorder: RunRecorder,
        budget: Budget,
        max_steps: int = 6,
        temperature: float = 0.2,
    ) -> None:
        self.name = name
        self.system_prompt = system_prompt
        self.tool_names = tool_names
        self.registry = registry
        self.recorder = recorder
        self.budget = budget
        self.max_steps = max_steps
        self.temperature = temperature
        self._llm = MeteredLLM(llm, recorder, budget, name)

    def run(self, task: AgentTask, ctx: ToolContext) -> AgentResult:
        json_mode = not self.budget.tools_supported
        messages = [
            Message(
                role="system",
                content=self._json_system_prompt() if json_mode else self.system_prompt,
            ),
            Message(role="user", content=task.instruction),
        ]
        eids: list[str] = []
        summary = f"stopped: reached max_steps={self.max_steps}"
        error: str | None = None
        n_calls = 0
        try:
            for _ in range(self.max_steps):
                try:
                    resp = self._chat(messages, use_tools=not json_mode)
                except ToolsUnsupported:
                    json_mode = True
                    self.budget.tools_supported = False
                    messages[0] = Message(role="system", content=self._json_system_prompt())
                    resp = self._chat(messages, use_tools=False)

                calls = self._parse_calls(resp, json_mode, n_calls)
                if not calls:
                    final = _json_final(resp.text) if json_mode else resp.text
                    summary = final or "(no summary)"
                    break
                if json_mode:
                    messages.append(Message(role="assistant", content=resp.text))
                else:
                    messages.append(
                        Message(role="assistant", content=resp.text, tool_calls=calls)
                    )
                for call in calls:
                    n_calls += 1
                    outcome = self._call_tool(call, ctx)
                    eids.extend(e for e in outcome.new_eids if e not in eids)
                    messages.append(self._observation(call, outcome, json_mode))
        except BudgetExceeded as e:
            summary = f"stopped: {e}"
        except ReplayMiss:
            raise
        except LLMError as e:
            error = f"{type(e).__name__}: {e}"
            summary = f"stopped: {error}"
        return AgentResult(
            task_id=task.task_id,
            agent=self.name,
            summary=summary,
            evidence_ids=eids,
            ok=error is None,
            error=error,
        )

    def _chat(self, messages: list[Message], use_tools: bool) -> LLMResponse:
        specs = self.registry.specs(self.tool_names) if use_tools else None
        return self._llm.chat(messages, tools=specs, temperature=self.temperature)

    def _call_tool(self, call: ToolCall, ctx: ToolContext) -> ToolOutcome:
        self.budget.charge_tool()
        with self.recorder.span(
            "tool", self.name, {"name": call.name, "arguments": call.arguments}
        ) as handle:
            outcome = self.registry.call(call, ctx)
            handle.output = outcome.text
        return outcome

    @staticmethod
    def _parse_calls(resp: LLMResponse, json_mode: bool, n_prior: int) -> list[ToolCall]:
        if not json_mode:
            return resp.tool_calls
        action = parse_json_action(resp.text, n_prior_calls=n_prior)
        return [action] if action else []

    @staticmethod
    def _observation(call: ToolCall, outcome: ToolOutcome, json_mode: bool) -> Message:
        text = outcome.text
        if len(text) > TOOL_OUTPUT_MAX_CHARS:
            text = text[:TOOL_OUTPUT_MAX_CHARS] + "\n[output truncated]"
        if json_mode:
            return Message(role="user", content=f"Observation ({call.name}):\n{text}")
        return Message(role="tool", content=text, tool_call_id=call.id)

    def _json_system_prompt(self) -> str:
        lines = [
            f"{s.name}: {s.description}; args {json.dumps(s.parameters)}"
            for s in self.registry.specs(self.tool_names)
        ]
        return self.system_prompt + "\n" + JSON_ACTION_INSTRUCTIONS.format(tools="\n".join(lines))


def _json_final(text: str) -> str:
    obj = extract_json(text)
    if obj is not None and "final" in obj:
        return str(obj["final"])
    return text
