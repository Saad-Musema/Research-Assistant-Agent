import json
from dataclasses import dataclass

from pydantic import BaseModel

from research_agent.crew.messages import AgentResult, AgentTask
from research_agent.crew.prompts import JSON_ACTION_INSTRUCTIONS
from research_agent.crew.tools import ToolContext, ToolOutcome, ToolRegistry
from research_agent.llm.base import LLM, LLMResponse, Message, ToolCall, ToolsUnsupported
from research_agent.llm.structured import chat_structured, extract_json, parse_json_action
from research_agent.trace.recorder import RunRecorder
from research_agent.types import Usage


class BudgetExceeded(Exception):
    pass


@dataclass
class Budget:
    max_llm_calls: int
    max_tool_steps: int
    llm_calls: int = 0
    tool_steps: int = 0

    def charge_llm(self) -> None:
        if self.llm_calls >= self.max_llm_calls:
            raise BudgetExceeded(f"llm call budget of {self.max_llm_calls} exhausted")
        self.llm_calls += 1

    def charge_tool(self) -> None:
        if self.tool_steps >= self.max_tool_steps:
            raise BudgetExceeded(f"tool step budget of {self.max_tool_steps} exhausted")
        self.tool_steps += 1


def structured_call[T: BaseModel](
    llm: LLM,
    recorder: RunRecorder,
    budget: Budget,
    agent: str,
    messages: list[Message],
    schema: type[T],
    allow_overrun: bool = False,
) -> T:
    """One budgeted structured LLM call; a repair attempt is charged as a further call."""
    try:
        budget.charge_llm()
    except BudgetExceeded:
        if not allow_overrun:
            raise
    seen = 0
    total = Usage()

    def on_response(resp: LLMResponse) -> None:
        nonlocal seen, total
        seen += 1
        if seen > 1:
            try:
                budget.charge_llm()
            except BudgetExceeded:
                if not allow_overrun:
                    raise
        total = Usage(
            input_tokens=total.input_tokens + resp.usage.input_tokens,
            output_tokens=total.output_tokens + resp.usage.output_tokens,
        )

    with recorder.span("llm", agent, messages) as handle:
        try:
            out = chat_structured(llm, messages, schema, on_response=on_response)
        finally:
            handle.usage = total
        handle.output = out.model_dump(mode="json")
    return out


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
    ) -> None:
        self.name = name
        self.system_prompt = system_prompt
        self.tool_names = tool_names
        self.llm = llm
        self.registry = registry
        self.recorder = recorder
        self.budget = budget
        self.max_steps = max_steps

    def run(self, task: AgentTask, ctx: ToolContext) -> AgentResult:
        messages = [
            Message(role="system", content=self.system_prompt),
            Message(role="user", content=task.instruction),
        ]
        eids: list[str] = []
        json_mode = False
        summary = f"stopped: reached max_steps={self.max_steps}"
        try:
            for _ in range(self.max_steps):
                try:
                    resp = self._chat(messages, use_tools=not json_mode)
                except ToolsUnsupported:
                    json_mode = True
                    messages[0] = Message(role="system", content=self._json_system_prompt())
                    resp = self._chat(messages, use_tools=False)

                calls = self._parse_calls(resp, json_mode)
                if not calls:
                    summary = _json_final(resp.text) if json_mode else resp.text
                    break
                messages.append(Message(role="assistant", content=resp.text, tool_calls=calls))
                for call in calls:
                    outcome = self._call_tool(call, ctx)
                    eids.extend(e for e in outcome.new_eids if e not in eids)
                    messages.append(self._observation(call, outcome, json_mode))
        except BudgetExceeded as e:
            summary = f"stopped: {e}"
        return AgentResult(
            task_id=task.task_id, agent=self.name, summary=summary, evidence_ids=eids, ok=True
        )

    def _chat(self, messages: list[Message], use_tools: bool) -> LLMResponse:
        self.budget.charge_llm()
        specs = self.registry.specs(self.tool_names) if use_tools else None
        with self.recorder.span("llm", self.name, messages) as handle:
            resp = self.llm.chat(messages, tools=specs)
            handle.output = resp.model_dump(mode="json")
            handle.usage = resp.usage
        return resp

    def _call_tool(self, call: ToolCall, ctx: ToolContext) -> ToolOutcome:
        self.budget.charge_tool()
        with self.recorder.span(
            "tool", self.name, {"name": call.name, "arguments": call.arguments}
        ) as handle:
            outcome = self.registry.call(call, ctx)
            handle.output = outcome.text
        return outcome

    @staticmethod
    def _parse_calls(resp: LLMResponse, json_mode: bool) -> list[ToolCall]:
        if not json_mode:
            return resp.tool_calls
        action = parse_json_action(resp.text)
        return [action] if action else []

    @staticmethod
    def _observation(call: ToolCall, outcome: ToolOutcome, json_mode: bool) -> Message:
        if json_mode:
            return Message(role="user", content=f"Result of {call.name}:\n{outcome.text}")
        return Message(role="tool", content=outcome.text, tool_call_id=call.id)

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
