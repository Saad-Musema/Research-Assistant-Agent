import math
import statistics

from pydantic import BaseModel

from research_agent.crew.base import Budget, structured_call
from research_agent.crew.plan_messages import Direction
from research_agent.experiments.prompts import RESULTS_CRITIC_PROMPT
from research_agent.experiments.spec import (
    ConditionSummary,
    ExperimentSpec,
    ExperimentVerdict,
    RunResultOut,
)
from research_agent.llm.base import LLM, Message
from research_agent.trace.recorder import RunRecorder

CAVEAT = "3 seeds, low statistical power."


class Judgement(BaseModel):
    verdict: ExperimentVerdict
    verdict_text: str
    code_matches_hypothesis: bool


class _JudgeOut(BaseModel):
    verdict: ExperimentVerdict
    verdict_text: str
    code_matches_hypothesis: bool = True


def summarise(results: list[RunResultOut], spec: ExperimentSpec) -> list[ConditionSummary]:
    """Per-condition mean and sample std (ddof=1) of the primary metric over seeds.

    clear = |diff| > 2 * max(std_baseline, std_variant); needs >= 2 values on both sides."""
    metric = spec.primary_metric
    values: dict[str, list[float]] = {c.name: [] for c in spec.conditions}
    for r in results:
        v = getattr(r, metric)
        if r.condition in values and v is not None and math.isfinite(v):
            values[r.condition].append(float(v))
    base_name = next(c.name for c in spec.conditions if c.is_baseline)
    base_vals = values[base_name]
    base_mean = statistics.fmean(base_vals) if base_vals else None
    base_std = statistics.stdev(base_vals) if len(base_vals) > 1 else 0.0
    out: list[ConditionSummary] = []
    for c in spec.conditions:
        vals = values[c.name]
        if not vals:
            continue
        mean = statistics.fmean(vals)
        std = statistics.stdev(vals) if len(vals) > 1 else 0.0
        diff: float | None = None
        clear: bool | None = None
        if not c.is_baseline and base_mean is not None:
            diff = mean - base_mean
            clear = len(vals) > 1 and len(base_vals) > 1 and abs(diff) > 2 * max(base_std, std)
        out.append(
            ConditionSummary(
                name=c.name, mean=mean, std=std, n=len(vals), diff_vs_baseline=diff, clear=clear
            )
        )
    return out


def decide_verdict(summary: list[ConditionSummary], spec: ExperimentSpec) -> ExperimentVerdict:
    """supported: a clear variant moves in expected_direction; refuted: one moves against it;
    inconclusive when none is clear or clear variants disagree."""
    sign = 1 if spec.expected_direction == "higher" else -1
    matches = opposes = 0
    for s in summary:
        if s.clear and s.diff_vs_baseline:
            if s.diff_vs_baseline * sign > 0:
                matches += 1
            else:
                opposes += 1
    if matches and not opposes:
        return "supported"
    if opposes and not matches:
        return "refuted"
    return "inconclusive"


class ResultsCritic:
    def __init__(
        self, llm: LLM, recorder: RunRecorder, budget: Budget, temperature: float = 0.2
    ) -> None:
        self.llm = llm
        self.recorder = recorder
        self.budget = budget
        self.temperature = temperature

    def judge(
        self,
        direction: Direction,
        spec: ExperimentSpec,
        regions: dict[str, str],
        summary: list[ConditionSummary],
    ) -> Judgement:
        verdict = decide_verdict(summary, spec)
        messages = [
            Message(role="system", content=RESULTS_CRITIC_PROMPT),
            Message(
                role="user",
                content=(
                    f"Direction:\nTitle: {direction.title}\nHypothesis: {direction.hypothesis}\n\n"
                    f"Spec:\n{spec.model_dump_json(indent=2)}\n\n"
                    f"Primary metric: {spec.primary_metric} "
                    f"(expected direction: {spec.expected_direction})\n"
                    f"{_table(summary)}\n\nVerdict decided by code: {verdict}\n\n"
                    f"Region model:\n{regions.get('model', '')}\n\n"
                    f"Region train_task:\n{regions.get('train_task', '')}"
                ),
            ),
        ]
        out = structured_call(
            self.llm,
            self.recorder,
            self.budget,
            "results_critic",
            messages,
            _JudgeOut,
            temperature=self.temperature,
        )
        text = out.verdict_text.strip()
        if out.verdict != verdict:
            text = f"{text} (Model suggested {out.verdict}; the numeric rule gives {verdict}.)"
        return Judgement(
            verdict=verdict,
            verdict_text=f"{text} {CAVEAT}".strip(),
            code_matches_hypothesis=out.code_matches_hypothesis,
        )


def _table(summary: list[ConditionSummary]) -> str:
    rows = ["condition | mean | std | n | diff vs baseline | clear"]
    for s in summary:
        diff = "-" if s.diff_vs_baseline is None else f"{s.diff_vs_baseline:+.4f}"
        rows.append(f"{s.name} | {s.mean:.4f} | {s.std:.4f} | {s.n} | {diff} | {s.clear}")
    return "\n".join(rows)
