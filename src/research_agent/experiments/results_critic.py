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
# a deterministic learner has zero std, so any difference would otherwise count as clear
MIN_EFFECT = 0.005
PLASTICITY_TOLERANCE = 0.05
PLASTICITY_NOTE = "variant traded plasticity for retention"


class Judgement(BaseModel):
    verdict: ExperimentVerdict
    verdict_text: str
    code_matches_hypothesis: bool
    spec_matches_hypothesis: bool


class _JudgeOut(BaseModel):
    verdict: ExperimentVerdict
    verdict_text: str
    # required: a reply that omits either check must not pass as a positive one
    code_matches_hypothesis: bool
    spec_matches_hypothesis: bool


def _finite(v: float | None) -> bool:
    return v is not None and math.isfinite(v)


def _mean(vals: list[float]) -> float | None:
    return statistics.fmean(vals) if vals else None


def _learning_acc(r: RunResultOut) -> float | None:
    diag = [row[i] for i, row in enumerate(r.acc_matrix) if i < len(row)]
    if not diag or not all(_finite(v) for v in diag):
        return None
    return statistics.fmean(v for v in diag if v is not None)


def summarise(results: list[RunResultOut], spec: ExperimentSpec) -> list[ConditionSummary]:
    """Per-condition mean and sample std (ddof=1) of the primary metric over seeds.

    clear = |diff| > max(2 * max(std_baseline, std_variant), MIN_EFFECT); needs >= 2 values on
    both sides. For bwt and forgetting a variant is also not clear when its ACC or its mean
    learning accuracy (mean of R[i][i]) falls more than PLASTICITY_TOLERANCE below the
    baseline's: low forgetting from a learner that stopped learning is intransigence, not
    retention (Chaudhry et al. 2018, arXiv:1801.10112)."""
    metric = spec.primary_metric
    names = {c.name for c in spec.conditions}
    values: dict[str, list[float]] = {n: [] for n in names}
    accs: dict[str, list[float]] = {n: [] for n in names}
    learning: dict[str, list[float]] = {n: [] for n in names}
    for r in results:
        if r.condition not in names:
            continue
        v = getattr(r, metric)
        if _finite(v):
            values[r.condition].append(float(v))
        if _finite(r.acc):
            accs[r.condition].append(float(r.acc))  # type: ignore[arg-type]
        la = _learning_acc(r)
        if la is not None:
            learning[r.condition].append(la)
    base_name = next(c.name for c in spec.conditions if c.is_baseline)
    base_vals = values[base_name]
    base_mean = _mean(base_vals)
    base_std = statistics.stdev(base_vals) if len(base_vals) > 1 else 0.0
    base_acc, base_learning = _mean(accs[base_name]), _mean(learning[base_name])
    out: list[ConditionSummary] = []
    for c in spec.conditions:
        vals = values[c.name]
        if not vals:
            continue
        mean = statistics.fmean(vals)
        std = statistics.stdev(vals) if len(vals) > 1 else 0.0
        acc, learn = _mean(accs[c.name]), _mean(learning[c.name])
        diff: float | None = None
        clear: bool | None = None
        note: str | None = None
        if not c.is_baseline and base_mean is not None:
            diff = mean - base_mean
            noise = max(2 * max(base_std, std), MIN_EFFECT)
            clear = len(vals) > 1 and len(base_vals) > 1 and abs(diff) > noise
            if clear and metric in ("bwt", "forgetting") and not _plastic(
                acc, learn, base_acc, base_learning
            ):
                clear = False
                note = PLASTICITY_NOTE
        out.append(
            ConditionSummary(
                name=c.name, mean=mean, std=std, n=len(vals), diff_vs_baseline=diff, clear=clear,
                acc_mean=acc, learning_acc_mean=learn, note=note,
            )
        )  # fmt: skip
    return out


def _plastic(
    acc: float | None, learn: float | None, base_acc: float | None, base_learn: float | None
) -> bool:
    if acc is None or learn is None or base_acc is None or base_learn is None:
        return False
    return acc >= base_acc - PLASTICITY_TOLERANCE and learn >= base_learn - PLASTICITY_TOLERANCE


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
        notes = notes_text(summary)
        if notes:
            text = f"{text} {notes}"
        return Judgement(
            verdict=verdict,
            verdict_text=f"{text} {CAVEAT}".strip(),
            code_matches_hypothesis=out.code_matches_hypothesis,
            spec_matches_hypothesis=out.spec_matches_hypothesis,
        )


def notes_text(summary: list[ConditionSummary]) -> str:
    """One sentence per condition the numeric rule set aside, for the verdict text."""
    return " ".join(f"{s.name}: {s.note}." for s in summary if s.note)


def fmt(v: float | None) -> str:
    return "-" if v is None else f"{v:.4f}"


def _table(summary: list[ConditionSummary]) -> str:
    rows = ["condition | mean | std | n | diff vs baseline | clear | ACC | learning acc | note"]
    for s in summary:
        diff = "-" if s.diff_vs_baseline is None else f"{s.diff_vs_baseline:+.4f}"
        rows.append(
            f"{s.name} | {s.mean:.4f} | {s.std:.4f} | {s.n} | {diff} | {s.clear} | "
            f"{fmt(s.acc_mean)} | {fmt(s.learning_acc_mean)} | {s.note or '-'}"
        )
    return "\n".join(rows)
