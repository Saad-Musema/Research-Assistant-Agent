import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, field_validator

from research_agent.crew.base import Budget, structured_call
from research_agent.crew.plan_messages import Direction
from research_agent.experiments.prompts import (
    CHEATSHEET_SLOT,
    CHEATSHEETS,
    EXPERIMENTER_CODE_PROMPT,
    EXPERIMENTER_FIX_PROMPT,
    EXPERIMENTER_SPEC_PROMPT,
)
from research_agent.experiments.spec import ExperimentSpec
from research_agent.experiments.splice import SpliceError, splice
from research_agent.experiments.static_check import static_check
from research_agent.llm.base import LLM, Message
from research_agent.trace.recorder import RunRecorder

MAX_EXPERIMENT_S = 15 * 60
TRACEBACK_CHARS = 4000
_HARNESS_REL = Path("experiments_harness") / "src"


def harness_src_dir() -> Path:
    """The repo's harness source: next to this module in a source tree, else under the cwd."""
    # An installed (non-editable) package lives in site-packages, away from the repo.
    for root in (Path(__file__).resolve().parents[3], Path.cwd()):
        if (root / _HARNESS_REL / "experiments_harness").is_dir():
            return (root / _HARNESS_REL).resolve()
    raise FileNotFoundError(f"{_HARNESS_REL} not found; run from the project folder")


_FENCE = re.compile(r"^```[a-zA-Z]*\n(.*?)\n?```\s*$", re.DOTALL)


def load_skeleton(backend: Literal["fabricpc", "torch"]) -> str:
    path = harness_src_dir() / "experiments_harness" / "skeletons" / f"{backend}_skeleton.py"
    return path.read_text(encoding="utf-8")


class RegionsOut(BaseModel):
    model: str
    train_task: str

    @field_validator("model", "train_task")
    @classmethod
    def _strip_fence(cls, v: str) -> str:
        m = _FENCE.match(v.strip())
        return m.group(1) if m else v


def prepare_learner(spec: ExperimentSpec, regions: dict[str, str]) -> tuple[str, list[str]]:
    """Splice regions into the backend skeleton and statically check them.

    Returns (source, problems); source is empty when the splice itself fails."""
    missing = [k for k in ("model", "train_task") if not regions.get(k, "").strip()]
    if missing:
        return "", [f"region(s) missing or empty: {', '.join(missing)}"]
    try:
        source = splice(
            load_skeleton(spec.backend),
            {"model": regions["model"], "train_task": regions["train_task"]},
        )
    except SpliceError as e:
        return "", [str(e)]
    return source, static_check(source, spec.backend)


class Experimenter:
    def __init__(
        self, llm: LLM, recorder: RunRecorder, budget: Budget, temperature: float = 0.2
    ) -> None:
        self.llm = llm
        self.recorder = recorder
        self.budget = budget
        self.temperature = temperature

    def spec_for(self, direction: Direction, backend_hint: str | None) -> ExperimentSpec:
        hint = f"\nBackend hint (binding): {backend_hint}" if backend_hint else ""
        messages = [
            Message(role="system", content=EXPERIMENTER_SPEC_PROMPT),
            Message(role="user", content=_describe(direction) + hint),
        ]
        spec = self._call(messages, ExperimentSpec)
        if backend_hint in ("fabricpc", "torch") and spec.backend != backend_hint:
            spec = spec.model_copy(update={"backend": backend_hint})
        return spec

    def write_regions(self, spec: ExperimentSpec, skeleton: str) -> dict[str, str]:
        messages = [
            Message(role="system", content=_with_sheet(EXPERIMENTER_CODE_PROMPT, spec)),
            Message(
                role="user",
                content=(
                    f"Experiment spec:\n{spec.model_dump_json(indent=2)}\n\n"
                    f"Fixed template (you fill only the two marked regions):\n{skeleton}"
                ),
            ),
        ]
        return self._regions(messages)

    def fix_regions(
        self,
        spec: ExperimentSpec,
        regions: dict[str, str],
        problems: list[str],
        traceback: str | None,
        attempt: int = 1,
    ) -> dict[str, str]:
        # The attempt line keeps each fix prompt distinct, so a cached failing fix is never reused.
        header = f"Fix attempt {attempt}."
        if attempt > 1:
            header += " Your previous fix still failed; change the approach, do not repeat it."
        parts = [
            header,
            f"Experiment spec:\n{spec.model_dump_json(indent=2)}",
            f"Region model:\n{regions.get('model', '')}",
            f"Region train_task:\n{regions.get('train_task', '')}",
            "Problems:\n" + "\n".join(f"- {p}" for p in problems),
        ]
        if traceback:
            parts.append(f"Traceback (tail):\n{traceback[-TRACEBACK_CHARS:]}")
        messages = [
            Message(role="system", content=_with_sheet(EXPERIMENTER_FIX_PROMPT, spec)),
            Message(role="user", content="\n\n".join(parts)),
        ]
        return self._regions(messages)

    def shrink(self, spec: ExperimentSpec, estimate_s: float) -> ExperimentSpec:
        """Cut epochs, then tasks (permuted only), then variants until the estimate fits."""
        if estimate_s <= MAX_EXPERIMENT_S:
            return spec
        epochs, n_tasks, conds = spec.epochs_per_task, spec.n_tasks, list(spec.conditions)
        est = estimate_s
        if epochs > 1:
            est *= 1 / epochs
            epochs = 1
        if est > MAX_EXPERIMENT_S and spec.benchmark == "permuted_mnist":
            new_tasks = max(2, int(n_tasks * MAX_EXPERIMENT_S / est))
            est *= new_tasks / n_tasks
            n_tasks = new_tasks
        while est > MAX_EXPERIMENT_S and len(conds) > 2:
            est *= (len(conds) - 1) / len(conds)
            conds.pop()
        return ExperimentSpec.model_validate(
            spec.model_copy(
                update={"epochs_per_task": epochs, "n_tasks": n_tasks, "conditions": conds}
            ).model_dump()
        )

    def _regions(self, messages: list[Message]) -> dict[str, str]:
        out = self._call(messages, RegionsOut)
        return {"model": out.model, "train_task": out.train_task}

    def _call[T: BaseModel](self, messages: list[Message], schema: type[T]) -> T:
        return structured_call(
            self.llm,
            self.recorder,
            self.budget,
            "experimenter",
            messages,
            schema,
            temperature=self.temperature,
        )


def _with_sheet(prompt: str, spec: ExperimentSpec) -> str:
    return prompt.replace(CHEATSHEET_SLOT, CHEATSHEETS[spec.backend])


def _describe(d: Direction) -> str:
    return (
        f"Title: {d.title}\nSummary: {d.summary}\nHypothesis: {d.hypothesis}\n"
        f"Falsifying experiment: {d.falsifying_experiment}\n"
        f"Smallest experiment: {d.smallest_experiment}\n"
        f"Baselines: {', '.join(d.baselines)}\nMetrics: {', '.join(d.metrics)}\n"
        f"Confounds: {', '.join(d.confounds)}"
    )
