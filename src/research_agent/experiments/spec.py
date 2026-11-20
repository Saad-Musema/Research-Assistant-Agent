from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

Backend = Literal["fabricpc", "torch"]
Benchmark = Literal["split_mnist", "permuted_mnist"]
Metric = Literal["acc", "bwt", "forgetting"]
ExperimentStatus = Literal[
    "queued", "writing", "smoke", "fixing", "running", "judging", "done", "failed", "invalid"
]
ExperimentVerdict = Literal["supported", "refuted", "inconclusive"]


class Condition(BaseModel):
    name: str
    params: dict[str, float | int | str | bool] = Field(default_factory=dict)
    is_baseline: bool = False


class ExperimentSpec(BaseModel):
    backend: Backend
    benchmark: Benchmark
    n_tasks: int
    epochs_per_task: int = Field(ge=1, le=3)
    batch_size: int = Field(ge=16, le=512)
    conditions: list[Condition] = Field(min_length=2, max_length=4)
    primary_metric: Metric
    expected_direction: Literal["higher", "lower"]
    rationale: str

    @model_validator(mode="after")
    def _check_limits(self) -> Self:
        if self.benchmark == "split_mnist" and self.n_tasks != 5:
            raise ValueError("split_mnist requires n_tasks == 5")
        if self.benchmark == "permuted_mnist" and not 2 <= self.n_tasks <= 10:
            raise ValueError("permuted_mnist requires 2 <= n_tasks <= 10")
        if sum(c.is_baseline for c in self.conditions) != 1:
            raise ValueError("exactly one condition must be the baseline")
        if len({c.name for c in self.conditions}) != len(self.conditions):
            raise ValueError("condition names must be unique")
        return self


class RunResultOut(BaseModel):
    condition: str
    seed: int
    acc_matrix: list[list[float]] = Field(default_factory=list)
    acc: float | None = None
    bwt: float | None = None
    forgetting: float | None = None
    params: int | None = None
    seconds: float | None = None
    task1_acc_after_task1: float | None = None
    check_failures: list[str] = Field(default_factory=list)


class ConditionSummary(BaseModel):
    name: str
    mean: float
    std: float
    n: int
    diff_vs_baseline: float | None = None
    clear: bool | None = None


class ExperimentRecord(BaseModel):
    experiment_id: str
    plan_id: str
    direction_id: str
    spec: ExperimentSpec
    code_hash: str
    lock_hash: str
    status: ExperimentStatus
    reason: str | None = None
    fix_attempts: int = 0
    results: list[RunResultOut] = Field(default_factory=list)
    summary: list[ConditionSummary] = Field(default_factory=list)
    verdict: ExperimentVerdict | None = None
    verdict_text: str | None = None
    code_matches_hypothesis: bool | None = None
    run_id: str
    created_at: str
    updated_at: str
