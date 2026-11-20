import logging
import os
import re
import secrets
import threading
from datetime import datetime
from pathlib import Path
from typing import Literal

from research_agent.crew.plan_messages import DirectionStatus, ResearchPlan

log = logging.getLogger(__name__)
_LOCK = threading.RLock()
ExperimentOutcome = Literal["supported", "refuted", "inconclusive", "invalid", "failed"]


class Unset:
    """Marks a note argument that was not provided, so the stored note is kept."""


UNSET = Unset()
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def new_plan_id() -> str:
    return f"plan-{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


class PlanStore:
    def __init__(self, plans_dir: Path) -> None:
        self.dir = Path(plans_dir)

    def _path(self, plan_id: str) -> Path | None:
        return self.dir / f"{plan_id}.json" if _SAFE_ID.fullmatch(plan_id) else None

    def save(self, plan: ResearchPlan) -> Path:
        path = self._path(plan.plan_id)
        if path is None:
            raise ValueError(f"invalid plan id {plan.plan_id!r}")
        with _LOCK:
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
            try:
                tmp.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
        return path

    def get(self, plan_id: str) -> ResearchPlan | None:
        path = self._path(plan_id)
        if path is None or not path.is_file():
            return None
        return ResearchPlan.model_validate_json(path.read_text(encoding="utf-8"))

    def list(self) -> list[ResearchPlan]:
        if not self.dir.is_dir():
            return []
        plans: list[ResearchPlan] = []
        for p in self.dir.glob("*.json"):
            try:
                plans.append(ResearchPlan.model_validate_json(p.read_text(encoding="utf-8")))
            except (ValueError, OSError):
                log.warning("skipping unreadable plan file %s", p.name)
        return sorted(plans, key=lambda p: p.created_at, reverse=True)

    def update_direction(
        self,
        plan_id: str,
        direction_id: str,
        status: DirectionStatus,
        note: str | None | Unset = UNSET,
    ) -> ResearchPlan:
        with _LOCK:
            plan = self.get(plan_id)
            if plan is None:
                raise KeyError(plan_id)
            target = next((d for d in plan.directions if d.id == direction_id), None)
            if target is None:
                raise KeyError(direction_id)
            target.status = status
            if not isinstance(note, Unset):
                target.note = note
            plan.updated_at = datetime.now().isoformat(timespec="seconds")
            self.save(plan)
            return plan

    def set_experiment(
        self,
        plan_id: str,
        direction_id: str,
        experiment_id: str,
        verdict: ExperimentOutcome,
    ) -> ResearchPlan:
        with _LOCK:
            plan = self.get(plan_id)
            if plan is None:
                raise KeyError(plan_id)
            target = next((d for d in plan.directions if d.id == direction_id), None)
            if target is None:
                raise KeyError(direction_id)
            target.experiment_id = experiment_id
            target.experiment_verdict = verdict
            plan.updated_at = datetime.now().isoformat(timespec="seconds")
            self.save(plan)
            return plan
