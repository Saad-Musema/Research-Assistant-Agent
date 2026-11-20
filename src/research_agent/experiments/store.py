import logging
import os
import re
import secrets
import threading
from datetime import datetime
from pathlib import Path

from research_agent.experiments.spec import ExperimentRecord

log = logging.getLogger(__name__)
_LOCK = threading.RLock()
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
RECORD_FILE = "record.json"


def new_experiment_id() -> str:
    return f"exp-{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


class ExperimentStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _dir(self, experiment_id: str) -> Path | None:
        if not _SAFE_ID.fullmatch(experiment_id) or ".." in experiment_id:
            return None
        return self.root / experiment_id

    def _require_dir(self, experiment_id: str) -> Path:
        d = self._dir(experiment_id)
        if d is None:
            raise ValueError(f"invalid experiment id {experiment_id!r}")
        return d

    def create(self, record: ExperimentRecord) -> Path:
        d = self._require_dir(record.experiment_id)
        with _LOCK:
            d.mkdir(parents=True, exist_ok=True)
            self._write(d, record)
        return d

    def save(self, record: ExperimentRecord) -> Path:
        d = self._require_dir(record.experiment_id)
        with _LOCK:
            d.mkdir(parents=True, exist_ok=True)
            return self._write(d, record)

    @staticmethod
    def _write(d: Path, record: ExperimentRecord) -> Path:
        path = d / RECORD_FILE
        tmp = d / f".{RECORD_FILE}.{secrets.token_hex(4)}.tmp"
        try:
            tmp.write_text(record.model_dump_json(indent=2), encoding="utf-8")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        return path

    def get(self, experiment_id: str) -> ExperimentRecord | None:
        d = self._dir(experiment_id)
        path = d / RECORD_FILE if d else None
        if path is None or not path.is_file():
            return None
        return ExperimentRecord.model_validate_json(path.read_text(encoding="utf-8"))

    def list(self) -> list[ExperimentRecord]:
        if not self.root.is_dir():
            return []
        records: list[ExperimentRecord] = []
        for p in self.root.glob(f"*/{RECORD_FILE}"):
            try:
                records.append(ExperimentRecord.model_validate_json(p.read_text(encoding="utf-8")))
            except (ValueError, OSError):
                log.warning("skipping unreadable experiment record %s", p.parent.name)
        return sorted(records, key=lambda r: r.created_at, reverse=True)
