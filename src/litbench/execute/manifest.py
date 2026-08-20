"""Content-hashed task manifest. PLAN.md S5.4: 'Every task is keyed by a
content hash of (spec, protocol params, potential version, code git SHA).
Output path is derived from that hash.' This is the source of truth for
idempotence: a task whose output exists and validates is skipped -- the
same --skip-existing pattern LeMat-Synth already uses on the extraction
side (S5.4).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel


def content_hash(
    spec_id: str,
    protocol_params: dict[str, Any],
    potential_version: str,
    code_git_sha: str,
) -> str:
    payload = json.dumps(
        {
            "spec_id": spec_id,
            "protocol_params": protocol_params,
            "potential_version": potential_version,
            "code_git_sha": code_git_sha,
        },
        sort_keys=True,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


class Task(BaseModel):
    task_id: str
    spec_id: str
    potential_name: str
    potential_version: str
    protocol_params: dict[str, Any]
    structure_path: str
    code_git_sha: str
    gcds_requested: int = 1

    @classmethod
    def create(
        cls,
        spec_id: str,
        potential_name: str,
        potential_version: str,
        protocol_params: dict[str, Any],
        structure_path: str,
        code_git_sha: str,
        gcds_requested: int = 1,
    ) -> "Task":
        task_id = content_hash(spec_id, protocol_params, potential_version, code_git_sha)
        return cls(
            task_id=task_id,
            spec_id=spec_id,
            potential_name=potential_name,
            potential_version=potential_version,
            protocol_params=protocol_params,
            structure_path=structure_path,
            code_git_sha=code_git_sha,
            gcds_requested=gcds_requested,
        )

    def output_dir(self, results_root: Path | str) -> Path:
        return Path(results_root) / self.task_id


class Manifest(BaseModel):
    tasks: list[Task] = []

    def add(self, task: Task) -> None:
        self.tasks.append(task)

    def save(self, path: Path | str) -> None:
        Path(path).write_text(self.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: Path | str) -> "Manifest":
        return cls.model_validate_json(Path(path).read_text())

    def incomplete(self, results_root: Path | str) -> list[Task]:
        """PLAN.md S5.4's --skip-existing pattern: a task whose provenance
        marker exists is treated as done and skipped."""
        incomplete = []
        for t in self.tasks:
            marker = t.output_dir(results_root) / "provenance.json"
            if not marker.exists():
                incomplete.append(t)
        return incomplete
