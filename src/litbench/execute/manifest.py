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
from typing import Any, Optional

from pydantic import BaseModel


def content_hash(
    spec_id: str,
    protocol_params: dict[str, Any] | list[dict[str, Any]],
    potential_version: str,
    code_git_sha: str,
) -> str:
    """`protocol_params` may be one param set or a whole batch of them.

    A batched task's identity is the *whole* batch, per PLAN.md S5.4 ("keyed
    by a content hash of (spec, protocol params, potential version, code git
    SHA)"). Hashing only the first point would make two different batches that
    happen to share a first point collide, and the second one would then be
    skipped as "already complete".
    """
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


class IncompleteTaskError(ValueError):
    """A task that reached the compute plane without everything it needs to
    run there. PLAN.md S5.1: 'A BenchmarkSpec crossing into the compute
    plane must be fully self-contained: a JSON spec, a resolved CIF on disk,
    and a local path to pre-downloaded model weights. If a job would need to
    query a database, download a checkpoint, or call an API, that is a bug in
    the control plane.' Raised on the compute plane, blamed on the control
    plane, deliberately."""


class Task(BaseModel):
    task_id: str
    spec_id: str
    potential_name: str
    potential_version: str
    protocol_params: dict[str, Any]
    structure_path: str
    code_git_sha: str
    gcds_requested: int = 1

    # PLAN.md S5.1's self-containment rule, as data. Optional on the model so
    # a control-plane-only manifest (jobgen unit tests, dry runs) can be built
    # without a fetched weights cache, but `require_runnable()` -- which
    # execute/task.py calls before doing anything -- refuses to run without
    # them, rather than silently reaching for a registry or the network.
    workflow: Optional[str] = None
    weights_path: Optional[str] = None
    weights_sha256: Optional[str] = None

    # PLAN.md S5.2: "Naive mapping is one sweep point -> one job. For a
    # 400-paper corpus with ~80 sweep points each that is ~32,000 jobs, which
    # is bad scheduler citizenship [...] Correct mapping: **One array task =
    # one GPU = a *batch* of sweep points**."
    #
    # Empty means this task is a single point, described by `protocol_params`
    # -- which is what the S5.8 gate and the unit tests use. When non-empty,
    # `protocol_params` is the batch's first point, kept so that anything
    # reading a representative param set still works.
    protocol_params_grid: list[dict[str, Any]] = []

    def points(self) -> list[dict[str, Any]]:
        """Every protocol param set this task must evaluate."""
        return self.protocol_params_grid or [self.protocol_params]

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
        workflow: Optional[str] = None,
        weights_path: Optional[str] = None,
        weights_sha256: Optional[str] = None,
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
            workflow=workflow,
            weights_path=weights_path,
            weights_sha256=weights_sha256,
        )

    @classmethod
    def create_batch(
        cls,
        spec_id: str,
        potential_name: str,
        potential_version: str,
        protocol_params_grid: list[dict[str, Any]],
        structure_path: str,
        code_git_sha: str,
        gcds_requested: int = 1,
        workflow: Optional[str] = None,
        weights_path: Optional[str] = None,
        weights_sha256: Optional[str] = None,
    ) -> "Task":
        """One array task covering a whole batch of sweep points (PLAN.md S5.2).

        This is the mapping the plan actually asks for. The single-point
        `create` stays because the S5.8 gate and the tests want one point per
        task, and because binning by resource profile (S5.2 again) can produce
        a batch of one.
        """
        if not protocol_params_grid:
            raise ValueError("protocol_params_grid is empty; nothing to run")
        return cls(
            task_id=content_hash(
                spec_id, protocol_params_grid, potential_version, code_git_sha
            ),
            spec_id=spec_id,
            potential_name=potential_name,
            potential_version=potential_version,
            protocol_params=protocol_params_grid[0],
            protocol_params_grid=protocol_params_grid,
            structure_path=structure_path,
            code_git_sha=code_git_sha,
            gcds_requested=gcds_requested,
            workflow=workflow,
            weights_path=weights_path,
            weights_sha256=weights_sha256,
        )

    def output_dir(self, results_root: Path | str) -> Path:
        return Path(results_root) / self.task_id

    def require_runnable(self) -> None:
        """Refuse to start a compute-plane task that isn't self-contained."""
        missing = [
            name
            for name, value in (
                ("workflow", self.workflow),
                ("weights_path", self.weights_path),
                ("weights_sha256", self.weights_sha256),
            )
            if not value
        ]
        if missing:
            raise IncompleteTaskError(
                f"task {self.task_id} ({self.spec_id}) is missing {missing} -- "
                "PLAN.md S5.1: a task crossing into the compute plane must be "
                "fully self-contained. Fix the control plane that emitted this "
                "manifest (`litbench compile`), not this job."
            )
        if not Path(self.structure_path).exists():
            raise IncompleteTaskError(
                f"task {self.task_id}: structure_path '{self.structure_path}' does "
                "not exist on the compute plane (PLAN.md S5.1: 'a resolved CIF on disk')"
            )
        if not Path(self.weights_path).exists():  # type: ignore[arg-type]
            raise IncompleteTaskError(
                f"task {self.task_id}: weights_path '{self.weights_path}' does not "
                "exist -- run `make fetch-weights` on the login node (PLAN.md S5.1); "
                "a job must never download a checkpoint itself"
            )


class Manifest(BaseModel):
    tasks: list[Task] = []
    # PLAN.md S5.5/S5.7: the container image identifier (base tag + env-file
    # hash) is part of every provenance record, and "a number produced by an
    # image whose identifier is not in the registry is not reportable".
    # Carried on the manifest rather than per-task: one submission, one image.
    image_identifier: Optional[str] = None

    def add(self, task: Task) -> None:
        self.tasks.append(task)

    def save(self, path: Path | str) -> None:
        Path(path).write_text(self.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: Path | str) -> "Manifest":
        return cls.model_validate_json(Path(path).read_text())

    def tasks_for(self, potential_name: Optional[str] = None) -> list[Task]:
        """The ordered task list an `sbatch --array` indexes into.

        The single source of truth for that ordering. `jobgen.generate_sbatch`
        sizes the array from it and `execute/task.py` selects from it, and
        those two agreeing is load-bearing: when they disagreed, an array
        emitted for the second potential re-ran the first potential's tasks,
        found their provenance markers, exited 0 as "already complete", and
        the whole second potential vanished from the results table without an
        error anywhere.
        """
        if potential_name is None:
            return list(self.tasks)
        return [t for t in self.tasks if t.potential_name == potential_name]

    def incomplete(self, results_root: Path | str) -> list[Task]:
        """PLAN.md S5.4's --skip-existing pattern: a task whose provenance
        marker exists is treated as done and skipped."""
        incomplete = []
        for t in self.tasks:
            marker = t.output_dir(results_root) / "provenance.json"
            if not marker.exists():
                incomplete.append(t)
        return incomplete
