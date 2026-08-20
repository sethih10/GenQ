"""PLAN.md S5.4: 'state.py polls sacct, classifies each task as
pending/running/done/failed/timeout/oom, and generates a resubmission array
containing only the incomplete tasks. Timeouts and OOMs get resubmitted
with escalated resources, not identical ones.'

`classify_sacct_state` operates on a plain state string, and `classify_tasks`
on a list of plain dicts shaped like `sacct` rows, so both are testable
without a real Slurm connection. The actual `sacct` invocation is a thin
wrapper the caller supplies -- not written here, since it only makes sense
against a real cluster.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path

from litbench.execute.manifest import Manifest, Task


class TaskState(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    TIMEOUT = "timeout"
    OOM = "oom"


_SACCT_STATE_MAP: dict[str, TaskState] = {
    "PENDING": TaskState.PENDING,
    "RUNNING": TaskState.RUNNING,
    "COMPLETED": TaskState.DONE,
    "FAILED": TaskState.FAILED,
    "CANCELLED": TaskState.FAILED,
    "TIMEOUT": TaskState.TIMEOUT,
    "OUT_OF_MEMORY": TaskState.OOM,
    "NODE_FAIL": TaskState.FAILED,
}


def classify_sacct_state(raw_state: str) -> TaskState:
    # sacct sometimes appends detail, e.g. "CANCELLED by 12345".
    key = raw_state.split()[0].upper()
    try:
        return _SACCT_STATE_MAP[key]
    except KeyError:
        raise ValueError(f"unrecognised sacct state '{raw_state}'") from None


def classify_tasks(
    manifest: Manifest, sacct_rows: list[dict], results_root: Path | str
) -> dict[str, TaskState]:
    """`sacct_rows`: [{"task_id": ..., "State": "COMPLETED", ...}, ...] --
    caller maps array-task-index back to task_id before calling this. A
    task with a validated output on disk is DONE regardless of what sacct
    says (PLAN.md S5.4's --skip-existing pattern takes priority); a task
    with neither a validated output nor a sacct row is PENDING."""
    incomplete_ids = {t.task_id for t in manifest.incomplete(results_root)}
    by_id = {row["task_id"]: row for row in sacct_rows}
    states: dict[str, TaskState] = {}
    for task in manifest.tasks:
        if task.task_id not in incomplete_ids:
            states[task.task_id] = TaskState.DONE
            continue
        row = by_id.get(task.task_id)
        states[task.task_id] = classify_sacct_state(row["State"]) if row else TaskState.PENDING
    return states


_ESCALATION_FACTOR = 2


def generate_resubmission(manifest: Manifest, states: dict[str, TaskState]) -> list[Task]:
    """Only incomplete tasks. Timeout/OOM tasks get escalated resources --
    currently a doubled GCD request, as the simplest available escalation
    knob -- rather than being resubmitted identically (PLAN.md S5.4)."""
    resubmit: list[Task] = []
    for task in manifest.tasks:
        state = states.get(task.task_id, TaskState.PENDING)
        if state == TaskState.DONE:
            continue
        if state in (TaskState.TIMEOUT, TaskState.OOM):
            resubmit.append(
                task.model_copy(
                    update={"gcds_requested": task.gcds_requested * _ESCALATION_FACTOR}
                )
            )
        else:
            resubmit.append(task)
    return resubmit
