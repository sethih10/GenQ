import pytest

from litbench.execute.manifest import Manifest, Task
from litbench.execute.state import (
    TaskState,
    classify_sacct_state,
    classify_tasks,
    generate_resubmission,
)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("COMPLETED", TaskState.DONE),
        ("PENDING", TaskState.PENDING),
        ("RUNNING", TaskState.RUNNING),
        ("FAILED", TaskState.FAILED),
        ("TIMEOUT", TaskState.TIMEOUT),
        ("OUT_OF_MEMORY", TaskState.OOM),
        ("CANCELLED by 12345", TaskState.FAILED),
    ],
)
def test_classify_sacct_state(raw, expected):
    assert classify_sacct_state(raw) == expected


def test_classify_sacct_state_unrecognised_raises():
    with pytest.raises(ValueError):
        classify_sacct_state("SOME_NEW_STATE_SLURM_INVENTED")


def test_classify_tasks_prefers_validated_output_over_sacct(tmp_path):
    task = Task.create("spec-1", "mace-mp-0", "1.0", {}, "/a.cif", "abc")
    manifest = Manifest(tasks=[task])
    out_dir = task.output_dir(tmp_path)
    out_dir.mkdir(parents=True)
    (out_dir / "provenance.json").write_text("{}")

    # sacct says FAILED, but the output already validated -- DONE wins.
    states = classify_tasks(manifest, [{"task_id": task.task_id, "State": "FAILED"}], tmp_path)
    assert states[task.task_id] == TaskState.DONE


def test_classify_tasks_no_sacct_row_is_pending(tmp_path):
    task = Task.create("spec-1", "mace-mp-0", "1.0", {}, "/a.cif", "abc")
    manifest = Manifest(tasks=[task])
    states = classify_tasks(manifest, [], tmp_path)
    assert states[task.task_id] == TaskState.PENDING


def test_generate_resubmission_skips_done_and_escalates_timeout():
    done = Task.create("spec-1", "mace-mp-0", "1.0", {}, "/a.cif", "abc", gcds_requested=1)
    timed_out = Task.create("spec-2", "mace-mp-0", "1.0", {"x": 1}, "/b.cif", "abc", gcds_requested=1)
    manifest = Manifest(tasks=[done, timed_out])
    states = {done.task_id: TaskState.DONE, timed_out.task_id: TaskState.TIMEOUT}

    resubmit = generate_resubmission(manifest, states)

    assert len(resubmit) == 1
    assert resubmit[0].task_id == timed_out.task_id
    assert resubmit[0].gcds_requested == 2  # escalated, not identical
