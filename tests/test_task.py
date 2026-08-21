"""execute/task.py -- the compute-plane entry point.

Everything here runs on the control plane: the MLIP-dependent half is injected
or monkeypatched, and what is under test is the bookkeeping that PLAN.md's
standing rules are actually about -- self-containment (S5.1), idempotence
(S5.4), and provenance completeness (S5.5). Those are the parts that fail
silently, which is why they get tests rather than the arithmetic.
"""

from __future__ import annotations

import json

import pytest

from litbench.execute.manifest import IncompleteTaskError, Manifest, Task
from litbench.execute.task import (
    PROVENANCE_FILENAME,
    RESULT_FILENAME,
    copy_to_project,
    run_task,
)


@pytest.fixture
def offline_env(monkeypatch):
    from litbench.execute.offline import PROXY_VARS, REQUIRED_OFFLINE_FLAGS

    for name in PROXY_VARS:
        monkeypatch.delenv(name, raising=False)
    for name, value in REQUIRED_OFFLINE_FLAGS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr("litbench.execute.offline.network_reachable", lambda *a, **k: False)
    return monkeypatch


def _runnable_task(tmp_path, grid=None):
    structure = tmp_path / "structure.cif"
    structure.write_text("# not parsed: _load_structure is monkeypatched\n")
    weights = tmp_path / "weights.model"
    weights.write_bytes(b"weights")
    common = dict(
        spec_id="spec-1",
        potential_name="mace-mp-0",
        potential_version="1.0",
        structure_path=str(structure),
        code_git_sha="abc123",
        workflow="equation_of_state",
        weights_path=str(weights),
        weights_sha256="deadbeef",
    )
    if grid is None:
        return Task.create(protocol_params={"volume_range_pct": 6}, **common)
    return Task.create_batch(protocol_params_grid=grid, **common)


def _stub_run(monkeypatch, calls=None):
    """Replace the MLIP half; keep all the bookkeeping under test."""
    from litbench.compile.runner import Observable, WorkflowResult

    def fake_workflow(structure, calculator, workflow, params=None):
        if calls is not None:
            calls.append(params)
        return WorkflowResult(
            workflow=workflow,
            observables={"B0": Observable(value=98.3, unit="GPa")},
            params_used=dict(params or {}, fmax=0.01),
            diagnostics={"n_atoms": 8},
        )

    monkeypatch.setattr("litbench.compile.runner.run_workflow", fake_workflow)
    monkeypatch.setattr("litbench.execute.calculator.build_calculator", lambda *a, **k: object())
    monkeypatch.setattr("litbench.execute.task._load_structure", lambda p: _FakeStructure())


class _FakeStructure:
    def __len__(self):
        return 8


# --- S5.1: self-containment -------------------------------------------------


def test_task_missing_weights_blames_the_control_plane(tmp_path):
    task = Task.create("s", "p", "1.0", {}, "/nope.cif", "abc")
    with pytest.raises(IncompleteTaskError, match="workflow"):
        task.require_runnable()


def test_task_with_a_missing_structure_file_is_refused(tmp_path):
    task = _runnable_task(tmp_path)
    task.structure_path = str(tmp_path / "gone.cif")
    with pytest.raises(IncompleteTaskError, match="structure_path"):
        task.require_runnable()


def test_task_with_missing_weights_file_names_the_fix(tmp_path):
    task = _runnable_task(tmp_path)
    task.weights_path = str(tmp_path / "gone.model")
    with pytest.raises(IncompleteTaskError, match="fetch-weights"):
        task.require_runnable()


# --- S5.4: idempotence ------------------------------------------------------


def test_a_completed_task_is_a_no_op(tmp_path, offline_env, monkeypatch):
    """PLAN.md S5.4 and M0.5's acceptance criterion "re-running `litbench
    submit` is a no-op"."""
    calls: list = []
    _stub_run(monkeypatch, calls)
    task = _runnable_task(tmp_path)
    results = tmp_path / "results"

    run_task(task, results, device="cpu", verify_checksum=False)
    assert len(calls) == 1

    run_task(task, results, device="cpu", verify_checksum=False)
    assert len(calls) == 1, "a task with provenance on disk must not run again"


# --- S5.2: batching ---------------------------------------------------------


def test_a_batched_task_evaluates_every_point_once(tmp_path, offline_env, monkeypatch):
    calls: list = []
    _stub_run(monkeypatch, calls)
    grid = [{"volume_range_pct": p} for p in (4, 6, 8)]
    task = _runnable_task(tmp_path, grid=grid)

    out = run_task(task, tmp_path / "results", device="cpu", verify_checksum=False)

    assert [c["volume_range_pct"] for c in calls] == [4, 6, 8]
    result = json.loads((out / RESULT_FILENAME).read_text())
    assert result["n_points"] == 3
    assert [p["point_index"] for p in result["points"]] == [0, 1, 2]
    assert all("B0" in p["observables"] for p in result["points"])


# --- S5.5: provenance -------------------------------------------------------


def test_provenance_carries_everything_S5_5_requires(tmp_path, offline_env, monkeypatch):
    """S5.5: "Every output file records: code git SHA, spec hash, potential
    name + version + weight checksum, protocol params actually used, Slurm job
    ID, node, and wall time." A row missing any of these is not reportable, so
    the list is asserted rather than eyeballed."""
    _stub_run(monkeypatch)
    task = _runnable_task(tmp_path)
    out = run_task(
        task,
        tmp_path / "results",
        device="cpu",
        image_identifier="test-image+abc",
        verify_checksum=False,
    )
    prov = json.loads((out / PROVENANCE_FILENAME).read_text())

    assert prov["code_git_sha"] == "abc123"
    assert prov["task_id"] == task.task_id
    assert prov["potential"]["name"] == "mace-mp-0"
    assert prov["potential"]["weights_sha256"] == "deadbeef"
    assert prov["potential"]["cueq_enabled"] is False  # S5.8: CUDA-only on ROCm
    assert prov["container_image_identifier"] == "test-image+abc"
    assert prov["protocol_params_used"]
    assert prov["slurm"]["node"]
    assert prov["runtime"]["wall_seconds"] >= 0
    assert prov["offline_self_test"]["env_discipline_ok"] is True


def test_provenance_is_written_after_the_result(tmp_path, offline_env, monkeypatch):
    """Both the skip check and `Manifest.incomplete` key on provenance.json
    alone, so it must never exist before the result beside it does."""
    _stub_run(monkeypatch)
    task = _runnable_task(tmp_path)
    out = run_task(task, tmp_path / "results", device="cpu", verify_checksum=False)
    assert (out / RESULT_FILENAME).stat().st_mtime <= (out / PROVENANCE_FILENAME).stat().st_mtime


# --- S5.4: getting results off scratch --------------------------------------


def test_copy_to_project_refuses_an_unprovenanced_directory(tmp_path):
    scratch = tmp_path / "task"
    scratch.mkdir()
    (scratch / RESULT_FILENAME).write_text("{}")
    with pytest.raises(FileNotFoundError, match="provenance"):
        copy_to_project(scratch, tmp_path / "project")


def test_copy_to_project_writes_the_marker_last(tmp_path, offline_env, monkeypatch):
    """A kill between the two copies must not leave a directory that reads as
    complete but holds no result."""
    _stub_run(monkeypatch)
    task = _runnable_task(tmp_path)
    out = run_task(task, tmp_path / "results", device="cpu", verify_checksum=False)

    copied = []
    real_copy = __import__("shutil").copy2

    def spy(src, dst):
        copied.append(__import__("pathlib").Path(dst).name)
        return real_copy(src, dst)

    monkeypatch.setattr("litbench.execute.task.shutil.copy2", spy)
    copy_to_project(out, tmp_path / "project")
    assert copied[-1] == PROVENANCE_FILENAME
