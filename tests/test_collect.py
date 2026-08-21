import json

from litbench.execute.collect import collect_results, write_results_csv
from litbench.execute.manifest import Manifest, Task


def _write_result(out_dir, points):
    """The shape execute/task.py actually writes: a batch of sweep points."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "provenance.json").write_text(json.dumps({"git_sha": "abc123"}))
    (out_dir / "result.json").write_text(
        json.dumps({"workflow": "equation_of_state", "n_points": len(points), "points": points})
    )


def _point(index, v0, b0):
    return {
        "point_index": index,
        "protocol_params": {"volume_range_pct": 4 + 2 * index},
        "protocol_params_used": {"volume_range_pct": 4 + 2 * index},
        "observables": {
            "V0": {"value": v0, "unit": "angstrom ** 3 / atom"},
            "B0": {"value": b0, "unit": "GPa"},
        },
        "wall_seconds": 1.5,
    }


def test_collect_results_skips_incomplete_tasks(tmp_path):
    done = Task.create("spec-1", "mace-mp-0", "1.0", {}, "/a.cif", "abc")
    incomplete = Task.create("spec-2", "mace-mp-0", "1.0", {"x": 1}, "/b.cif", "abc")
    manifest = Manifest(tasks=[done, incomplete])

    _write_result(done.output_dir(tmp_path), [_point(0, 20.1, 98.3)])

    rows = collect_results(manifest, tmp_path)
    assert len(rows) == 1
    assert rows[0]["task_id"] == done.task_id
    assert rows[0]["B0"] == 98.3
    assert rows[0]["B0_unit"] == "GPa"
    assert rows[0]["provenance"]["git_sha"] == "abc123"


def test_collect_expands_a_batched_task_into_one_row_per_point(tmp_path):
    """PLAN.md S5.2 makes one task a batch of sweep points; S4.4 makes the
    spread across those points the protocol bound. Collapsing the batch to a
    single row would discard exactly the thing the batch exists to measure."""
    task = Task.create_batch(
        spec_id="spec-1",
        potential_name="mace-mp-0",
        potential_version="1.0",
        protocol_params_grid=[{"volume_range_pct": p} for p in (4, 6, 8)],
        structure_path="/a.cif",
        code_git_sha="abc",
        workflow="equation_of_state",
    )
    manifest = Manifest(tasks=[task])
    _write_result(
        task.output_dir(tmp_path),
        [_point(0, 20.1, 98.3), _point(1, 20.2, 96.1), _point(2, 20.3, 99.4)],
    )

    rows = collect_results(manifest, tmp_path)
    assert len(rows) == 3
    assert [r["point_index"] for r in rows] == [0, 1, 2]
    assert all(r["task_id"] == task.task_id for r in rows)


def test_observable_spread_measures_the_protocol_bound(tmp_path):
    from litbench.execute.collect import observable_spread

    rows = [
        {"spec_id": "s", "potential_name": "p", "B0": 96.0},
        {"spec_id": "s", "potential_name": "p", "B0": 100.0},
        {"spec_id": "s", "potential_name": "p", "B0": 98.0},
    ]
    spread = observable_spread(rows, "B0")["s|p"]
    assert spread["n_points"] == 3
    assert spread["range"] == 4.0
    assert spread["mean"] == 98.0
    assert abs(spread["range_pct_of_mean"] - 4.0 / 98.0 * 100.0) < 1e-9


def test_batched_task_id_covers_the_whole_grid():
    """PLAN.md S5.4 keys a task on its protocol params. If the hash covered
    only the first point, two different batches sharing a first point would
    collide and the second would be skipped as 'already complete'."""
    common = dict(
        spec_id="s",
        potential_name="p",
        potential_version="1.0",
        structure_path="/a.cif",
        code_git_sha="abc",
    )
    a = Task.create_batch(protocol_params_grid=[{"n": 1}, {"n": 2}], **common)
    b = Task.create_batch(protocol_params_grid=[{"n": 1}, {"n": 3}], **common)
    assert a.task_id != b.task_id


def test_write_results_csv_flattens_nested_dicts(tmp_path):
    rows = [{"task_id": "abc", "B0": 98.3, "provenance": {"git_sha": "abc123"}}]
    out = tmp_path / "results.csv"
    write_results_csv(rows, out)
    content = out.read_text()
    assert "provenance.git_sha" in content
    assert "abc123" in content


def test_write_results_csv_empty_rows(tmp_path):
    out = tmp_path / "results.csv"
    write_results_csv([], out)
    assert out.exists()
