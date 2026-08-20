import json

from litbench.execute.collect import collect_results, write_results_csv
from litbench.execute.manifest import Manifest, Task


def test_collect_results_skips_incomplete_tasks(tmp_path):
    done = Task.create("spec-1", "mace-mp-0", "1.0", {}, "/a.cif", "abc")
    incomplete = Task.create("spec-2", "mace-mp-0", "1.0", {"x": 1}, "/b.cif", "abc")
    manifest = Manifest(tasks=[done, incomplete])

    out_dir = done.output_dir(tmp_path)
    out_dir.mkdir(parents=True)
    (out_dir / "provenance.json").write_text(json.dumps({"git_sha": "abc123"}))
    (out_dir / "eos.json").write_text(json.dumps({"V0": 20.1, "B0": 98.3}))

    rows = collect_results(manifest, tmp_path)
    assert len(rows) == 1
    assert rows[0]["task_id"] == done.task_id
    assert rows[0]["B0"] == 98.3
    assert rows[0]["provenance"]["git_sha"] == "abc123"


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
