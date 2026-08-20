from litbench.execute.manifest import Manifest, Task, content_hash


def test_content_hash_is_deterministic():
    h1 = content_hash("spec-1", {"n": 7}, "1.0", "abc123")
    h2 = content_hash("spec-1", {"n": 7}, "1.0", "abc123")
    assert h1 == h2


def test_content_hash_differs_on_any_input_change():
    base = content_hash("spec-1", {"n": 7}, "1.0", "abc123")
    assert base != content_hash("spec-2", {"n": 7}, "1.0", "abc123")
    assert base != content_hash("spec-1", {"n": 8}, "1.0", "abc123")
    assert base != content_hash("spec-1", {"n": 7}, "2.0", "abc123")
    assert base != content_hash("spec-1", {"n": 7}, "1.0", "def456")


def test_task_create_sets_task_id_from_content_hash():
    task = Task.create("spec-1", "mace-mp-0", "1.0", {"n": 7}, "/path/to.cif", "abc123")
    assert task.task_id == content_hash("spec-1", {"n": 7}, "1.0", "abc123")


def test_manifest_incomplete_skips_tasks_with_provenance_marker(tmp_path):
    task = Task.create("spec-1", "mace-mp-0", "1.0", {"n": 7}, "/path/to.cif", "abc123")
    manifest = Manifest(tasks=[task])

    assert manifest.incomplete(tmp_path) == [task]

    out_dir = task.output_dir(tmp_path)
    out_dir.mkdir(parents=True)
    (out_dir / "provenance.json").write_text("{}")

    assert manifest.incomplete(tmp_path) == []


def test_manifest_roundtrips_through_json(tmp_path):
    task = Task.create("spec-1", "mace-mp-0", "1.0", {"n": 7}, "/path/to.cif", "abc123")
    manifest = Manifest(tasks=[task])
    path = tmp_path / "manifest.json"
    manifest.save(path)

    loaded = Manifest.load(path)
    assert loaded == manifest
