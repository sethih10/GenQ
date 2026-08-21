import pytest

from litbench.execute.jobgen import PartitionGuardrailError, choose_partition, generate_sbatch
from litbench.execute.manifest import Manifest, Task
from litbench.site_config import PartitionNames, SiteConfig


def _site() -> SiteConfig:
    return SiteConfig(
        name="lumi",
        account="project_test",
        partitions=PartitionNames(debug="dev-g", small="small-g", full="standard-g"),
        gcds_per_node=8,
        cpus_per_gcd=7,
        mem_per_gcd_gb=60,
        project_root="/project/test/litbench",
        scratch_root="/scratch/test/litbench",
        container_path="/project/test/litbench/litbench-rocm.sif",
        model_cache="/project/test/litbench/model-cache",
        walltime_defaults={"equation_of_state": "00:20:00"},
    )


def _manifest(n_tasks: int, gcds_requested: int = 1) -> Manifest:
    tasks = [
        Task.create(f"spec-{i}", "mace-mp-0", "1.0", {"n": 7}, f"/path/{i}.cif", "abc123", gcds_requested=gcds_requested)
        for i in range(n_tasks)
    ]
    return Manifest(tasks=tasks)


def test_single_gcd_task_chooses_small_partition():
    site = _site()
    assert choose_partition(1, site) == "small-g"


def test_full_node_task_chooses_full_partition():
    site = _site()
    assert choose_partition(8, site) == "standard-g"


def test_generate_sbatch_for_single_gcd_uses_small_g():
    site = _site()
    manifest = _manifest(2, gcds_requested=1)
    script = generate_sbatch(manifest, site, potential_name="mace-mp-0", workflow="equation_of_state")
    assert "--partition=small-g" in script
    assert "--array=0-1" in script
    assert "--gpus-per-node=1" in script


def test_generate_sbatch_refuses_standard_g_for_partial_node():
    """PLAN.md S5.2: the guardrail this whole module exists to enforce."""
    site = _site()
    manifest = _manifest(2, gcds_requested=1)
    with pytest.raises(PartitionGuardrailError):
        generate_sbatch(
            manifest,
            site,
            potential_name="mace-mp-0",
            workflow="equation_of_state",
            partition_override="standard-g",
        )


def test_generate_sbatch_allows_standard_g_with_explicit_override():
    site = _site()
    manifest = _manifest(2, gcds_requested=1)
    script = generate_sbatch(
        manifest,
        site,
        potential_name="mace-mp-0",
        workflow="equation_of_state",
        partition_override="standard-g",
        allow_full_node=True,
    )
    assert "--partition=standard-g" in script


def test_generate_sbatch_full_node_task_does_not_need_override():
    site = _site()
    manifest = _manifest(2, gcds_requested=8)
    script = generate_sbatch(manifest, site, potential_name="mace-mp-0", workflow="equation_of_state")
    assert "--partition=standard-g" in script


def test_generate_sbatch_rejects_mixed_gcd_requests():
    site = _site()
    tasks = [
        Task.create("spec-0", "mace-mp-0", "1.0", {}, "/a.cif", "abc", gcds_requested=1),
        Task.create("spec-1", "mace-mp-0", "1.0", {"x": 1}, "/b.cif", "abc", gcds_requested=8),
    ]
    manifest = Manifest(tasks=tasks)
    with pytest.raises(ValueError):
        generate_sbatch(manifest, site, potential_name="mace-mp-0", workflow="equation_of_state")


def test_array_indices_and_task_selection_agree_across_potentials():
    """The regression for a bug this file did not previously catch.

    `generate_sbatch` sizes `--array` from the tasks of ONE potential, while
    `execute/task.py` used to index the whole manifest. With two potentials in
    one manifest -- PLAN.md S10 step 4's own example -- the second array
    re-ran the first potential's tasks, found their provenance markers,
    reported "already complete" and exited 0. The `afterok` collect job then
    fired on a results table silently missing an entire potential.

    Asserting that the array range and the selector agree, rather than
    asserting header text, is what stops them drifting apart again.
    """
    import re

    site = _site()
    tasks = [
        Task.create(f"spec-{i}", name, "1.0", {"n": i}, f"/{i}.cif", "abc")
        for name in ("mace-mp-0", "tensornet-matpes-pbe")
        for i in range(3)
    ]
    manifest = Manifest(tasks=tasks)

    seen = set()
    for name in ("mace-mp-0", "tensornet-matpes-pbe"):
        script = generate_sbatch(manifest, site, potential_name=name, workflow="equation_of_state")
        high = int(re.search(r"--array=0-(\d+)", script).group(1))
        assert f"--potential {name}" in script, "task.py cannot disambiguate without this"
        candidates = manifest.tasks_for(name)
        assert high + 1 == len(candidates)
        for index in range(high + 1):
            assert candidates[index].potential_name == name
            seen.add(candidates[index].task_id)

    # Every task in the manifest is reached exactly once across the two arrays.
    assert seen == {t.task_id for t in tasks}


def test_generate_sbatch_offline_discipline_present():
    """PLAN.md S5.1: the self-imposed offline rule must be in every script."""
    site = _site()
    manifest = _manifest(1)
    script = generate_sbatch(manifest, site, potential_name="mace-mp-0", workflow="equation_of_state")
    assert "HF_HUB_OFFLINE=1" in script
    assert "TRANSFORMERS_OFFLINE=1" in script
    # execute/offline.py fails a task on any non-empty proxy var, no_proxy
    # included -- so the script has to unset exactly the set it checks.
    from litbench.execute.offline import PROXY_VARS

    unset_line = next(ln for ln in script.splitlines() if ln.startswith("unset "))
    for var in PROXY_VARS:
        assert var in unset_line, f"{var} is checked by offline.py but never unset"
