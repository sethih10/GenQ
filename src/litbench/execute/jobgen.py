"""BenchmarkSpec set -> sbatch array scripts. PLAN.md S5.2: 'jobgen.py must
refuse to emit a standard-g script for a job requesting fewer than 8 GCDs,
unless explicitly overridden in the site YAML.' That guardrail is the one
piece of this module that matters most -- it is what stops a single-GCD
task from silently billing a whole 8-GCD node.
"""

from __future__ import annotations

import os
from typing import Optional

from litbench.execute.manifest import Manifest
from litbench.site_config import SiteConfig


class PartitionGuardrailError(ValueError):
    """Raised when a job would bill a whole node for a fraction of it."""


def choose_partition(gcds_requested: int, site: SiteConfig, allow_full_node: bool = False) -> str:
    if gcds_requested >= site.gcds_per_node or allow_full_node:
        return site.partitions.full
    return site.partitions.small


def _container_prelude(site: SiteConfig) -> str:
    """The lines every generated script shares: the S5.1 offline discipline,
    the bind mounts, and the bind-mounted code path.

    PLAN.md S5.7: "litbench itself is bind-mounted from /project, not baked
    into the image. A code change must not require an image rebuild --
    otherwise nobody will rebuild, and everyone will start pip-installing
    into the container at runtime, which defeats the whole arrangement."
    """
    module_use_lines = "\n".join(f"module use {p}" for p in site.module_use)
    module_load_line = f"module load {' '.join(site.module_load)}" if site.module_load else ""
    image_line = (
        f"export LITBENCH_IMAGE_IDENTIFIER={site.image_identifier}"
        if site.image_identifier
        else "# WARNING: site YAML has no image_identifier -- results will not be reportable (PLAN.md S5.7)"
    )
    return f"""export HF_HOME={site.model_cache}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy NO_PROXY   # PLAN.md S5.1: enforce our own offline rule
{image_line}

{module_use_lines}
{module_load_line}"""


def _bind_flags(site: SiteConfig) -> str:
    """Bind every root the job will touch, and its realpath alongside it.

    On LUMI `/users/$USER` is a symlink into `/pfs/lustrepN/users/$USER`, and
    the two spellings are not interchangeable inside a container: singularity
    resolves the *source* of a bind but creates the destination literally, so
    a manifest that records one spelling while the job binds the other fails
    with "structure_path does not exist on the compute plane". Binding both is
    cheap and removes a whole class of confusing failure.
    """
    binds: list[str] = [site.project_root, site.scratch_root]
    if site.code_root:
        binds.append(site.code_root)
    expanded: list[str] = []
    for path in binds:
        expanded.append(path)
        real = os.path.realpath(path)
        if real != path:
            expanded.append(real)
    return " ".join(f"--bind {p}:{p}" for p in dict.fromkeys(expanded))


def _pythonpath(site: SiteConfig) -> str:
    # The container ships the science stack; litbench itself comes from the
    # bind-mounted checkout (S5.7). SINGULARITYENV_ is how a variable gets
    # into the container's environment from outside it.
    if not site.code_root:
        return ""
    return f"export SINGULARITYENV_PYTHONPATH={site.code_root}/src\n"


def generate_sbatch(
    manifest: Manifest,
    site: SiteConfig,
    potential_name: str,
    workflow: str,
    job_name: str = "litbench",
    partition_override: Optional[str] = None,
    allow_full_node: bool = False,
    manifest_path: str = "manifest.json",
    project_results: Optional[str] = None,
    # None means "ask the site" (S5.6). An explicit True/False still wins, for
    # the case where you deliberately want the stricter or looser behaviour on
    # one run -- but nobody has to remember, and `submit` and `bench-quick`
    # can no longer disagree about the same cluster.
    allow_reachable_network: Optional[bool] = None,
) -> str:
    """Render one sbatch array script covering all of `manifest`'s tasks for
    `potential_name`. Every task in the array must request the same number
    of GCDs -- PLAN.md S5.2: 'group by resource profile ... jobgen.py bins
    tasks by estimated cost' happens before this function, not inside it.
    """
    # Same selector execute/task.py indexes into -- see Manifest.tasks_for for
    # why these two agreeing is load-bearing rather than tidy.
    tasks = manifest.tasks_for(potential_name)
    if not tasks:
        raise ValueError(f"no tasks for potential '{potential_name}' in manifest")

    gcds_requested = tasks[0].gcds_requested
    if any(t.gcds_requested != gcds_requested for t in tasks):
        raise ValueError(
            "generate_sbatch expects one gcds_requested value per array; "
            "bin tasks by resource profile first (PLAN.md S5.2)"
        )

    partition = partition_override or choose_partition(gcds_requested, site, allow_full_node)

    if (
        partition == site.partitions.full
        and gcds_requested < site.gcds_per_node
        and not allow_full_node
    ):
        raise PartitionGuardrailError(
            f"refusing to emit a '{site.partitions.full}' script for a "
            f"{gcds_requested}-GCD task -- PLAN.md S5.2: '{site.partitions.full}' bills "
            f"the whole {site.gcds_per_node}-GCD node regardless of what you use. "
            "Pass allow_full_node=True only for a deliberate >=node-worth batch."
        )

    walltime = site.walltime_defaults.get(workflow, site.default_walltime)
    project_results_flag = (
        f" \\\n       --project-results {project_results}" if project_results else ""
    )
    network_flag = (
        " \\\n       --allow-reachable-network"
        if (
            site.compute_plane_network_reachable
            if allow_reachable_network is None
            else allow_reachable_network
        )
        else ""
    )

    return f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --account={site.account}
#SBATCH --partition={partition}
#SBATCH --array=0-{len(tasks) - 1}
#SBATCH --gpus-per-node={gcds_requested}
#SBATCH --cpus-per-task={site.cpus_per_gcd * gcds_requested}
#SBATCH --mem={site.mem_per_gcd_gb * gcds_requested}G
#SBATCH --time={walltime}
#SBATCH --output=%x-%A_%a.out

set -euo pipefail

{_container_prelude(site)}
{_pythonpath(site)}
srun {site.container_runtime} exec {_bind_flags(site)} \\
     {site.container_path} \\
     {site.container_python} -m litbench.execute.task \\
       --manifest {manifest_path} \\
       --potential {potential_name} \\
       --task-index $SLURM_ARRAY_TASK_ID \\
       --scratch {site.scratch_root}{project_results_flag}{network_flag}
"""


def generate_collect_sbatch(
    site: SiteConfig,
    array_job_id: str,
    job_name: str = "litbench-collect",
    manifest_path: str = "manifest.json",
    out_csv: str = "results.csv",
) -> str:
    """PLAN.md S5.3: 'sweep array -> collect --dependency=afterok:<arrayjobid>'.

    Runs on the CPU side: collection is JSON wrangling, so asking for a GCD
    to do it would waste one (S5.2 is about not billing for what you don't
    use, and that cuts both ways).
    """
    return f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --account={site.account}
#SBATCH --partition={site.partitions.cpu_small or site.partitions.small}
#SBATCH --dependency=afterok:{array_job_id}
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:15:00
#SBATCH --output=%x-%j.out

set -euo pipefail

{_container_prelude(site)}
{_pythonpath(site)}
{site.container_runtime} exec {_bind_flags(site)} \\
     {site.container_path} \\
     {site.container_python} -m litbench.execute.collect \\
       --manifest {manifest_path} \\
       --results {site.scratch_root}/results \\
       --out {out_csv}
"""


def generate_smoke_sbatch(
    site: SiteConfig,
    job_name: str = "litbench-offline-selftest",
    n_tasks: int = 4,
    allow_reachable_network: Optional[bool] = None,
    gpu: bool = False,
) -> str:
    """PLAN.md S7 M0-C: "Run a job with HF_HUB_OFFLINE=1 and the proxies
    unset, including the assert-network-fails self-test from S5.1" and
    "Submit a trivial 4-task sbatch --array on small-g with an afterok
    collect job."

    Deliberately runs no MLIP: this array exists to test the *spine* -- the
    offline discipline, the container, the bind mounts, the array, and the
    afterok dependency -- so that when a real job fails later, the spine is
    already known good.

    And because it runs no MLIP it asks for no GCD. `gpu=True` forces one for
    the case where you specifically want to prove the spine works on the GPU
    partition the production arrays use; the default does not, since burning
    GCD-hours on a job that only reads environment variables is the same waste
    S5.2 is about.
    """
    reachable = (
        site.compute_plane_network_reachable
        if allow_reachable_network is None
        else allow_reachable_network
    )
    network_flag = " --allow-reachable-network" if reachable else ""
    walltime = site.walltime_defaults.get("smoke_test", site.default_walltime)
    if gpu:
        partition = site.partitions.small
        resources = (
            f"#SBATCH --gpus-per-node=1\n"
            f"#SBATCH --cpus-per-task={site.cpus_per_gcd}\n"
            f"#SBATCH --mem={site.mem_per_gcd_gb}G"
        )
    else:
        partition = site.partitions.cpu_small or site.partitions.small
        resources = "#SBATCH --ntasks=1\n#SBATCH --cpus-per-task=1\n#SBATCH --mem=2G"
    return f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --account={site.account}
#SBATCH --partition={partition}
#SBATCH --array=0-{n_tasks - 1}
{resources}
#SBATCH --time={walltime}
#SBATCH --output=%x-%A_%a.out

set -euo pipefail

{_container_prelude(site)}
{_pythonpath(site)}
srun {site.container_runtime} exec {_bind_flags(site)} \\
     {site.container_path} \\
     {site.container_python} -m litbench.execute.offline --json{network_flag}
"""
