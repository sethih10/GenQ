"""BenchmarkSpec set -> sbatch array scripts. PLAN.md S5.2: 'jobgen.py must
refuse to emit a standard-g script for a job requesting fewer than 8 GCDs,
unless explicitly overridden in the site YAML.' That guardrail is the one
piece of this module that matters most -- it is what stops a single-GCD
task from silently billing a whole 8-GCD node.
"""

from __future__ import annotations

from typing import Optional

from litbench.execute.manifest import Manifest
from litbench.site_config import SiteConfig


class PartitionGuardrailError(ValueError):
    """Raised when a job would bill a whole node for a fraction of it."""


def choose_partition(gcds_requested: int, site: SiteConfig, allow_full_node: bool = False) -> str:
    if gcds_requested >= site.gcds_per_node or allow_full_node:
        return site.partitions.full
    return site.partitions.small


def generate_sbatch(
    manifest: Manifest,
    site: SiteConfig,
    potential_name: str,
    workflow: str,
    job_name: str = "litbench",
    partition_override: Optional[str] = None,
    allow_full_node: bool = False,
) -> str:
    """Render one sbatch array script covering all of `manifest`'s tasks for
    `potential_name`. Every task in the array must request the same number
    of GCDs -- PLAN.md S5.2: 'group by resource profile ... jobgen.py bins
    tasks by estimated cost' happens before this function, not inside it.
    """
    tasks = [t for t in manifest.tasks if t.potential_name == potential_name]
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

    walltime = site.walltime_defaults.get(workflow, "00:30:00")
    module_use_lines = "\n".join(f"module use {p}" for p in site.module_use)
    module_load_line = f"module load {' '.join(site.module_load)}" if site.module_load else ""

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

export HF_HOME={site.model_cache}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY   # PLAN.md S5.1: enforce our own offline rule

{module_use_lines}
{module_load_line}

srun singularity exec \\
     --bind {site.project_root}:{site.project_root} \\
     --bind {site.scratch_root}:{site.scratch_root} \\
     {site.container_path} \\
     python -m litbench.execute.task \\
       --manifest manifest.json \\
       --task-index $SLURM_ARRAY_TASK_ID \\
       --scratch {site.scratch_root}
"""


def generate_collect_sbatch(
    site: SiteConfig, array_job_id: str, job_name: str = "litbench-collect"
) -> str:
    """PLAN.md S5.3: 'sweep array -> collect --dependency=afterok:<arrayjobid>'."""
    return f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --account={site.account}
#SBATCH --partition={site.partitions.small}
#SBATCH --dependency=afterok:{array_job_id}
#SBATCH --time=00:15:00
#SBATCH --output=%x-%j.out

set -euo pipefail
python -m litbench.execute.collect --manifest manifest.json --results {site.scratch_root}/results
"""
