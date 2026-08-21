"""Loader for site/*.yaml. PLAN.md S5.6: 'Nothing cluster-specific goes in
src/. One YAML per cluster under site/ ... nothing site-specific in src/,
even with one site.'

Every value jobgen.py needs -- account, partition names, GCD count, core
count, container path, walltime defaults -- comes from here. If a literal
partition name or path shows up in execute/jobgen.py instead of in a loaded
SiteConfig, that is the S5.6 violation the plan explicitly warns about.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel


class PartitionNames(BaseModel):
    debug: str  # e.g. "dev-g" -- smoke tests and the S5.8 gate only
    small: str  # e.g. "small-g" -- where nearly all production tasks belong
    full: str  # e.g. "standard-g" -- whole-node only, billed as a whole node
    # The CPU side. PLAN.md S5.2's point about not billing for what you do not
    # use cuts both ways: a collect job is JSON wrangling, and sending it to a
    # GPU partition wastes a GCD just as surely as putting a 1-GCD task on
    # standard-g wastes seven. S5.8's reference leg is also a CPU job.
    cpu_small: Optional[str] = None  # e.g. "small"
    cpu_debug: Optional[str] = None  # e.g. "debug"


class SiteConfig(BaseModel):
    name: str
    account: str
    partitions: PartitionNames
    gcds_per_node: int
    cpus_per_gcd: int
    mem_per_gcd_gb: int
    project_root: str
    scratch_root: str
    container_path: str
    model_cache: str
    # PLAN.md S5.5/S5.7: the container image identifier that every provenance
    # record carries. Optional on the model so a site YAML can exist before
    # its image has been built; a run without one is not reportable.
    image_identifier: Optional[str] = None
    # PLAN.md S5.7: "litbench itself is bind-mounted from /project, not baked
    # into the image. A code change must not require an image rebuild."
    code_root: Optional[str] = None
    module_use: list[str] = []
    module_load: list[str] = []
    walltime_defaults: dict[str, str] = {}
    # PLAN.md S5.6: "Nothing cluster-specific goes in src/." That includes the
    # container runtime's name and the interpreter path *inside* the image --
    # both were literals in execute/jobgen.py, so a rebuilt image with a
    # different venv prefix would have broken every generated script with no
    # site-YAML knob to fix it.
    container_runtime: str = "singularity"
    container_python: str = "python"
    default_walltime: str = "00:30:00"
    # PLAN.md S5.1's offline rule, and whether this site's compute nodes can
    # actually reach the internet. This is a *measured property of the site*,
    # not a per-command preference -- which is why it belongs here and not as
    # a flag someone remembers to pass. `litbench bench-quick` set it
    # correctly and `litbench submit` did not, so the same run directory
    # succeeded through one path and failed the offline self-test through the
    # other. S5.6: "Nothing cluster-specific goes in src/."
    #
    # Leaving it False is the safe default: the task then FAILS if it finds a
    # route out, which is the right behaviour at a site that claims isolation.
    # Setting it True does not relax the discipline -- proxies stay unset and
    # HF_HUB_OFFLINE=1 still turns a cache miss into a loud failure -- it only
    # records reachability in provenance instead of aborting over it.
    compute_plane_network_reachable: bool = False

    @classmethod
    def load(cls, path: Path | str) -> "SiteConfig":
        data = yaml.safe_load(Path(path).read_text())
        return cls.model_validate(data)
