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

import yaml
from pydantic import BaseModel


class PartitionNames(BaseModel):
    debug: str  # e.g. "dev-g" -- smoke tests and the S5.8 gate only
    small: str  # e.g. "small-g" -- where nearly all production tasks belong
    full: str  # e.g. "standard-g" -- whole-node only, billed as a whole node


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
    module_use: list[str] = []
    module_load: list[str] = []
    walltime_defaults: dict[str, str] = {}

    @classmethod
    def load(cls, path: Path | str) -> "SiteConfig":
        data = yaml.safe_load(Path(path).read_text())
        return cls.model_validate(data)
