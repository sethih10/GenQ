"""BenchmarkSpec -> ASE Atoms + calculator config. PLAN.md S0: 'the
extractor's output type ... must deserialise into an ASE Atoms object + a
calculator config ... If it doesn't compile and run, the extraction
failed.'

This module builds the Atoms object and describes the calculator; it does
NOT instantiate a calculator (no torch import here). Loading actual MLIP
weights onto a device is a compute-plane action (PLAN.md S5.1) that happens
inside execute/task.py, using the CalculatorConfig this module produces.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel

from litbench.potentials.registry import Potential

try:
    from pymatgen.io.ase import AseAtomsAdaptor

    _HAVE_PYMATGEN = True
except ImportError:  # pragma: no cover - exercised only without the 'resolve' extra
    _HAVE_PYMATGEN = False

if TYPE_CHECKING:
    from ase import Atoms as AtomsType
    from pymatgen.core import Structure as StructureType


class CalculatorConfig(BaseModel):
    """Everything execute/task.py needs to instantiate an ASE calculator on
    the compute plane, and nothing it needs to fetch. PLAN.md S5.1: a task
    crossing into the compute plane must be fully self-contained -- a spec,
    a resolved CIF, and a *local path* to pre-downloaded weights."""

    potential_name: str
    potential_version: str
    weights_path: str
    weights_sha256: str
    device: str  # "cpu" or "cuda"/"rocm" per site config; never resolved here
    cueq_enabled: bool = False
    # PLAN.md S5.8: "Do the comparison in float64 on both legs for the
    # reference check. Otherwise fp32 non-associativity produces
    # disagreements at roughly the tolerance we care about ... Production can
    # then run fp32/fp64 as measured." Explicit rather than left to the
    # calculator's default, because which one was used has to be recoverable
    # from provenance -- it is worth about the tolerance of the S5.8 gate.
    default_dtype: str = "float64"


def structure_to_atoms(structure: "StructureType") -> "AtomsType":
    if not _HAVE_PYMATGEN:
        raise ImportError(
            "pymatgen/ase are required for structure_to_atoms; install the "
            "'resolve' extra: uv sync --extra resolve"
        )
    return AseAtomsAdaptor.get_atoms(structure)


def calculator_config(
    potential: Potential, device: str, default_dtype: str = "float64"
) -> CalculatorConfig:
    if potential.weights_path is None or potential.weights_sha256 is None:
        raise ValueError(
            f"potential '{potential.name}' has no fetched, checksummed weights -- "
            "run `make fetch-weights` (potentials/fetch.py) first, per PLAN.md S5.1"
        )
    if not potential.is_runnable():
        raise ValueError(
            f"potential '{potential.name}' has rocm_status={potential.rocm_status.value}, "
            "not 'passed' -- PLAN.md S5.8: no potential runs until it clears the gate"
        )
    return CalculatorConfig(
        potential_name=potential.name,
        potential_version=potential.version,
        weights_path=potential.weights_path,
        weights_sha256=potential.weights_sha256,
        device=device,
        cueq_enabled=potential.cueq_enabled,
        default_dtype=default_dtype,
    )
