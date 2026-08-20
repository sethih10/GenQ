"""PLAN.md S5.8: the ROCm compatibility gate, `make check-site`. For each
potential in the registry, runs a fixed 3-structure energy/force check on
two targets *inside the same container* -- CPU (reference) vs one MI250X
GCD (production) -- and requires agreement to 1e-4 eV/atom and 1e-3 eV/Angstrom.

The comparison logic (`compare`) is pure numpy and fully testable without
GPU or even torch installed -- see tests/test_check_site.py. `main()` is
the part that actually needs a working calculator on both devices, which
this Triton control-plane environment does not have (no ROCm, no MACE
installed here); it degrades to a clear message rather than pretending to
run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

# PLAN.md S5.8: the tolerance the CPU-vs-GCD comparison must clear.
ENERGY_TOL_EV_PER_ATOM = 1e-4
FORCE_TOL_EV_PER_ANGSTROM = 1e-3


@dataclass
class ComparisonResult:
    structure_label: str
    energy_diff_ev_per_atom: float
    max_force_diff_ev_per_angstrom: float
    passed: bool


def compare(
    structure_label: str,
    n_atoms: int,
    energy_cpu: float,
    energy_gpu: float,
    forces_cpu: np.ndarray,
    forces_gpu: np.ndarray,
) -> ComparisonResult:
    energy_diff = abs(energy_cpu - energy_gpu) / n_atoms
    force_diff = float(np.max(np.abs(np.asarray(forces_cpu) - np.asarray(forces_gpu))))
    passed = energy_diff <= ENERGY_TOL_EV_PER_ATOM and force_diff <= FORCE_TOL_EV_PER_ANGSTROM
    return ComparisonResult(
        structure_label=structure_label,
        energy_diff_ev_per_atom=energy_diff,
        max_force_diff_ev_per_angstrom=force_diff,
        passed=passed,
    )


def run_gate(
    structures: Sequence[tuple[str, int]],
    evaluate_cpu: Callable[[str], tuple[float, np.ndarray]],
    evaluate_gpu: Callable[[str], tuple[float, np.ndarray]],
) -> list[ComparisonResult]:
    """`evaluate_{cpu,gpu}(label) -> (energy, forces)`, both in float64 --
    PLAN.md S5.8: 'do the comparison in float64 on both legs ... otherwise
    fp32 non-associativity produces disagreements at roughly the tolerance
    we care about.' Injected rather than hard-coded so this is testable
    without a real calculator.
    """
    results = []
    for label, n_atoms in structures:
        e_cpu, f_cpu = evaluate_cpu(label)
        e_gpu, f_gpu = evaluate_gpu(label)
        results.append(compare(label, n_atoms, e_cpu, e_gpu, f_cpu, f_gpu))
    return results


def main() -> None:
    """Not runnable from this Triton control-plane session: no ROCm device,
    no MACE installed (env/litbench-rocm.yml is a compute-plane env,
    deliberately not part of this repo's control-plane pyproject.toml).
    Run this on LUMI, inside the litbench-rocm.sif container, per
    PLAN.md S7 M0-B.
    """
    raise NotImplementedError(
        "check_site.main() needs a working MACE calculator on both a CPU and "
        "a ROCm device -- run inside litbench-rocm.sif on LUMI (PLAN.md S7 M0-B), "
        "not from this control-plane environment. The comparison logic above "
        "(compare/run_gate) is unit-testable independently -- see tests/."
    )


if __name__ == "__main__":
    main()
