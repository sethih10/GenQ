"""PLAN.md S5.8: the ROCm compatibility gate, `make check-site`. For each
potential in the registry, runs a fixed 3-structure energy/force check on
two targets *inside the same container* -- CPU (reference) vs one MI250X
GCD (production) -- and requires agreement to 1e-4 eV/atom and 1e-3 eV/Angstrom.

The comparison logic (`compare`) is pure numpy and fully testable without
GPU or even torch installed -- see tests/test_check_site.py. `main()` needs
a working calculator on both devices and therefore only runs inside
`litbench-rocm.sif` on a LUMI node with a GCD allocated; from a control-plane
environment it says so and exits rather than pretending.

Run it as one `dev-g` job doing both legs, which is what PLAN.md S5.8 means
by "LUMI CPU (`small` partition, or **the CPU side of a `dev-g` node**)":
same container, same weights, same process, different kernels. That is the
cleanest possible form of the experiment -- the only variable left is the
device.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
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


# --------------------------------------------------------------------------
# The gate's fixed inputs
# --------------------------------------------------------------------------
#
# Three structures, per PLAN.md S5.8's "fixed 3-structure energy-and-force
# check". The lattice constants are the conventional room-temperature
# experimental values for these textbook prototypes. They are *inputs to a
# numerical agreement test*, not reference values: nothing here is ever
# compared against a published number, only CPU-against-GCD, so no claim
# rests on them. (A reference value that a result is scored against is a
# different thing entirely, lives in `sensitivity/controls.py`, and is
# deliberately still `None` there until it can be cited.)
#
# The rattle matters more than the lattice constant does. A perfect cubic
# crystal has zero forces on every atom by symmetry, which would make the
# 1e-3 eV/A force tolerance vacuous -- both legs would trivially agree on
# zero. Displacing the atoms by a fixed, seeded amount is what makes the
# force half of the gate a real test.
GATE_RATTLE_STDEV_ANGSTROM = 0.05
GATE_RATTLE_SEED = 0

GATE_STRUCTURES: tuple[dict, ...] = (
    {"label": "Si-diamond", "species": ["Si"], "prototype": "diamond", "a": 5.431},
    {"label": "Cu-fcc", "species": ["Cu"], "prototype": "fcc", "a": 3.615},
    {"label": "NaCl-rocksalt", "species": ["Na", "Cl"], "prototype": "rocksalt", "a": 5.640},
)


def build_gate_structures() -> list:
    """Prototype structures, deterministically rattled. Returns pymatgen
    Structures; import is local so this module still imports on a control
    plane without pymatgen."""
    from litbench.resolve.structure import generate_prototype_structure

    rng = np.random.RandomState(GATE_RATTLE_SEED)
    built = []
    for entry in GATE_STRUCTURES:
        structure = generate_prototype_structure(
            entry["species"], entry["prototype"], entry["a"]
        )
        displacements = rng.normal(0.0, GATE_RATTLE_STDEV_ANGSTROM, size=(len(structure), 3))
        for index, displacement in enumerate(displacements):
            # One site at a time: `translate_sites` broadcasts a single
            # vector across the indices it is given, so handing it the whole
            # (N, 3) array displaces every site by the entire array.
            structure.translate_sites(
                [index], displacement, frac_coords=False, to_unit_cell=False
            )
        built.append((entry["label"], structure))
    return built


def _evaluator(potential, device: str, structures: dict) -> Callable[[str], tuple]:
    """A `(label) -> (energy, forces)` closure over one device's calculator.

    PLAN.md S5.8: "Do the comparison in float64 on both legs for the
    reference check" -- `default_dtype="float64"` is passed explicitly on
    both, not inherited from a default that could differ per device.
    """
    from ase.calculators.calculator import all_changes  # noqa: F401  (import check)
    from pymatgen.io.ase import AseAtomsAdaptor

    from litbench.compile.to_ase import calculator_config
    from litbench.execute.calculator import build_calculator

    config = calculator_config(potential, device=device, default_dtype="float64")
    calculator = build_calculator(config)

    def evaluate(label: str):
        atoms = AseAtomsAdaptor.get_atoms(structures[label])
        atoms.calc = calculator
        energy = float(atoms.get_potential_energy())
        forces = np.asarray(atoms.get_forces(), dtype=np.float64)
        return energy, forces

    return evaluate


def gate_potential(potential, verbose: bool = True) -> list[ComparisonResult]:
    """Run the two-leg check for one potential. Raises on a device that
    isn't there -- a gate that silently skips its GPU leg is worse than no
    gate (PLAN.md S5.8)."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "no ROCm device visible to torch. The S5.8 gate compares CPU "
            "against one MI250X GCD; run this inside an allocation that has a "
            "GCD (`srun --partition=dev-g --gpus-per-node=1 ...`), not on a "
            "login node."
        )

    built = build_gate_structures()
    structures = dict(built)
    labels_and_sizes = [(label, len(structure)) for label, structure in built]

    if verbose:
        print(f"potential: {potential.name} {potential.version}")
        print(f"  weights : {potential.weights_path}")
        print(f"  sha256  : {potential.weights_sha256}")
        print(f"  device  : cpu (reference) vs {torch.cuda.get_device_name(0)}")
        print(f"  dtype   : float64 on both legs (PLAN.md S5.8)")

    # PLAN.md S5.8's bypass rule cuts both ways: `calculator_config` refuses a
    # potential whose rocm_status is not `passed`, which is exactly what this
    # function is trying to establish. Evaluate against a copy marked
    # `passed` so the gate can run, while the registry entry that the rest of
    # the pipeline sees stays untouched until the gate says so.
    from litbench.potentials.registry import RocmStatus

    candidate = potential.model_copy(update={"rocm_status": RocmStatus.PASSED})

    evaluate_cpu = _evaluator(candidate, "cpu", structures)
    evaluate_gpu = _evaluator(candidate, "cuda", structures)
    return run_gate(labels_and_sizes, evaluate_cpu, evaluate_gpu)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PLAN.md S5.8 ROCm compatibility gate")
    parser.add_argument(
        "--registry",
        type=Path,
        required=True,
        help="potentials registry JSON written by `make fetch-weights`",
    )
    parser.add_argument(
        "--potential",
        action="append",
        default=None,
        help="potential name to gate; repeatable. Defaults to every entry in the registry.",
    )
    parser.add_argument(
        "--json-out", type=Path, default=None, help="write the full result table here"
    )
    parser.add_argument(
        "--update-registry",
        action="store_true",
        help="write the pass/fail outcome back into the registry's rocm_status",
    )
    args = parser.parse_args(argv)

    from litbench.potentials.registry import PotentialRegistry, RocmStatus

    registry = PotentialRegistry.load(args.registry)
    if not registry.potentials:
        print(f"no potentials in {args.registry} -- run `make fetch-weights`", file=sys.stderr)
        return 2

    names = args.potential or sorted(registry.potentials)
    report: dict[str, dict] = {}
    all_passed = True

    for name in names:
        potential = registry.get(name)
        try:
            results = gate_potential(potential)
        except Exception as exc:
            # The gate did not run. That is NOT the same as the potential
            # disagreeing between CPU and GCD, and conflating the two is a
            # fabricated verdict: no GCD allocated, missing weights, an
            # ImportError, or a bad checksum would all get recorded as
            # "unsupported on ROCm", and `Potential.is_runnable()` would then
            # exclude the potential from every future run on the strength of
            # an infrastructure hiccup. PLAN.md S5.8 wants that mark to mean
            # "this force field is subtly wrong on ROCm" and nothing else.
            #
            # So: leave the status alone (UNTESTED stays UNTESTED, PASSED
            # stays PASSED), say loudly what happened, and exit non-zero.
            print(f"\n{name}: the gate could NOT RUN: {exc}", file=sys.stderr)
            print(
                f"  leaving rocm_status={potential.rocm_status.value} unchanged -- "
                "an infrastructure failure is not a physics verdict (PLAN.md S5.8)",
                file=sys.stderr,
            )
            report[name] = {
                "gate_ran": False,
                "passed": None,
                "error": str(exc),
                "rocm_status": potential.rocm_status.value,
                "structures": [],
            }
            all_passed = False
            continue

        passed = all(r.passed for r in results)
        all_passed = all_passed and passed
        report[name] = {
            "gate_ran": True,
            "passed": passed,
            "energy_tol_ev_per_atom": ENERGY_TOL_EV_PER_ATOM,
            "force_tol_ev_per_angstrom": FORCE_TOL_EV_PER_ANGSTROM,
            "structures": [asdict(r) for r in results],
        }

        print()
        for r in results:
            verdict = "PASS" if r.passed else "FAIL"
            print(
                f"  {verdict}  {r.structure_label:<16} "
                f"dE={r.energy_diff_ev_per_atom:.3e} eV/atom  "
                f"dF={r.max_force_diff_ev_per_angstrom:.3e} eV/A"
            )
        print(
            f"  tolerances: {ENERGY_TOL_EV_PER_ATOM:.0e} eV/atom, "
            f"{FORCE_TOL_EV_PER_ANGSTROM:.0e} eV/A"
        )
        print(f"  {name}: {'PASSED' if passed else 'FAILED'} the S5.8 gate")

        if args.update_registry:
            registry.register(
                potential.model_copy(
                    update={
                        "rocm_status": RocmStatus.PASSED
                        if passed
                        else RocmStatus.UNSUPPORTED_ON_ROCM,
                        "notes": None
                        if passed
                        else "failed the S5.8 CPU-vs-GCD gate; excluded from runs",
                    }
                )
            )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2))
        print(f"\nwrote {args.json_out}")

    if args.update_registry:
        registry.save(args.registry)
        print(f"updated rocm_status in {args.registry}")

    print("\nrecord these numbers in NOTES/rocm-compat.md (PLAN.md S5.8)")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
