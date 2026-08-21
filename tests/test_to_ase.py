"""compile/to_ase.py -- CLAUDE.md's control-plane gap #8, closed.

`calculator_config` is the gate between the registry and anything that runs.
Two of PLAN.md's standing rules pass through it, and both are refusals rather
than computations, which is why they are worth a test:

- S5.8: "No potential runs on LUMI until it passes the gate."
- S5.1: a task crossing to the compute plane needs a *local path* to
  pre-downloaded weights.
"""

from __future__ import annotations

import pytest

from litbench.compile.to_ase import CalculatorConfig, calculator_config
from litbench.potentials.registry import Potential, RocmStatus


def _potential(**kw) -> Potential:
    base = dict(
        name="mace-mp-0",
        version="medium-2023-12-03",
        training_functional="PBE/PBE+U (MPtrj)",
        weights_path="/project/x/mace.model",
        weights_sha256="abc123",
        rocm_status=RocmStatus.PASSED,
    )
    base.update(kw)
    return Potential(**base)


def test_a_gated_potential_produces_a_config():
    config = calculator_config(_potential(), device="cuda")
    assert isinstance(config, CalculatorConfig)
    assert config.potential_name == "mace-mp-0"
    assert config.weights_path == "/project/x/mace.model"
    assert config.device == "cuda"
    assert config.default_dtype == "float64"


@pytest.mark.parametrize(
    "status",
    [RocmStatus.UNTESTED, RocmStatus.FAILED, RocmStatus.UNSUPPORTED_ON_ROCM],
)
def test_an_ungated_potential_is_refused(status):
    """PLAN.md S5.8: a potential that has not passed is "excluded from runs.
    It is not quietly run anyway with a caveat in a footnote -- a
    silently-wrong force field ... would masquerade as model error forever."
    """
    with pytest.raises(ValueError, match="S5.8"):
        calculator_config(_potential(rocm_status=status), device="cuda")


@pytest.mark.parametrize("missing", ["weights_path", "weights_sha256"])
def test_unfetched_weights_are_refused(missing):
    with pytest.raises(ValueError, match="fetch-weights"):
        calculator_config(_potential(**{missing: None}), device="cpu")


def test_dtype_is_explicit_and_overridable():
    """Production may run fp32 once measured (S5.8), but which one was used
    has to be recoverable from provenance -- so it is a field, not a default
    buried in the calculator."""
    assert calculator_config(_potential(), "cpu", default_dtype="float32").default_dtype == "float32"


def test_cueq_flag_is_carried_from_the_registry():
    """S5.8: recorded so that "a throughput comparison never silently mixes an
    accelerated and unaccelerated run"."""
    assert calculator_config(_potential(cueq_enabled=False), "cuda").cueq_enabled is False


def test_structure_to_atoms_roundtrips():
    pytest.importorskip("pymatgen")
    pytest.importorskip("ase")
    from pymatgen.core import Lattice, Structure

    from litbench.compile.to_ase import structure_to_atoms

    structure = Structure.from_spacegroup("Fd-3m", Lattice.cubic(5.43), ["Si"], [[0, 0, 0]])
    atoms = structure_to_atoms(structure)
    assert len(atoms) == len(structure)
    assert set(atoms.get_chemical_symbols()) == {"Si"}
    assert abs(atoms.get_volume() - structure.volume) < 1e-6
