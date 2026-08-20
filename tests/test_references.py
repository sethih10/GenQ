import pytest

from litbench.compile.protocol import ChosenBy, ProtocolLock, ProtocolParam
from litbench.compile.references import (
    ElementalReference,
    ReferenceMismatchError,
    formation_energy,
)
from litbench.potentials.registry import Potential, RocmStatus


def _potential(name="mace-mp-0") -> Potential:
    return Potential(
        name=name,
        version="1.0",
        training_functional="PBE",
        weights_path="/fake/path.model",
        weights_sha256="deadbeef",
        rocm_status=RocmStatus.PASSED,
    )


def _protocol(workflow="equation_of_state") -> ProtocolLock:
    return ProtocolLock(workflow=workflow, params={"n_volume_points": ProtocolParam(value=7, chosen_by=ChosenBy.PAPER)})


def test_matched_potential_and_protocol_computes_formation_energy():
    potential = _potential()
    protocol = _protocol()
    references = {
        "Na": ElementalReference(element="Na", potential_name="mace-mp-0", protocol_workflow="equation_of_state", energy_per_atom_eV=-1.3),
        "Cl": ElementalReference(element="Cl", potential_name="mace-mp-0", protocol_workflow="equation_of_state", energy_per_atom_eV=-1.7),
    }
    e_f = formation_energy(-3.5, {"Na": 1, "Cl": 1}, references, potential, protocol)
    assert e_f == pytest.approx(-3.5 - (-1.3 - 1.7) / 2)


def test_mismatched_potential_raises():
    potential = _potential("mace-mp-0")
    protocol = _protocol()
    references = {
        "Si": ElementalReference(element="Si", potential_name="chgnet", protocol_workflow="equation_of_state", energy_per_atom_eV=-5.0),
    }
    with pytest.raises(ReferenceMismatchError):
        formation_energy(-4.0, {"Si": 1}, references, potential, protocol)


def test_mismatched_protocol_raises():
    potential = _potential()
    protocol = _protocol()
    references = {
        "Si": ElementalReference(element="Si", potential_name="mace-mp-0", protocol_workflow="elastic", energy_per_atom_eV=-5.0),
    }
    with pytest.raises(ReferenceMismatchError):
        formation_energy(-4.0, {"Si": 1}, references, potential, protocol)


def test_missing_reference_raises_keyerror():
    potential = _potential()
    protocol = _protocol()
    with pytest.raises(KeyError):
        formation_energy(-4.0, {"Si": 1}, {}, potential, protocol)
