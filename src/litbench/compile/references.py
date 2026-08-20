"""PLAN.md S4.2: 'Never mix methods across a reference subtraction.' This is
the only module allowed to construct a reference energy (S3 repo layout:
'No other module may construct a reference energy.') The rule is enforced
here as a runtime check, not left as a convention someone has to remember.
"""

from __future__ import annotations

from typing import Callable

from pydantic import BaseModel

from litbench.compile.protocol import ProtocolLock
from litbench.potentials.registry import Potential


class ReferenceMismatchError(ValueError):
    """Raised when a reference energy would be computed with a different
    potential or protocol than the target it's subtracted from."""


class ElementalReference(BaseModel):
    element: str
    potential_name: str
    protocol_workflow: str
    energy_per_atom_eV: float


def compute_elemental_reference(
    element: str,
    potential: Potential,
    protocol: ProtocolLock,
    energy_fn: Callable[[str, Potential, ProtocolLock], float],
) -> ElementalReference:
    """`energy_fn` is injected rather than this module importing an ASE/MLIP
    calculator directly, so this module -- which runs during scoring, on
    the control plane -- stays free of compute-plane dependencies. It
    enforces the invariant; the actual energy evaluation happens wherever
    the calculator lives (execute/, on the compute plane)."""
    energy = energy_fn(element, potential, protocol)
    return ElementalReference(
        element=element,
        potential_name=potential.name,
        protocol_workflow=protocol.workflow,
        energy_per_atom_eV=energy,
    )


def formation_energy(
    target_energy_per_atom_eV: float,
    target_composition: dict[str, int],
    references: dict[str, ElementalReference],
    potential: Potential,
    protocol: ProtocolLock,
) -> float:
    """The only sanctioned formation-energy computation. Raises
    ReferenceMismatchError if any reference was computed with a different
    potential or protocol than the target -- PLAN.md S4.2's rule, enforced
    rather than merely documented."""
    n_atoms = sum(target_composition.values())
    if n_atoms == 0:
        raise ValueError("empty composition")
    ref_energy_per_atom = 0.0
    for element, count in target_composition.items():
        if element not in references:
            raise KeyError(f"no reference state computed for element '{element}'")
        ref = references[element]
        if ref.potential_name != potential.name:
            raise ReferenceMismatchError(
                f"reference for {element} was computed with potential "
                f"'{ref.potential_name}', target uses '{potential.name}' -- "
                "PLAN.md S4.2: MLIP targets get MLIP references, always"
            )
        if ref.protocol_workflow != protocol.workflow:
            raise ReferenceMismatchError(
                f"reference for {element} was computed under protocol "
                f"'{ref.protocol_workflow}', target uses '{protocol.workflow}'"
            )
        ref_energy_per_atom += (count / n_atoms) * ref.energy_per_atom_eV
    return target_energy_per_atom_eV - ref_energy_per_atom
