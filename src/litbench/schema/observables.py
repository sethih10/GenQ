"""Observable types and the canonical unit table.

PLAN.md S8: "Units are pint.Quantity everywhere. eV/atom vs eV/f.u. vs
kJ/mol will otherwise cost a week at the worst possible moment." This table
is the one place that decides what "canonical" means for each observable;
`validate/units.py` is what enforces it.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel

from litbench.schema.spec import SourceTag

ObservableName = Literal[
    "lattice_a",
    "lattice_b",
    "lattice_c",
    "lattice_alpha",
    "lattice_beta",
    "lattice_gamma",
    "V0",
    "B0",
    "B1",
    "C11",
    "C12",
    "C44",
    "formation_energy_per_atom",
    "phonon_frequency",
]

# PLAN.md S1: in-scope observables only. Canonical units chosen so that a
# converted value can be compared across papers without re-deriving the
# conversion every time. See PLAN.md S9: tolerance bands per observable are
# a separate, later decision (score/metrics.py) -- this table is only units.
CANONICAL_UNITS: dict[ObservableName, str] = {
    "lattice_a": "angstrom",
    "lattice_b": "angstrom",
    "lattice_c": "angstrom",
    "lattice_alpha": "degree",
    "lattice_beta": "degree",
    "lattice_gamma": "degree",
    # Per *atom*, not per cell: a 2-atom primitive and an 8-atom conventional
    # cell of the same material must give the same V0, or the number is not
    # comparable across papers that chose different cells. PLAN.md S10's
    # worked example writes it `angstrom**3/atom` for exactly this reason.
    "V0": "angstrom ** 3 / atom",
    "B0": "GPa",
    "B1": "dimensionless",
    "C11": "GPa",
    "C12": "GPa",
    "C44": "GPa",
    "formation_energy_per_atom": "eV / atom",
    "phonon_frequency": "THz",
}


def canonical_unit(name: str) -> Optional[str]:
    return CANONICAL_UNITS.get(name)


class ObservableRecord(BaseModel):
    """One `(observable, value, uncertainty, unit)` tuple, per PLAN.md S0."""

    name: ObservableName
    value: Optional[float] = None
    unit: Optional[str] = None
    uncertainty: Optional[float] = None
    source: SourceTag = SourceTag.MISSING
    evidence: Optional[str] = None
