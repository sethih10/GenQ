"""PLAN.md S4.5: 'Never report a model error without them. Take a handful of
systems whose MLIP accuracy is independently known (Matbench Discovery
entries) and push them through the entire pipeline.'

`reference_value` is intentionally `None` below. Filling it in requires
pulling a real number from Matbench Discovery (or the cited source) --
inventing a plausible-looking number here would be exactly the "silent
default" PLAN.md S8 forbids, just relocated into a test fixture. Fill these
in during M0/M5 with the actual cited value, not a guess.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel


class PositiveControl(BaseModel):
    structure_id: str
    formula: str
    prototype: str
    spacegroup: int
    lattice_param_angstrom: Optional[float] = None
    observable: str
    reference_source: str
    reference_value: Optional[float] = None
    reference_unit: Optional[str] = None


# TODO(M0/M5): fill lattice_param_angstrom and reference_value from the cited
# source before these are used as regression tests. Do not guess.
POSITIVE_CONTROLS: list[PositiveControl] = [
    PositiveControl(
        structure_id="Si-diamond",
        formula="Si",
        prototype="diamond",
        spacegroup=227,
        observable="B0",
        reference_source="Matbench Discovery (TODO: cite exact entry/version)",
    ),
    PositiveControl(
        structure_id="Cu-fcc",
        formula="Cu",
        prototype="fcc",
        spacegroup=225,
        observable="B0",
        reference_source="Matbench Discovery (TODO: cite exact entry/version)",
    ),
]
