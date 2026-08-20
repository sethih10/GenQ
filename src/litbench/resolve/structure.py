"""Structure resolution. PLAN.md S7 M3: 'the highest-risk component and it
caps the ceiling of the entire project.'

Two things live here right now:

1. `generate_prototype_structure` -- cubic elemental/binary prototypes built
   straight from a spacegroup + one lattice parameter. This is the entire
   structure-resolution need for M0.5 (S7 M0.5: 'cubic elemental structures
   make resolution trivially checkable'), and needs no network call.
2. `dedupe_candidates` -- StructureMatcher-based deduplication with the
   refuse-on-ambiguity rule from S7 M3. Works on any list of candidate
   Structures, however they were obtained.

What is deliberately NOT here yet: the actual OPTIMADE / Materials Project
query path (S7 M3 step 1's "CIF in SI -> database ID -> OPTIMADE query").
That needs network access and API keys and is real M3 work, not something to
stub with a fake network call. `resolve_from_database` below is the
interface it will fill.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

try:
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Lattice, Structure

    _HAVE_PYMATGEN = True
except ImportError:  # pragma: no cover - exercised only without the 'resolve' extra
    _HAVE_PYMATGEN = False

if TYPE_CHECKING:
    from pymatgen.core import Structure as StructureType


def _require_pymatgen() -> None:
    if not _HAVE_PYMATGEN:
        raise ImportError(
            "pymatgen is required for structure resolution; install the "
            "'resolve' extra: uv sync --extra resolve"
        )


# Cubic prototypes only, matching v0 scope (PLAN.md S1: crystalline
# inorganic solids). Wyckoff coordinates are the asymmetric-unit input to
# pymatgen's Structure.from_spacegroup, which expands them via the full
# space-group symmetry to the conventional cell.
#
# `species_pattern` maps each coordinate to an index into the caller's
# `species` list (length `n_species`) -- e.g. diamond has two symmetrically
# distinct sites that are both the *same* element, so pattern [0, 0] repeats
# species[0]; rocksalt's two sites are different elements, so [0, 1].
# Structure.from_spacegroup requires len(species) == len(coords), one entry
# per site, not one per distinct element -- this is what reconciles the two.
PROTOTYPES: dict[str, dict] = {
    # Single Wyckoff 8a seed at (0,0,0) already expands, via Fd-3m's full
    # symmetry, to the correct 8-atom conventional diamond-cubic cell
    # (verified: Si-Si nearest-neighbour distance 2.35 A). Seeding with an
    # additional (0.25,0.25,0.25) point double-counts the orbit -> 16 atoms.
    "diamond": {
        "spacegroup": 227,
        "coords": [[0, 0, 0]],
        "n_species": 1,
        "species_pattern": [0],
    },
    "fcc": {"spacegroup": 225, "coords": [[0, 0, 0]], "n_species": 1, "species_pattern": [0]},
    "bcc": {"spacegroup": 229, "coords": [[0, 0, 0]], "n_species": 1, "species_pattern": [0]},
    "rocksalt": {
        "spacegroup": 225,
        "coords": [[0, 0, 0], [0.5, 0.5, 0.5]],
        "n_species": 2,
        "species_pattern": [0, 1],
    },
    "zincblende": {
        "spacegroup": 216,
        "coords": [[0, 0, 0], [0.25, 0.25, 0.25]],
        "n_species": 2,
        "species_pattern": [0, 1],
    },
    "cesium_chloride": {
        "spacegroup": 221,
        "coords": [[0, 0, 0], [0.5, 0.5, 0.5]],
        "n_species": 2,
        "species_pattern": [0, 1],
    },
}


def generate_prototype_structure(
    species: list[str], prototype: str, lattice_param_angstrom: float
) -> "StructureType":
    _require_pymatgen()
    if prototype not in PROTOTYPES:
        raise ValueError(f"unknown prototype '{prototype}'; known: {sorted(PROTOTYPES)}")
    proto = PROTOTYPES[prototype]
    if len(species) != proto["n_species"]:
        raise ValueError(
            f"prototype '{prototype}' needs {proto['n_species']} distinct species, "
            f"got {len(species)}: {species}"
        )
    lattice = Lattice.cubic(lattice_param_angstrom)
    site_species = [species[i] for i in proto["species_pattern"]]
    return Structure.from_spacegroup(proto["spacegroup"], lattice, site_species, proto["coords"])


class AmbiguousStructure(Exception):
    """PLAN.md S7 M3: 'Refuse on ambiguity. If the top two candidates are
    within tolerance of each other, return AmbiguousStructure with both.
    Do not pick one.' A refusal is honest; a wrong structure silently
    poisons a benchmark."""

    def __init__(self, candidates: list["StructureType"]):
        self.candidates = candidates
        super().__init__(
            f"{len(candidates)} candidate structures within tolerance; refusing to pick one"
        )


def dedupe_candidates(
    candidates: list["StructureType"],
    ltol: float = 0.2,
    stol: float = 0.3,
    angle_tol: float = 5.0,
) -> "StructureType":
    """Collapse duplicate candidates with StructureMatcher; raise
    AmbiguousStructure if more than one distinct group remains."""
    _require_pymatgen()
    if not candidates:
        raise ValueError("no candidates to resolve")
    matcher = StructureMatcher(ltol=ltol, stol=stol, angle_tol=angle_tol)
    groups = matcher.group_structures(candidates)
    if len(groups) == 1:
        return groups[0][0]
    raise AmbiguousStructure(candidates=[g[0] for g in groups])


def resolve_from_database(composition: str, spacegroup: int) -> "StructureType":
    """PLAN.md S7 M3 step 1, the OPTIMADE/MP leg. Needs network + API keys
    (mp-api) that this environment does not have configured; implement
    against optimade-python-tools + mp-api during M3, ranking results by
    lattice-parameter agreement and feeding them through dedupe_candidates.
    """
    raise NotImplementedError(
        "database structure resolution (OPTIMADE/MP) is M3 work requiring "
        "network access and API keys; not stubbed with a fake network call"
    )
