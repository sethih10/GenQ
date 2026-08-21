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

3. `resolve_from_database` -- the OPTIMADE leg of S7 M3 step 1's resolution
   order ("CIF in SI -> explicit database ID -> OPTIMADE query on composition
   + spacegroup"). The network client itself lives in `resolve/optimade.py`;
   what lives here is the part that matters, which is **when to refuse**.

`resolve_from_database` makes network calls and is therefore **control plane
only** (S5.1). A task that has reached the compute plane already carries its
CIF, or it is a control-plane bug.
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

    from litbench.resolve.optimade import DatabaseCandidate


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


class UnseededPrototypeError(ValueError):
    """A prototype-generated structure with nothing to set its one free
    parameter from. PLAN.md S8: a plausible lattice constant is a silent
    default, and a silent default here propagates into every observable the
    run produces."""


def cubic_lattice_parameter_from_volume_per_atom(
    volume_per_atom_angstrom3: float, n_atoms: int
) -> float:
    """a = (n * V_per_atom)**(1/3) for a cubic cell."""
    if volume_per_atom_angstrom3 <= 0 or n_atoms <= 0:
        raise ValueError("volume per atom and atom count must both be positive")
    return float((volume_per_atom_angstrom3 * n_atoms) ** (1.0 / 3.0))


class NetworkNotPermitted(RuntimeError):
    """A resolution path that needs the network, reached without opting in.
    PLAN.md S5.1: the compute plane is treated as having no network, and a
    task that got there without its CIF is a control-plane bug -- so the
    failure has to be loud and it has to happen on the control plane."""


def _resolve_via_database(spec) -> "DatabaseCandidate":
    """The spec-shaped wrapper around `resolve_from_database`.

    Pulls the discriminants out of the spec rather than making the caller
    restate them: the stated *input* lattice (`LatticeInput.a`) first, since
    that is the cell the paper says it used, and a reported `lattice_a` or
    `V0` observable only as a fallback. Getting that order backwards would
    discriminate candidates against a relaxed result rather than the input,
    which is the same mistake `LatticeInput` exists to prevent.
    """
    source = spec.system.structure_source
    by_name = {obs.name: obs for obs in spec.observables if obs.value is not None}

    lattice_a = None
    stated = getattr(spec.system, "lattice", None)
    if stated is not None and not stated.a.is_missing():
        lattice_a = float(stated.a.value)
    elif "lattice_a" in by_name:
        lattice_a = float(by_name["lattice_a"].value)

    volume_per_atom = None
    if "V0" in by_name:
        from litbench.validate.units import normalize

        v0 = by_name["V0"]
        volume_per_atom = normalize(
            float(v0.value), v0.unit or "angstrom ** 3 / atom", "angstrom ** 3 / atom"
        )

    spacegroup = None
    if not spec.system.spacegroup.is_missing():
        spacegroup = int(spec.system.spacegroup.value)

    if source.kind == "database_id" and source.database_id:
        from litbench.resolve.optimade import fetch_by_id

        return fetch_by_id(source.database_id)

    return resolve_from_database(
        spec.system.formula,
        spacegroup=spacegroup,
        lattice_a_angstrom=lattice_a,
        volume_per_atom_angstrom3=volume_per_atom,
    )


def structure_from_spec(spec, allow_network: bool = False) -> "StructureType":
    """Build the structure a `BenchmarkSpec` describes.

    PLAN.md S10 step 4: the emitted structure is "diamond Si, generated from
    spacegroup 227 + one lattice parameter, **seeded at the paper's V0**".
    That seed has to come from the spec -- a `lattice_a` observable, or a V0
    the cell edge can be derived from. If the spec carries neither, this
    raises: the cubic prototype has exactly one free parameter, and guessing
    it would make every number downstream a guess too.

    The database path (`composition_spacegroup_lattice`) goes out to OPTIMADE
    and therefore needs `allow_network=True`. That flag is not ceremony: this
    function is reachable from code that also runs on the compute plane, and
    S5.1 makes a network call from there a bug by definition. Defaulting it
    off means the offline paths cannot accidentally acquire a network
    dependency.
    """
    _require_pymatgen()
    source = spec.system.structure_source
    if source.kind == "cif_in_si":
        if not source.cif_path:
            raise ValueError("structure_source.kind is cif_in_si but cif_path is unset")
        return Structure.from_file(source.cif_path)

    if source.kind in ("database_id", "composition_spacegroup_lattice"):
        if not allow_network:
            raise NetworkNotPermitted(
                f"structure_source.kind='{source.kind}' resolves through OPTIMADE, "
                "which is a network call. Pass allow_network=True (control plane "
                "only -- PLAN.md S5.1 forbids it on the compute plane)."
            )
        return _resolve_via_database(spec).structure

    if source.kind != "prototype_generated":
        raise NotImplementedError(
            f"structure_source.kind='{source.kind}' has no resolver; known kinds are "
            "cif_in_si, prototype_generated, database_id, composition_spacegroup_lattice"
        )

    prototype = spec.system.prototype
    if not prototype:
        raise ValueError("structure_source.kind is prototype_generated but no prototype is named")
    proto = PROTOTYPES.get(prototype)
    if proto is None:
        raise ValueError(f"unknown prototype '{prototype}'; known: {sorted(PROTOTYPES)}")

    from pymatgen.core import Composition

    elements = [str(el) for el in Composition(spec.system.formula).elements]
    if len(elements) != proto["n_species"]:
        raise ValueError(
            f"formula '{spec.system.formula}' gives {len(elements)} distinct species, "
            f"prototype '{prototype}' needs {proto['n_species']}"
        )

    # A structure at unit lattice parameter tells us how many atoms the
    # prototype's conventional cell holds, which is what turns a per-atom
    # volume into a cell edge.
    n_atoms = len(generate_prototype_structure(elements, prototype, 1.0))

    by_name = {obs.name: obs for obs in spec.observables if obs.value is not None}
    if "lattice_a" in by_name:
        return generate_prototype_structure(elements, prototype, float(by_name["lattice_a"].value))
    if "V0" in by_name:
        from litbench.validate.units import normalize

        v0 = by_name["V0"]
        per_atom = normalize(
            float(v0.value), v0.unit or "angstrom ** 3 / atom", "angstrom ** 3 / atom"
        )
        return generate_prototype_structure(
            elements, prototype, cubic_lattice_parameter_from_volume_per_atom(per_atom, n_atoms)
        )

    raise UnseededPrototypeError(
        f"spec '{spec.spec_id}' asks for a generated '{prototype}' prototype but "
        "carries neither a lattice_a nor a V0 observable to seed its one free "
        "parameter from. PLAN.md S8: refusing to invent one."
    )


class AmbiguousStructure(Exception):
    """PLAN.md S7 M3: 'Refuse on ambiguity. If the top two candidates are
    within tolerance of each other, return AmbiguousStructure with both.
    Do not pick one.' A refusal is honest; a wrong structure silently
    poisons a benchmark."""

    def __init__(
        self,
        candidates: list["StructureType"],
        references: list[str] | None = None,
        report: dict | None = None,
    ):
        self.candidates = candidates
        # Which database entries they were, so a human can adjudicate in one
        # click instead of re-running the query by hand. Empty for the
        # offline `dedupe_candidates` path, which has no provenance to give.
        self.references = references or []
        self.report = report or {}
        detail = f" ({', '.join(self.references)})" if self.references else ""
        super().__init__(
            f"{len(candidates)} candidate structures within tolerance{detail}; "
            "refusing to pick one"
        )


class StructureNotFound(LookupError):
    """No candidate survived the query. Distinct from `AmbiguousStructure`:
    one says "the databases do not have it", the other says "they have
    several and we cannot tell which". S7 M3 reports them separately because
    they need different fixes -- the first wants another provider, the second
    wants a tighter spec."""

    def __init__(self, message: str, report: dict | None = None):
        self.report = report or {}
        super().__init__(message)


# StructureMatcher defaults to `scale=True`, which normalises cell volume
# before comparing -- so a 5.43 A diamond Si and a 6.00 A diamond Si come back
# as *the same structure*. For "is this the same prototype?" that is the right
# default. For us it is a wrong-answer generator: the lattice constant and V0
# are the very quantities being benchmarked, so two candidates that differ
# only by an 11% volume scale are two different answers to the question the
# paper asked, and collapsing them would let the resolver hand back whichever
# one sorted first. S7 M3 measures exactly this as "wrong-answer rate".
#
# Found by a test, not by reasoning: a fake provider serving diamond Si at
# 5.4437 A and at 14.6771 A was silently resolved to one of them.
_SCALE_INVARIANT_IS_WRONG_HERE = False


def dedupe_candidates(
    candidates: list["StructureType"],
    ltol: float = 0.2,
    stol: float = 0.3,
    angle_tol: float = 5.0,
    scale: bool = _SCALE_INVARIANT_IS_WRONG_HERE,
) -> "StructureType":
    """Collapse duplicate candidates with StructureMatcher; raise
    AmbiguousStructure if more than one distinct group remains.

    `scale=False` by default -- see the comment above; a volume-rescaled match
    is a different material as far as an EOS benchmark is concerned.
    """
    _require_pymatgen()
    if not candidates:
        raise ValueError("no candidates to resolve")
    matcher = StructureMatcher(ltol=ltol, stol=stol, angle_tol=angle_tol, scale=scale)
    groups = matcher.group_structures(candidates)
    if len(groups) == 1:
        return groups[0][0]
    raise AmbiguousStructure(candidates=[g[0] for g in groups])


def conventional_lattice_a(structure: "StructureType", symprec: float = 0.1) -> float:
    """The `a` of the conventional standard cell.

    A paper's "a = 5.43 A" is a conventional-cell number; a database entry is
    just as likely to be primitive. Comparing the two directly is how a
    correct candidate gets discarded for being off by a factor of 2**(1/3),
    so the comparison is always made on the standardised cell.
    """
    _require_pymatgen()
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    conventional = SpacegroupAnalyzer(
        structure, symprec=symprec
    ).get_conventional_standard_structure()
    return float(conventional.lattice.abc[0])


def _volume_per_atom_spread(group: list) -> float:
    """Relative spread of volume/atom across a matched group.

    Volume per atom rather than the conventional `a`, because it is defined
    for every cell shape and needs no second symmetry analysis per candidate.
    """
    values = [c.structure.volume / len(c.structure) for c in group]
    if len(values) < 2:
        return 0.0
    return (max(values) - min(values)) / min(values)


def _agrees(candidate_value: float, stated_value: float, rel_tol: float) -> bool:
    return abs(candidate_value - stated_value) / abs(stated_value) <= rel_tol


def resolve_from_database(
    formula: str,
    spacegroup: int | None = None,
    lattice_a_angstrom: float | None = None,
    volume_per_atom_angstrom3: float | None = None,
    providers: list[str] | None = None,
    symprec: float = 0.1,
    lattice_rel_tol: float = 0.02,
    ltol: float = 0.2,
    stol: float = 0.3,
    angle_tol: float = 5.0,
    scale: bool = _SCALE_INVARIANT_IS_WRONG_HERE,
    timeout: float = 30.0,
    provider_urls: dict[str, str] | None = None,
) -> "DatabaseCandidate":
    """PLAN.md S7 M3 step 1: composition + spacegroup -> one structure, or a
    refusal.

    The acceptance criterion for M3 is **wrong-answer rate under 5%, even at
    the cost of a high refusal rate**, so the decision rule is deliberately
    unforgiving:

    1. Query the providers on the reduced formula, recompute each candidate's
       spacegroup locally, and keep the matches.
    2. Group them with `StructureMatcher`, then check that each group agrees
       about the *number* being benchmarked, not just the prototype.
    3. One surviving group means the databases agree -- return it.
    4. More than one means they do not. Use the paper's own stated lattice
       parameter (or V0) to discriminate, and **only** if exactly one group
       agrees with it within `lattice_rel_tol`. Zero agreeing groups is a
       refusal; two agreeing groups is the literal case S7 M3 names ("if the
       top two candidates are within tolerance of each other ... do not pick
       one").

    Note what is *not* done: nothing is ranked and taken as top-1. Ranking
    produces an answer for every query, which is precisely the behaviour that
    drives wrong-answer rate up. A discriminant either separates the
    candidates or it does not.
    """
    _require_pymatgen()
    from litbench.resolve.optimade import gather_candidates

    candidates, report = gather_candidates(
        formula,
        spacegroup=spacegroup,
        providers=providers,
        symprec=symprec,
        timeout=timeout,
        provider_urls=provider_urls,
    )

    if not candidates:
        raise StructureNotFound(
            f"no OPTIMADE candidate matched formula={formula!r} "
            f"spacegroup={spacegroup} across {report.providers_queried} "
            f"({report.n_entries} entries seen, {report.n_parsed} parsed, "
            f"{len(report.providers_failed)} provider(s) failed)",
            report=report.as_dict(),
        )

    matcher = StructureMatcher(ltol=ltol, stol=stol, angle_tol=angle_tol, scale=scale)
    by_structure = {id(c.structure): c for c in candidates}
    groups = [
        [by_structure[id(s)] for s in group]
        for group in matcher.group_structures([c.structure for c in candidates])
    ]

    # StructureMatcher's job is "same prototype?", and its default tolerances
    # (ltol=0.2, stol=0.3) answer that generously: two rocksalt cells 0.7%
    # apart in lattice constant come back as one group. But 0.7% in V0 is the
    # same size as the deviation being measured -- M0.5's Si V0 landed at
    # -0.79% -- so picking a group member at random would inject an error of
    # order the signal, and S4.6 would charge it to the model. A group whose
    # members disagree about the number being benchmarked is not one answer.
    consistent: list[list] = []
    for group in groups:
        spread = _volume_per_atom_spread(group)
        if spread > lattice_rel_tol:
            report.errors.append(
                f"group {[c.reference for c in group]} matches as one structure but its "
                f"volume/atom spans {spread:.2%} (> {lattice_rel_tol:.2%}); treating the "
                "members as distinct candidates"
            )
            consistent.extend([c] for c in group)
        else:
            consistent.append(group)

    # Deterministic representative: providers in query order, then entry id.
    # S5.4 wants idempotence, and a resolver that returns a different entry on
    # a re-run makes every content hash downstream unstable.
    order = {name: i for i, name in enumerate(report.providers_queried)}
    representatives = [
        sorted(group, key=lambda c: (order.get(c.provider, 99), c.entry_id))[0]
        for group in consistent
    ]
    for candidate in representatives:
        candidate.report = report.as_dict()

    if len(representatives) == 1:
        return representatives[0]

    # More than one distinct structure. Try the paper's own numbers.
    discriminants: list[tuple[str, float, float]] = []  # (name, stated, tol)
    if lattice_a_angstrom is not None:
        discriminants.append(("lattice_a", float(lattice_a_angstrom), lattice_rel_tol))
    if volume_per_atom_angstrom3 is not None:
        discriminants.append(
            ("volume_per_atom", float(volume_per_atom_angstrom3), lattice_rel_tol)
        )

    if discriminants:
        agreeing = []
        for candidate in representatives:
            values = {
                "lattice_a": conventional_lattice_a(candidate.structure, symprec=symprec),
                "volume_per_atom": candidate.structure.volume / len(candidate.structure),
            }
            if all(_agrees(values[name], stated, tol) for name, stated, tol in discriminants):
                agreeing.append(candidate)
        if len(agreeing) == 1:
            return agreeing[0]
        representatives = agreeing or representatives

    raise AmbiguousStructure(
        candidates=[c.structure for c in representatives],
        references=[c.reference for c in representatives],
        report=report.as_dict(),
    )
