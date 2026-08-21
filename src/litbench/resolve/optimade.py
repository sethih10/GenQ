"""The OPTIMADE leg of structure resolution. PLAN.md S7 M3 step 1.

M3 is "the highest-risk component and it caps the ceiling of the entire
project", and its acceptance criterion is not accuracy -- it is
**wrong-answer rate under 5%, even at the cost of a high refusal rate**. That
single sentence determines every design choice in this file:

- **Spacegroup is recomputed locally, never trusted from the provider.**
  OPTIMADE has no standardised spacegroup field; providers expose their own
  (`_alexandria_space_group`, `_cod_sg`, ...) with their own symmetry
  tolerances and their own staleness. Running `SpacegroupAnalyzer` over the
  returned cell means one tolerance across every provider, and it is *our*
  tolerance, recorded in the result.
- **A provider that errors is reported, not skipped.** Silently dropping a
  provider removes candidates, and removing candidates is how an ambiguous
  query turns into a confident wrong answer. `ResolutionReport.errors` carries
  them and `resolve_from_database` refuses if any provider failed while the
  survivors disagree.
- **Partial occupancy is a refusal, not a rounding.** v0 is scoped to ordered
  crystalline inorganic solids (S1). An entry with fractional site
  concentration is `out_of_scope`, which is a real reportable state, and
  snapping it to the majority species would silently benchmark a different
  material.
- **A truncated page is treated like a failed provider.** `more_data_available`
  means we did not see the whole candidate set, and "only one candidate
  matched" is worthless if we only looked at the first twenty.

**Providers disagree about what is filterable, and it is not optional
knowledge.** Measured 2026-08-21: Materials Project accepts
`chemical_formula_reduced="Si"`; Alexandria rejects it with
`400 ... 'chemical_formula_reduced' is only available in responses, not in
filter/sort, for this provider`, and so do `chemical_formula_hill` and
`chemical_formula_anonymous`. Only OPTIMADE's mandatory-filterable subset
(`elements HAS ALL ...` + `nelements`) works everywhere. So the client tries
the precise formula filter, falls back to the portable one on a 400, and
screens stoichiometry locally -- and records in the report which filter each
provider actually ran. Hardcoding the precise filter would have made
Alexandria contribute nothing while looking like it had contributed nothing
to find, which is the silent-provider failure mode this file is built around.

This module is **control plane only** (S5.1). It makes network calls. Nothing
in `execute/` may import it: a task that reaches the compute plane already
carries its CIF, or it is a control-plane bug.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:  # pragma: no cover - typing only
    from pymatgen.core import Structure as StructureType

# Curated, and deliberately short. Each entry is a base URL ending in the
# major-version segment, which is what the OPTIMADE spec fixes; endpoints are
# formed by appending `/structures`.
#
# The default set is the two PBE-DFT databases, because the thing we are
# resolving is the input cell of a DFT paper. COD is experimental structures:
# genuinely useful when a paper cites an experimental lattice constant, and
# genuinely misleading when mixed into a DFT-relaxed candidate pool, so it is
# available but off by default.
PROVIDERS: dict[str, str] = {
    "mp": "https://optimade.materialsproject.org/v1",
    "alexandria": "https://alexandria.icams.rub.de/pbe/v1",
    "cod": "https://www.crystallography.net/cod/optimade/v1",
}

DEFAULT_PROVIDERS: tuple[str, ...] = ("mp", "alexandria")

# Fields we need to build a Structure, requested explicitly so a provider does
# not ship us its whole record.
_RESPONSE_FIELDS = (
    "chemical_formula_reduced",
    "lattice_vectors",
    "cartesian_site_positions",
    "species_at_sites",
    "species",
    "nsites",
)


class OptimadeError(RuntimeError):
    """A provider that could not be queried, or answered with something we
    cannot parse. Never swallowed into an empty candidate list -- see the
    module docstring on why a missing provider is dangerous."""


class PartialOccupancyError(ValueError):
    """An OPTIMADE entry with fractional or mixed site occupancy. PLAN.md S1
    scopes v0 to ordered crystalline solids; this is `out_of_scope`, which is
    a reportable outcome, not something to round to the nearest integer."""


@dataclass
class DatabaseCandidate:
    """One structure from one provider, with enough provenance to cite it.

    PLAN.md S5.5 wants provenance on everything that reaches a result, and
    "which database, which entry, which day" is the minimum for a structure
    that came from outside the paper.
    """

    structure: "StructureType"
    provider: str
    entry_id: str
    spacegroup_number: Optional[int] = None
    symprec: Optional[float] = None
    # The query that produced it, incompleteness included. This travels with
    # the answer on purpose: "resolved to mp-149" and "resolved to mp-149
    # while Alexandria was returning 500s" are different claims, and only the
    # second one is true here often enough to matter.
    report: dict[str, Any] = field(default_factory=dict)

    @property
    def reference(self) -> str:
        return f"{self.provider}:{self.entry_id}"

    @property
    def complete(self) -> bool:
        return bool(self.report.get("complete", False))


@dataclass
class ResolutionReport:
    """What the query saw, including what it failed to see.

    The refusal path needs this: "one candidate survived" means something
    completely different when two of three providers timed out.
    """

    query_filter: str
    providers_queried: list[str] = field(default_factory=list)
    providers_failed: list[str] = field(default_factory=list)
    # provider -> the filter string it actually ran (they differ; see above)
    filters_used: dict[str, str] = field(default_factory=dict)
    # Providers whose answer was cut off by page_limit. Same danger class as
    # a failed provider: the candidate set we reasoned over was incomplete.
    providers_truncated: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    n_entries: int = 0
    n_parsed: int = 0
    n_spacegroup_match: int = 0
    rejected_partial_occupancy: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "query_filter": self.query_filter,
            "providers_queried": self.providers_queried,
            "providers_failed": self.providers_failed,
            "providers_truncated": self.providers_truncated,
            "filters_used": self.filters_used,
            "errors": self.errors,
            "n_entries": self.n_entries,
            "n_parsed": self.n_parsed,
            "n_spacegroup_match": self.n_spacegroup_match,
            "rejected_partial_occupancy": self.rejected_partial_occupancy,
            "complete": self.complete,
        }

    @property
    def complete(self) -> bool:
        """Whether we saw the whole candidate set. A `False` here makes
        "exactly one candidate survived" an unsafe conclusion."""
        return not self.providers_failed and not self.providers_truncated


def _get_json(url: str, timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url, headers={"User-Agent": "litbench/0.1 (OPTIMADE client)", "Accept": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:  # pragma: no cover - network dependent
        raise OptimadeError(f"HTTP {exc.code} from {url}") from exc
    except Exception as exc:  # pragma: no cover - network dependent
        raise OptimadeError(f"{type(exc).__name__} querying {url}: {exc}") from exc


def query_provider(
    provider: str,
    optimade_filter: str,
    page_limit: int = 50,
    timeout: float = 30.0,
    base_url: Optional[str] = None,
    max_pages: int = 10,
) -> tuple[list[dict[str, Any]], bool]:
    """One `/structures` query against one provider, following `links.next`.

    Returns `(entries, truncated)`. The second half is not a detail: a
    truncated result means the candidate set we reason over is incomplete,
    and "only one candidate matched" is then worth nothing. `max_pages` caps
    a runaway query rather than silently paging a whole database; hitting it
    is itself a truncation.
    """
    url_base = base_url or PROVIDERS.get(provider)
    if url_base is None:
        raise OptimadeError(f"unknown provider '{provider}'; known: {sorted(PROVIDERS)}")
    query = urllib.parse.urlencode(
        {
            "filter": optimade_filter,
            "page_limit": page_limit,
            "response_fields": ",".join(_RESPONSE_FIELDS),
        }
    )
    url: Optional[str] = f"{url_base}/structures?{query}"
    entries: list[dict[str, Any]] = []
    for _ in range(max_pages):
        payload = _get_json(url, timeout=timeout)
        data = payload.get("data")
        if data is None:
            errors = payload.get("errors")
            raise OptimadeError(
                f"{provider} returned no 'data' key"
                + (f"; errors={errors}" if errors else f"; got {sorted(payload)}")
            )
        entries.extend(data)
        if not payload.get("meta", {}).get("more_data_available", False):
            return entries, False
        # `links.next` is the spec's own cursor and is the only pagination
        # form every provider implements the same way. A provider that says
        # "more available" but hands back no cursor has truncated us.
        next_link = (payload.get("links") or {}).get("next")
        if isinstance(next_link, dict):
            next_link = next_link.get("href")
        if not next_link:
            return entries, True
        url = str(next_link)
    return entries, True


def query_provider_with_fallback(
    provider: str,
    filters: list[str],
    page_limit: int = 50,
    timeout: float = 30.0,
    base_url: Optional[str] = None,
    max_pages: int = 10,
) -> tuple[list[dict[str, Any]], bool, str]:
    """Try each filter in order until one is accepted.

    Providers differ on what is filterable (see the module docstring), and a
    `400 Bad Request` for an unsupported property is a *capability* answer,
    not a network failure -- so it is retried with the portable filter rather
    than counted as a dead provider. Anything else propagates.
    """
    last: OptimadeError | None = None
    for optimade_filter in filters:
        try:
            entries, truncated = query_provider(
                provider,
                optimade_filter,
                page_limit=page_limit,
                timeout=timeout,
                base_url=base_url,
                max_pages=max_pages,
            )
            return entries, truncated, optimade_filter
        except OptimadeError as exc:
            if "HTTP 400" not in str(exc):
                raise
            last = exc
    raise OptimadeError(
        f"{provider} rejected every filter we know how to write ({filters}): {last}"
    )


def entry_to_structure(entry: dict[str, Any]) -> "StructureType":
    """Build a pymatgen Structure from one OPTIMADE entry.

    Raises `PartialOccupancyError` rather than resolving a disordered site --
    see the module docstring.
    """
    from pymatgen.core import Lattice, Structure

    attributes = entry.get("attributes", entry)
    entry_id = str(entry.get("id", "<no id>"))

    for species in attributes.get("species", []) or []:
        symbols = species.get("chemical_symbols") or []
        concentrations = species.get("concentration") or []
        if len(symbols) != 1 or any(abs(float(c) - 1.0) > 1e-6 for c in concentrations):
            raise PartialOccupancyError(
                f"entry {entry_id} has a disordered site "
                f"({species.get('name')}: {symbols} at {concentrations}); "
                "PLAN.md S1 scopes v0 to ordered crystalline solids"
            )
        if "vacancy" in [str(s).lower() for s in symbols]:
            raise PartialOccupancyError(f"entry {entry_id} carries a vacancy species")

    lattice_vectors = attributes.get("lattice_vectors")
    positions = attributes.get("cartesian_site_positions")
    site_species = attributes.get("species_at_sites")
    if not lattice_vectors or positions is None or site_species is None:
        raise OptimadeError(
            f"entry {entry_id} is missing a field needed to build a Structure "
            "(lattice_vectors / cartesian_site_positions / species_at_sites)"
        )

    return Structure(
        lattice=Lattice(lattice_vectors),
        species=[str(s) for s in site_species],
        coords=[[float(x) for x in p] for p in positions],
        coords_are_cartesian=True,
    )


def reduced_formula_string(formula: str) -> str:
    """OPTIMADE's `chemical_formula_reduced` spelling: alphabetical by element
    symbol, counts divided by their GCD, and the count omitted when it is 1.

    Doing this with pymatgen rather than by string surgery is the difference
    between matching "Fe2O3" and matching nothing: "Si8" and "Si2" both have
    to reduce to "Si" first, and the ordering is alphabetical, not Hill.
    """
    from pymatgen.core import Composition

    reduced, _ = Composition(formula).get_reduced_composition_and_factor()
    parts = []
    for element in sorted(reduced.elements, key=lambda e: e.symbol):
        amount = reduced[element]
        count = int(round(amount))
        if abs(amount - count) > 1e-6:
            raise ValueError(
                f"non-integer stoichiometry {amount} for {element} in '{formula}'; "
                "OPTIMADE's chemical_formula_reduced cannot express it"
            )
        parts.append(f"{element.symbol}{count if count > 1 else ''}")
    return "".join(parts)


def composition_filters(formula: str) -> list[str]:
    """The filters to try, most selective first.

    1. `chemical_formula_reduced="ClNa"` -- exact, small response, and what MP
       accepts.
    2. `elements HAS ALL "Cl","Na" AND nelements=2` -- OPTIMADE's
       mandatory-filterable subset, which every conforming provider must
       support. It is *less* selective (it returns every Na-Cl binary, not
       just the 1:1 ones), so the caller screens stoichiometry locally.

    Alexandria needs the second. Measured, not assumed: see the module
    docstring.
    """
    from pymatgen.core import Composition

    reduced, _ = Composition(formula).get_reduced_composition_and_factor()
    symbols = sorted(str(e.symbol) for e in reduced.elements)
    elements_clause = ",".join(f'"{s}"' for s in symbols)
    return [
        f'chemical_formula_reduced="{reduced_formula_string(formula)}"',
        f"elements HAS ALL {elements_clause} AND nelements={len(symbols)}",
    ]


def matches_stoichiometry(structure: "StructureType", formula: str) -> bool:
    """Whether a candidate has the reduced composition we asked for.

    Needed because the portable filter is a superset query: asking Alexandria
    for Na-Cl binaries returns Na3Cl and NaCl3 alongside NaCl, and letting
    those into the candidate pool would turn a clean resolution into a
    refusal for no reason.
    """
    return structure.composition.reduced_formula == _pmg_reduced_formula(formula)


def _pmg_reduced_formula(formula: str) -> str:
    from pymatgen.core import Composition

    return Composition(formula).reduced_formula


def gather_candidates(
    formula: str,
    spacegroup: Optional[int] = None,
    providers: Optional[list[str]] = None,
    symprec: float = 0.1,
    page_limit: int = 50,
    timeout: float = 30.0,
    provider_urls: Optional[dict[str, str]] = None,
    max_pages: int = 10,
) -> tuple[list[DatabaseCandidate], ResolutionReport]:
    """Query every provider, parse, screen, and keep the entries whose
    *locally recomputed* spacegroup matches.

    Returns the candidates and a report of everything that went wrong on the
    way, because the refusal decision needs both halves.
    """
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    names = list(providers or DEFAULT_PROVIDERS)
    filters = composition_filters(formula)
    report = ResolutionReport(query_filter=filters[0])
    candidates: list[DatabaseCandidate] = []

    for name in names:
        report.providers_queried.append(name)
        try:
            entries, truncated, filter_used = query_provider_with_fallback(
                name,
                filters,
                page_limit=page_limit,
                timeout=timeout,
                base_url=(provider_urls or {}).get(name),
                max_pages=max_pages,
            )
        except OptimadeError as exc:
            report.providers_failed.append(name)
            report.errors.append(str(exc))
            continue

        report.filters_used[name] = filter_used
        if truncated:
            report.providers_truncated.append(name)
        report.n_entries += len(entries)

        for entry in entries:
            entry_id = str(entry.get("id", "<no id>"))
            try:
                structure = entry_to_structure(entry)
            except PartialOccupancyError as exc:
                report.rejected_partial_occupancy.append(f"{name}:{entry_id}")
                report.errors.append(str(exc))
                continue
            except (OptimadeError, ValueError) as exc:
                report.errors.append(f"{name}:{entry_id}: {exc}")
                continue

            # The portable filter is a superset query; screen it back down.
            if not matches_stoichiometry(structure, formula):
                continue
            report.n_parsed += 1

            try:
                number: Optional[int] = int(
                    SpacegroupAnalyzer(structure, symprec=symprec).get_space_group_number()
                )
            except Exception as exc:  # symmetry analysis genuinely can fail
                report.errors.append(f"{name}:{entry_id}: spacegroup analysis failed: {exc}")
                number = None

            if spacegroup is not None and number != spacegroup:
                continue
            report.n_spacegroup_match += 1
            candidates.append(
                DatabaseCandidate(
                    structure=structure,
                    provider=name,
                    entry_id=entry_id,
                    spacegroup_number=number,
                    symprec=symprec,
                )
            )

    return candidates, report


# Which provider a bare database id belongs to. An id is only meaningful
# together with its namespace -- "mp-149" and "agm003157609" are not
# interchangeable strings -- so a spec that carries `database_id` without a
# recognisable prefix is a spec that has not said where to look.
_ID_PREFIXES: tuple[tuple[str, str], ...] = (
    ("mp-", "mp"),
    ("mvc-", "mp"),
    ("agm", "alexandria"),
)


def provider_for_id(database_id: str) -> str:
    for prefix, provider in _ID_PREFIXES:
        if database_id.startswith(prefix):
            return provider
    raise OptimadeError(
        f"cannot tell which database '{database_id}' belongs to; known prefixes: "
        f"{[p for p, _ in _ID_PREFIXES]}. An id without its namespace is not a "
        "resolvable reference (PLAN.md S8: refusing to guess)."
    )


def fetch_by_id(
    database_id: str,
    provider: Optional[str] = None,
    symprec: float = 0.1,
    timeout: float = 30.0,
    provider_urls: Optional[dict[str, str]] = None,
) -> DatabaseCandidate:
    """S7 M3 step 1's second rung: an explicit database ID.

    This is the easy path and the one that needs no ambiguity rule -- the
    paper named the entry. It still recomputes the spacegroup locally, so the
    number in the result is ours and comparable across providers.
    """
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    name = provider or provider_for_id(database_id)
    entries, truncated = query_provider(
        name,
        f'id="{database_id}"',
        page_limit=5,
        timeout=timeout,
        base_url=(provider_urls or {}).get(name),
    )
    if not entries:
        raise OptimadeError(f"{name} has no entry with id={database_id!r}")
    if len(entries) > 1:
        raise OptimadeError(
            f"{name} returned {len(entries)} entries for id={database_id!r}; an id "
            "is supposed to be unique, so this is a provider problem we will not paper over"
        )
    structure = entry_to_structure(entries[0])
    try:
        number: Optional[int] = int(
            SpacegroupAnalyzer(structure, symprec=symprec).get_space_group_number()
        )
    except Exception:
        number = None
    return DatabaseCandidate(
        structure=structure,
        provider=name,
        entry_id=database_id,
        spacegroup_number=number,
        symprec=symprec,
        report={
            "query_filter": f'id="{database_id}"',
            "providers_queried": [name],
            "providers_failed": [],
            "providers_truncated": [name] if truncated else [],
            "complete": not truncated,
        },
    )
