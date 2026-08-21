"""The OPTIMADE resolver, PLAN.md S7 M3.

M3's acceptance criterion is **wrong-answer rate under 5%, even at the cost
of a high refusal rate**, so most of what is asserted here is that the
resolver *declines*. The offline tests drive it through a fake `_get_json`,
which is what lets them assert the refusal rules deterministically; the
`network`-marked ones check the same rules against the real databases, where
the interesting cases are not hypothetical.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("pymatgen")

from pymatgen.core import Lattice, Structure  # noqa: E402

from litbench.resolve.optimade import (  # noqa: E402
    OptimadeError,
    PartialOccupancyError,
    composition_filters,
    entry_to_structure,
    gather_candidates,
    matches_stoichiometry,
    provider_for_id,
    reduced_formula_string,
)
from litbench.resolve.structure import (  # noqa: E402
    AmbiguousStructure,
    NetworkNotPermitted,
    StructureNotFound,
    conventional_lattice_a,
    resolve_from_database,
)


def _entry(entry_id: str, a: float, species: str = "Si", n: int = 2) -> dict:
    """A minimal OPTIMADE `structures` entry for an fcc-like cell."""
    structure = Structure.from_spacegroup(227, Lattice.cubic(a), [species], [[0, 0, 0]])
    return {
        "id": entry_id,
        "type": "structures",
        "attributes": {
            "chemical_formula_reduced": species,
            "lattice_vectors": [list(v) for v in structure.lattice.matrix],
            "cartesian_site_positions": [list(s.coords) for s in structure],
            "species_at_sites": [str(s.specie) for s in structure],
            "species": [
                {"name": species, "chemical_symbols": [species], "concentration": [1.0]}
            ],
            "nsites": len(structure),
        },
    }


def _fake_provider(entries_by_provider: dict[str, list[dict]], monkeypatch) -> None:
    """Patch the one network call, keyed on which provider's URL was hit."""

    def fake_get_json(url: str, timeout: float) -> dict:
        for provider, entries in entries_by_provider.items():
            if provider in url:
                return {"data": entries, "meta": {"more_data_available": False}}
        return {"data": [], "meta": {"more_data_available": False}}

    monkeypatch.setattr("litbench.resolve.optimade._get_json", fake_get_json)


# --- filters and parsing ---------------------------------------------------


@pytest.mark.parametrize(
    ("formula", "expected"),
    [("Si", "Si"), ("Si8", "Si"), ("NaCl", "ClNa"), ("Fe2O3", "Fe2O3"), ("Al2O6", "AlO3")],
)
def test_reduced_formula_is_alphabetical_and_divided_down(formula, expected):
    # OPTIMADE's chemical_formula_reduced is alphabetical, not Hill, and is
    # divided by the GCD -- "Si8" matching nothing is a silent zero-result bug.
    assert reduced_formula_string(formula) == expected


def test_portable_filter_is_offered_as_a_fallback():
    # Measured 2026-08-21: Alexandria rejects chemical_formula_reduced in a
    # filter with HTTP 400. Only the mandatory-filterable subset works
    # everywhere, so it has to be in the list.
    filters = composition_filters("NaCl")
    assert filters[0] == 'chemical_formula_reduced="ClNa"'
    assert filters[1] == 'elements HAS ALL "Cl","Na" AND nelements=2'


def test_partial_occupancy_is_refused_not_rounded():
    entry = _entry("x-1", 5.43)
    entry["attributes"]["species"] = [
        {"name": "Si", "chemical_symbols": ["Si", "Ge"], "concentration": [0.5, 0.5]}
    ]
    with pytest.raises(PartialOccupancyError):
        entry_to_structure(entry)


def test_missing_geometry_is_an_error_not_an_empty_structure():
    entry = _entry("x-1", 5.43)
    del entry["attributes"]["lattice_vectors"]
    with pytest.raises(OptimadeError):
        entry_to_structure(entry)


def test_superset_query_results_are_screened_locally():
    # The portable filter returns every Na-Cl binary, Na3Cl included.
    nacl = Structure.from_spacegroup(
        225, Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )
    assert matches_stoichiometry(nacl, "NaCl")
    assert not matches_stoichiometry(nacl, "Na3Cl")


def test_unknown_id_prefix_is_refused():
    assert provider_for_id("mp-149") == "mp"
    with pytest.raises(OptimadeError):
        provider_for_id("12345")


# --- the refusal rules -----------------------------------------------------


def test_agreeing_providers_resolve_to_one_structure(monkeypatch):
    _fake_provider(
        {"materialsproject": [_entry("mp-149", 5.4437)], "alexandria": [_entry("agm1", 5.4437)]},
        monkeypatch,
    )
    resolved = resolve_from_database("Si", spacegroup=227)
    assert resolved.reference in ("mp:mp-149", "alexandria:agm1")
    assert resolved.spacegroup_number == 227


def test_two_distinct_structures_with_no_discriminant_refuse(monkeypatch):
    # Same formula, same spacegroup, genuinely different cells. S7 M3: "if the
    # top two candidates are within tolerance of each other ... do not pick one".
    _fake_provider(
        {"materialsproject": [_entry("mp-149", 5.4437), _entry("mp-16220", 14.6771)]}, monkeypatch
    )
    with pytest.raises(AmbiguousStructure) as excinfo:
        resolve_from_database("Si", spacegroup=227)
    assert set(excinfo.value.references) == {"mp:mp-149", "mp:mp-16220"}


def test_a_stated_lattice_parameter_breaks_the_tie(monkeypatch):
    _fake_provider(
        {"materialsproject": [_entry("mp-149", 5.4437), _entry("mp-16220", 14.6771)]}, monkeypatch
    )
    resolved = resolve_from_database("Si", spacegroup=227, lattice_a_angstrom=5.431)
    assert resolved.entry_id == "mp-149"


def test_a_lattice_parameter_matching_both_still_refuses(monkeypatch):
    # The discriminant only licenses an answer when it *discriminates*. Two
    # candidates inside the tolerance band is the exact case S7 M3 names.
    _fake_provider(
        {"materialsproject": [_entry("mp-a", 5.430), _entry("mp-b", 5.470)]}, monkeypatch
    )
    with pytest.raises(AmbiguousStructure):
        resolve_from_database("Si", spacegroup=227, lattice_a_angstrom=5.45, lattice_rel_tol=0.02)


def test_a_lattice_parameter_matching_neither_refuses(monkeypatch):
    # Zero agreeing candidates is a refusal too. Falling back to "closest"
    # would produce an answer for every query, which is how wrong-answer rate
    # goes up.
    _fake_provider(
        {"materialsproject": [_entry("mp-a", 5.430), _entry("mp-b", 14.677)]}, monkeypatch
    )
    with pytest.raises(AmbiguousStructure):
        resolve_from_database("Si", spacegroup=227, lattice_a_angstrom=9.0, lattice_rel_tol=0.02)


def test_spacegroup_mismatch_yields_not_found_not_a_near_miss(monkeypatch):
    _fake_provider({"materialsproject": [_entry("mp-149", 5.4437)]}, monkeypatch)
    with pytest.raises(StructureNotFound):
        resolve_from_database("Si", spacegroup=194)


def test_a_failed_provider_is_reported_on_the_answer(monkeypatch):
    def fake_get_json(url: str, timeout: float) -> dict:
        if "alexandria" in url:
            raise OptimadeError("HTTP 500 from alexandria")
        return {"data": [_entry("mp-149", 5.4437)], "meta": {"more_data_available": False}}

    monkeypatch.setattr("litbench.resolve.optimade._get_json", fake_get_json)
    resolved = resolve_from_database("Si", spacegroup=227)
    # It still answers -- but the incompleteness travels with the answer, so
    # provenance records "resolved while a provider was down".
    assert resolved.entry_id == "mp-149"
    assert resolved.complete is False
    assert resolved.report["providers_failed"] == ["alexandria"]


def test_truncation_is_recorded_as_incompleteness(monkeypatch):
    def fake_get_json(url: str, timeout: float) -> dict:
        # Claims more data but offers no cursor: we have been truncated.
        return {"data": [_entry("mp-149", 5.4437)], "meta": {"more_data_available": True}}

    monkeypatch.setattr("litbench.resolve.optimade._get_json", fake_get_json)
    _, report = gather_candidates("Si", spacegroup=227)
    assert report.providers_truncated
    assert report.complete is False


# --- the S5.1 boundary -----------------------------------------------------


def test_database_kinds_refuse_without_an_explicit_network_opt_in():
    from litbench.resolve.structure import structure_from_spec
    from litbench.schema.spec import BenchmarkSpec

    spec = BenchmarkSpec.model_validate(
        {
            "spec_id": "t",
            "paper": {"doi": "10.0/x"},
            "system": {
                "formula": "Si",
                "structure_source": {"kind": "composition_spacegroup_lattice"},
            },
            "method": {},
            "protocol": {"workflow": "equation_of_state"},
            "observables": [],
        }
    )
    with pytest.raises(NetworkNotPermitted):
        structure_from_spec(spec)


# --- live, opt-in ----------------------------------------------------------


@pytest.mark.network
def test_live_si_diamond_resolves_to_mp_149():
    resolved = resolve_from_database("Si", spacegroup=227, lattice_a_angstrom=5.431)
    assert resolved.entry_id == "mp-149"
    assert abs(conventional_lattice_a(resolved.structure) - 5.4437) < 0.01


@pytest.mark.network
def test_live_si_without_a_discriminant_refuses():
    # MP holds both diamond Si (a=5.44) and a 34-atom Fd-3m Si clathrate
    # (a=14.68). Same formula, same spacegroup, different material.
    with pytest.raises(AmbiguousStructure):
        resolve_from_database("Si", spacegroup=227)


@pytest.mark.network
def test_live_fetch_by_id():
    from litbench.resolve.optimade import fetch_by_id

    candidate = fetch_by_id("mp-149")
    assert candidate.provider == "mp"
    assert candidate.spacegroup_number == 227
