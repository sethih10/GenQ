import pytest

pymatgen = pytest.importorskip("pymatgen")

from litbench.resolve.structure import (
    AmbiguousStructure,
    dedupe_candidates,
    generate_prototype_structure,
)


def test_diamond_si_has_eight_atoms_in_conventional_cell():
    # Conventional cubic cell, not the 2-atom primitive cell: FCC lattice (4
    # points) x 2-atom basis = 8. Verified against Si-Si bond length 2.35 A.
    structure = generate_prototype_structure(["Si"], "diamond", 5.43)
    assert len(structure) == 8
    assert all(site.specie.symbol == "Si" for site in structure)
    assert structure.get_distance(0, 1) == pytest.approx(2.351, abs=1e-2)


def test_fcc_cu_has_four_atoms():
    structure = generate_prototype_structure(["Cu"], "fcc", 3.61)
    assert len(structure) == 4


def test_bcc_fe_has_two_atoms():
    structure = generate_prototype_structure(["Fe"], "bcc", 2.87)
    assert len(structure) == 2


def test_rocksalt_nacl_has_eight_atoms():
    structure = generate_prototype_structure(["Na", "Cl"], "rocksalt", 5.64)
    assert len(structure) == 8


def test_wrong_species_count_raises():
    with pytest.raises(ValueError):
        generate_prototype_structure(["Si", "Ge"], "diamond", 5.43)


def test_unknown_prototype_raises():
    with pytest.raises(ValueError):
        generate_prototype_structure(["Si"], "wurtzite-but-not-really", 5.43)


def test_dedupe_identical_structures_returns_one():
    a = generate_prototype_structure(["Si"], "diamond", 5.43)
    b = generate_prototype_structure(["Si"], "diamond", 5.4301)  # essentially identical
    result = dedupe_candidates([a, b])
    assert len(result) == 8  # returned the (deduplicated) structure, not a list


def test_dedupe_distinct_structures_raises_ambiguous():
    diamond = generate_prototype_structure(["Si"], "diamond", 5.43)
    fcc = generate_prototype_structure(["Si"], "fcc", 3.9)
    with pytest.raises(AmbiguousStructure) as exc_info:
        dedupe_candidates([diamond, fcc])
    assert len(exc_info.value.candidates) == 2
