import pytest

from litbench.validate.units import UnitError, normalize, parse_quantity


def test_parse_and_normalize_roundtrip():
    assert normalize(1.0, "GPa", "GPa") == pytest.approx(1.0)


def test_normalize_converts_units():
    # 1 eV/angstrom**3 in GPa
    assert normalize(1.0, "eV / angstrom ** 3", "GPa") == pytest.approx(160.21766, rel=1e-3)


def test_dimensionality_mismatch_raises_unit_error():
    with pytest.raises(UnitError):
        normalize(1.0, "eV", "GPa")


def test_garbage_unit_raises_unit_error():
    with pytest.raises(UnitError):
        parse_quantity(1.0, "not-a-real-unit")
