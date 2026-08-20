"""Per-observable deviation and tolerance bands. PLAN.md S7 M5: 'Scoring is
per-observable relative deviation with an explicit tolerance band per
observable type (lattice constants and formation energies do not deserve
the same tolerance).'
"""

from __future__ import annotations

# TODO(M1): PLAN.md S9 -- derive real tolerance bands from the spread across
# independent DFT studies of the same system, once the gold set includes a
# few deliberately duplicated systems. These are placeholders, not
# calibrated values; do not cite them as a result.
TOLERANCE_BANDS_PCT: dict[str, float] = {
    "lattice_a": 1.0,
    "lattice_b": 1.0,
    "lattice_c": 1.0,
    "V0": 2.0,
    "B0": 5.0,
    "B1": 10.0,
    "C11": 5.0,
    "C12": 5.0,
    "C44": 5.0,
    "formation_energy_per_atom": 15.0,
    "phonon_frequency": 5.0,
}


def relative_deviation_pct(computed: float, reference: float) -> float:
    if reference == 0:
        raise ValueError("reference value is zero; relative deviation is undefined")
    return 100.0 * (computed - reference) / abs(reference)


def within_tolerance(observable: str, deviation_pct: float) -> bool:
    band = TOLERANCE_BANDS_PCT.get(observable)
    if band is None:
        raise KeyError(f"no tolerance band registered for observable '{observable}'")
    return abs(deviation_pct) <= band
