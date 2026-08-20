"""Deterministic physics validators. PLAN.md S8: 'The validator is
deterministic physics, not a second LLM.' No network call, no model call,
nothing non-reproducible belongs in this file -- ever. See PLAN.md S4.7 for
why: an LLM critic approving an implausible cutoff as "looks fine" is exactly
the "looks about right" state S0 rules out.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel

from litbench.schema.spec import BenchmarkSpec
from litbench.validate.units import UnitError, parse_quantity


class Severity(str, Enum):
    ERROR = "error"
    WARNING = "warning"


class ValidationIssue(BaseModel):
    field: str
    severity: Severity
    message: str


# PLAN.md S7 M2: "plane-wave cutoff vs. the pseudopotential family's
# recommended minimum". This table is a placeholder pending a real
# pseudopotential-family lookup (e.g. from the PAW/PSlibrary the paper's
# code uses) -- record the real source before M2 acceptance, do not treat
# these numbers as authoritative.
_MIN_RECOMMENDED_CUTOFF_EV: dict[str, float] = {
    "PBE": 400.0,
    "PBE+U": 450.0,
}

# k-point density threshold in inverse angstrom, not raw grid counts, per
# PLAN.md S7 M2's explicit instruction ("in Å⁻¹ not raw grid counts").
_MIN_KPOINT_DENSITY_INV_ANGSTROM = 0.2


def _check_kpoint_density(spec: BenchmarkSpec) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    kpoints = spec.method.kpoints
    if kpoints.is_missing():
        return issues
    if kpoints.unit not in (None, "1/angstrom", "angstrom^-1", "angstrom**-1"):
        issues.append(
            ValidationIssue(
                field="method.kpoints",
                severity=Severity.WARNING,
                message=(
                    f"k-point density given in '{kpoints.unit}', expected an "
                    "inverse-length unit (1/angstrom) -- PLAN.md S7 M2 requires "
                    "density in A^-1, not a raw grid count"
                ),
            )
        )
        return issues
    if kpoints.value is not None and kpoints.value < _MIN_KPOINT_DENSITY_INV_ANGSTROM:
        issues.append(
            ValidationIssue(
                field="method.kpoints",
                severity=Severity.WARNING,
                message=(
                    f"k-point density {kpoints.value} A^-1 is below the "
                    f"configured threshold {_MIN_KPOINT_DENSITY_INV_ANGSTROM} A^-1"
                ),
            )
        )
    return issues


def _check_cutoff_vs_pseudopotential(spec: BenchmarkSpec) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    cutoff = spec.method.cutoff
    functional = spec.method.functional
    if cutoff.is_missing() or cutoff.source.value == "not_applicable":
        return issues
    if functional.value is None:
        return issues
    minimum = _MIN_RECOMMENDED_CUTOFF_EV.get(str(functional.value))
    if minimum is None:
        return issues
    if cutoff.unit not in (None, "eV", "electron_volt"):
        issues.append(
            ValidationIssue(
                field="method.cutoff",
                severity=Severity.WARNING,
                message=f"cutoff unit '{cutoff.unit}' not eV; skipping numeric comparison",
            )
        )
        return issues
    if cutoff.value is not None and cutoff.value < minimum:
        issues.append(
            ValidationIssue(
                field="method.cutoff",
                severity=Severity.WARNING,
                message=(
                    f"cutoff {cutoff.value} eV is below the recommended minimum "
                    f"{minimum} eV for {functional.value}"
                ),
            )
        )
    return issues


def _check_spacegroup_range(spec: BenchmarkSpec) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    sg = spec.system.spacegroup
    if sg.is_missing():
        return issues
    if sg.value is not None and not (1 <= int(sg.value) <= 230):
        issues.append(
            ValidationIssue(
                field="system.spacegroup",
                severity=Severity.ERROR,
                message=f"spacegroup {sg.value} is outside the valid range 1-230",
            )
        )
    return issues


def _check_units_parse(spec: BenchmarkSpec) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    for obs in spec.observables:
        if obs.value is None or obs.unit is None:
            continue
        try:
            parse_quantity(obs.value, obs.unit)
        except UnitError as exc:
            issues.append(
                ValidationIssue(
                    field=f"observables.{obs.name}",
                    severity=Severity.ERROR,
                    message=str(exc),
                )
            )
    return issues


def _check_formation_energy_sign(spec: BenchmarkSpec) -> list[ValidationIssue]:
    """PLAN.md S7 M2: 'formation energy sign and reference-state convention.'

    Only a sanity check on sign plausibility -- the actual reference-state
    convention enforcement lives in compile/references.py (S4.2), which is
    the only module allowed to construct a reference energy. This validator
    cannot see that convention and must not try to.
    """
    issues: list[ValidationIssue] = []
    for obs in spec.observables:
        if obs.name != "formation_energy_per_atom" or obs.value is None:
            continue
        if obs.value > 5.0:
            issues.append(
                ValidationIssue(
                    field="observables.formation_energy_per_atom",
                    severity=Severity.WARNING,
                    message=(
                        f"formation energy {obs.value} eV/atom is implausibly large "
                        "in magnitude; check sign convention and reference state"
                    ),
                )
            )
    return issues


_VALIDATORS = (
    _check_kpoint_density,
    _check_cutoff_vs_pseudopotential,
    _check_spacegroup_range,
    _check_units_parse,
    _check_formation_energy_sign,
)


def run_physics_validators(spec: BenchmarkSpec) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    for validator in _VALIDATORS:
        issues.extend(validator(spec))
    return issues
