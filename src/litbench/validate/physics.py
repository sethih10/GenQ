"""Deterministic physics validators. PLAN.md S8: 'The validator is
deterministic physics, not a second LLM.' No network call, no model call,
nothing non-reproducible belongs in this file -- ever. See PLAN.md S4.7 for
why: an LLM critic approving an implausible cutoff as "looks fine" is exactly
the "looks about right" state S0 rules out.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel

from litbench.schema.observables import canonical_unit
from litbench.schema.spec import BenchmarkSpec
from litbench.validate.units import UnitError, normalize, parse_quantity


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
    """PLAN.md S7 M2: "every unit parses under pint **and converts to the
    canonical table**." Both halves, because a unit that parses but is not
    convertible -- an energy where a volume belongs -- is exactly the failure
    the canonical table exists to catch, and parsing alone never sees it."""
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
            continue
        canonical = canonical_unit(obs.name)
        if canonical is None:
            continue
        try:
            normalize(obs.value, obs.unit, canonical)
        except UnitError as exc:
            issues.append(
                ValidationIssue(
                    field=f"observables.{obs.name}",
                    severity=Severity.ERROR,
                    message=(
                        f"'{obs.unit}' does not convert to the canonical unit "
                        f"'{canonical}' for {obs.name}: {exc}"
                    ),
                )
            )
    return issues


# PLAN.md S7 M2: "stated spacegroup consistent with stated lattice
# parameters". Space-group number -> crystal system, by the standard
# International Tables ranges.
_CRYSTAL_SYSTEM_RANGES: tuple[tuple[int, int, str], ...] = (
    (1, 2, "triclinic"),
    (3, 15, "monoclinic"),
    (16, 74, "orthorhombic"),
    (75, 142, "tetragonal"),
    (143, 167, "trigonal"),
    (168, 194, "hexagonal"),
    (195, 230, "cubic"),
)

# Lengths in angstrom, angles in degrees. Generous enough to accept a cell
# quoted to three decimals, tight enough that a genuinely different axis
# still fails.
_LENGTH_TOL_ANGSTROM = 1e-3
_ANGLE_TOL_DEGREES = 1e-2


def crystal_system(spacegroup: int) -> str:
    for low, high, system in _CRYSTAL_SYSTEM_RANGES:
        if low <= spacegroup <= high:
            return system
    raise ValueError(f"spacegroup {spacegroup} is outside 1-230")


def _close(x: float, y: float, tol: float) -> bool:
    return abs(x - y) <= tol


def _lattice_violations(system: str, cell: dict[str, float]) -> list[str]:
    """Metric constraints the crystal system imposes, checked only against
    the parameters the paper actually stated. A cell with `a` and `c` but no
    angles is checked on `a`/`c` alone -- absent parameters stay absent
    (PLAN.md S8); they are not filled in with the ideal value and then
    "verified" against it, which would make this validator always pass."""
    a, b, c = cell.get("a"), cell.get("b"), cell.get("c")
    alpha, beta, gamma = cell.get("alpha"), cell.get("beta"), cell.get("gamma")
    problems: list[str] = []

    def want_equal(name_x: str, x, name_y: str, y) -> None:
        if x is not None and y is not None and not _close(x, y, _LENGTH_TOL_ANGSTROM):
            problems.append(f"{system} requires {name_x} == {name_y}, got {x} != {y}")

    def want_angle(name: str, value, expected: float) -> None:
        if value is not None and not _close(value, expected, _ANGLE_TOL_DEGREES):
            problems.append(f"{system} requires {name} == {expected}, got {value}")

    if system == "cubic":
        want_equal("a", a, "b", b)
        want_equal("b", b, "c", c)
        for name, value in (("alpha", alpha), ("beta", beta), ("gamma", gamma)):
            want_angle(name, value, 90.0)
    elif system == "tetragonal":
        want_equal("a", a, "b", b)
        for name, value in (("alpha", alpha), ("beta", beta), ("gamma", gamma)):
            want_angle(name, value, 90.0)
    elif system == "hexagonal":
        want_equal("a", a, "b", b)
        want_angle("alpha", alpha, 90.0)
        want_angle("beta", beta, 90.0)
        want_angle("gamma", gamma, 120.0)
    elif system == "trigonal":
        # Two legal settings: hexagonal axes (a=b, 90/90/120) or
        # rhombohedral axes (a=b=c, alpha=beta=gamma != 90). Accepting either
        # is not laxness -- both are correct descriptions of the same group,
        # and papers use both.
        hexagonal_ok = not _lattice_violations("hexagonal", cell)
        rhombohedral_ok = not (
            (a is not None and b is not None and not _close(a, b, _LENGTH_TOL_ANGSTROM))
            or (b is not None and c is not None and not _close(b, c, _LENGTH_TOL_ANGSTROM))
            or (
                alpha is not None
                and beta is not None
                and not _close(alpha, beta, _ANGLE_TOL_DEGREES)
            )
            or (
                beta is not None
                and gamma is not None
                and not _close(beta, gamma, _ANGLE_TOL_DEGREES)
            )
        )
        if not hexagonal_ok and not rhombohedral_ok:
            problems.append(
                "trigonal cell matches neither hexagonal axes (a=b, alpha=beta=90, "
                f"gamma=120) nor rhombohedral axes (a=b=c, alpha=beta=gamma): {cell}"
            )
    elif system == "orthorhombic":
        for name, value in (("alpha", alpha), ("beta", beta), ("gamma", gamma)):
            want_angle(name, value, 90.0)
    elif system == "monoclinic":
        # b-unique is the standard setting, but c-unique appears in older
        # literature, so a single non-90 angle among the three is acceptable
        # wherever it sits; two or more is not.
        stated = [v for v in (alpha, beta, gamma) if v is not None]
        non_right = [v for v in stated if not _close(v, 90.0, _ANGLE_TOL_DEGREES)]
        if len(non_right) > 1:
            problems.append(
                f"monoclinic allows one non-90 angle, got {len(non_right)}: {non_right}"
            )
    # triclinic constrains nothing.
    return problems


def _check_spacegroup_lattice_consistency(spec: BenchmarkSpec) -> list[ValidationIssue]:
    """PLAN.md S7 M2's last validator.

    Compares the stated space group against the cell the paper says it
    *used* (`system.lattice`), never against the cell it reports as a result
    (`observables.lattice_*`) -- a relaxation legitimately changes the
    latter, and flagging that as an inconsistency would be a false positive
    on every well-behaved paper.
    """
    issues: list[ValidationIssue] = []
    sg = spec.system.spacegroup
    if sg.is_missing() or sg.value is None:
        return issues
    try:
        system = crystal_system(int(sg.value))
    except ValueError:
        return issues  # _check_spacegroup_range already reported this

    cell = {
        name: getattr(spec.system.lattice, name).value
        for name in ("a", "b", "c", "alpha", "beta", "gamma")
        if not getattr(spec.system.lattice, name).is_missing()
    }
    if not cell:
        return issues

    for problem in _lattice_violations(system, cell):
        issues.append(
            ValidationIssue(
                field="system.lattice",
                severity=Severity.ERROR,
                message=(
                    f"spacegroup {sg.value} is {system}, but the stated input cell "
                    f"is inconsistent with it: {problem}"
                ),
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
    _check_spacegroup_lattice_consistency,
    _check_units_parse,
    _check_formation_energy_sign,
)


def run_physics_validators(spec: BenchmarkSpec) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    for validator in _VALIDATORS:
        issues.extend(validator(spec))
    return issues
