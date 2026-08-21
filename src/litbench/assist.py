"""`litbench assist` -- the whole judgement about one paper, in one place.

Every other command answers one question. This one answers the question a
person actually has: **can this paper be benchmarked, and if not, why not?**

It is deliberately read-only and cheap. It runs the extraction status, the
deterministic physics validators, the S4.3 functional check, the structure
resolution path, the S4.1 protocol lock and the S9 cost estimate, and it reads
any results that already exist -- but it submits nothing and spends nothing.
That is what makes it safe to run on anything, which is what makes it the
first thing to run.

The output is written to be *read by a human who is deciding something*, so
every refusal names the rule it is applying and what would change the answer.
A tool that says "cannot run" without saying what would fix it has moved the
work rather than done it.
"""

from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Any, Optional

# Measured on an MI250X GCD, 8-atom cell (NOTES/gcd-timing.md). The first
# point in a batch pays for loading the model; the rest are ~35x cheaper.
FIRST_POINT_SECONDS = 18.4
MARGINAL_POINT_SECONDS = 0.4


@dataclass
class Finding:
    """One thing worth telling the operator. `level` drives presentation, and
    `fix` is mandatory in spirit: a finding with no fix is a complaint."""

    level: str  # "ok" | "note" | "warn" | "block"
    title: str
    detail: str = ""
    fix: str = ""


@dataclass
class Assessment:
    spec_id: str
    findings: list[Finding] = dc_field(default_factory=list)
    fields: dict[str, str] = dc_field(default_factory=dict)
    outcomes: dict[str, Any] = dc_field(default_factory=dict)
    sweep_axes: list[str] = dc_field(default_factory=list)
    grid_points: int = 0
    observables: list[str] = dc_field(default_factory=list)
    references: dict[str, Any] = dc_field(default_factory=dict)
    results: list[dict[str, Any]] = dc_field(default_factory=list)

    def add(self, level: str, title: str, detail: str = "", fix: str = "") -> None:
        self.findings.append(Finding(level, title, detail, fix))

    @property
    def blockers(self) -> list[Finding]:
        return [f for f in self.findings if f.level == "block"]

    @property
    def runnable(self) -> bool:
        return not self.blockers

    def completeness(self) -> tuple[int, int]:
        """How much of what the spec *could* say, it says. Not a quality
        score -- an underspecified paper is a finding, not a failure (S0)."""
        known = [v for v in self.fields.values() if v != "missing"]
        return len(known), len(self.fields)

    def gcd_seconds(self, n_potentials: int = 1) -> float:
        """S5.2's batching, applied: one array task per potential pays the
        model-load cost once, then marginal points."""
        if self.grid_points <= 0:
            return 0.0
        per_potential = FIRST_POINT_SECONDS + (self.grid_points - 1) * MARGINAL_POINT_SECONDS
        return per_potential * max(n_potentials, 1)


def _field_source(field: Any) -> str:
    source = getattr(field, "source", None)
    return getattr(source, "value", "missing") if source is not None else "missing"


def assess(
    spec,
    site=None,
    registry=None,
    results_root: Optional[Path] = None,
    manifest=None,
) -> Assessment:
    """Everything knowable about this spec without spending anything."""
    from litbench.compile.protocol import lock_protocol
    from litbench.schema.spec import Outcome
    from litbench.score.outcome import classify_outcome
    from litbench.sensitivity.sweep import build_sweep_grid
    from litbench.validate.physics import Severity, run_physics_validators

    assessment = Assessment(spec_id=spec.spec_id)

    # --- 1. what the paper said -------------------------------------------
    for name in type(spec.method).model_fields:
        assessment.fields[f"method.{name}"] = _field_source(getattr(spec.method, name))
    assessment.fields["system.spacegroup"] = _field_source(spec.system.spacegroup)
    for name in ("a", "b", "c"):
        assessment.fields[f"lattice.{name}"] = _field_source(getattr(spec.system.lattice, name))

    known, total = assessment.completeness()
    missing = [k for k, v in assessment.fields.items() if v == "missing"]
    if missing:
        assessment.add(
            "note",
            f"{len(missing)} of {total} method/system fields are `missing`",
            ", ".join(missing),
            "This is data, not a defect. S7 M6's deliverable IS this number.",
        )

    assessment.observables = [o.name for o in spec.observables]
    assessment.references = {
        o.name: {"value": o.value, "unit": o.unit} for o in spec.observables if o.value is not None
    }
    if not assessment.references:
        assessment.add(
            "warn",
            "no reference values -- nothing to score against",
            "The spec carries no observable with a stated value.",
            "Add the paper's reported numbers, each with an evidence span.",
        )

    # --- 2. deterministic physics (never an LLM, S4.7) ---------------------
    for issue in run_physics_validators(spec):
        assessment.add(
            "block" if issue.severity == Severity.ERROR else "warn",
            f"{issue.field}: {issue.message}",
            fix="Fix the spec, or the validator if the validator is wrong.",
        )

    # --- 3. is this comparable to our potentials at all? (S4.3) ------------
    if registry is not None:
        for potential in registry.potentials.values():
            outcome = classify_outcome(spec, potential.training_functional)
            assessment.outcomes[potential.name] = outcome
            if not potential.is_runnable():
                assessment.add(
                    "note",
                    f"{potential.name}: not gated ({potential.rocm_status.value})",
                    potential.notes or "",
                    "make check-site — S5.8: no potential runs until it passes.",
                )
            elif outcome.outcome == Outcome.FUNCTIONAL_OUT_OF_DISTRIBUTION:
                assessment.add(
                    "block",
                    f"{potential.name}: functional_out_of_distribution",
                    outcome.reason,
                    "Use a potential trained on this functional, or pass "
                    "--allow-functional-mismatch and label every number with it.",
                )
            elif outcome.outcome != Outcome.RESOLVED:
                assessment.add("warn", f"{potential.name}: {outcome.outcome.value}", outcome.reason)

    # --- 4. can we build the structure? ------------------------------------
    source = spec.system.structure_source
    if source.kind in ("database_id", "composition_spacegroup_lattice"):
        assessment.add(
            "note",
            f"structure resolves via OPTIMADE ({source.kind})",
            "Control plane only; refuses when the databases disagree.",
            "litbench resolve <spec> --out structure.cif --allow-network",
        )
    elif source.kind == "unresolvable":
        assessment.add(
            "block",
            "structure is unresolvable",
            "S7 M1's fourth resolution path. The paper does not pin its cell.",
            "Nothing fixes this but a different paper, or the authors' CIF.",
        )

    # --- 5. the protocol lock and what it costs (S4.1, S4.4, S9) -----------
    try:
        lock = lock_protocol(spec)
        assessment.sweep_axes = lock.sweep_axes()
        assessment.grid_points = len(build_sweep_grid(lock))
    except Exception as exc:  # a spec that will not lock cannot be run
        assessment.add("block", "protocol will not lock", str(exc))

    if assessment.sweep_axes:
        assessment.add(
            "note",
            f"{len(assessment.sweep_axes)} protocol parameter(s) litbench must choose",
            ", ".join(assessment.sweep_axes),
            "Each becomes a sweep axis; the spread across them is S4.4's "
            "protocol bound, and it is what decides `informative`.",
        )
    else:
        assessment.add(
            "ok",
            "the paper fully specifies its protocol",
            "The sweep grid collapses to a single point.",
            "S10 step 5: 'that is a good outcome'.",
        )

    # --- 6. anything already run? ------------------------------------------
    if manifest is not None and results_root is not None:
        from litbench.execute.collect import collect_results

        try:
            assessment.results = collect_results(manifest, Path(results_root))
        except Exception:
            assessment.results = []
    return assessment
