"""The pilot report: what one batched sweep actually produced.

`make bench-quick` ends here. The point is to answer, in one page and from
real numbers, the two questions a pilot has to answer:

1. **Does the machinery work end to end?** -- every row carries full S5.5
   provenance, and the report says so per row rather than in prose.
2. **Would this scale?** -- the measured GCD-seconds per sweep point,
   extrapolated to a corpus, checked against the actual allocation. PLAN.md
   S9 requires this estimate to be redone from measured MI250X numbers with
   cuEquivariance off, because "a CUDA number will be optimistic by an
   unknown factor".

What it deliberately does NOT do is score against the paper. That needs the
reference values a real extraction produces, and the M4 gold-set numbers that
bound extraction error (S4.6). A deviation reported without those is exactly
the bare number S8 forbids. What *is* real here is the protocol spread from
S4.4 -- measured across the sweep, not asserted -- so that is what gets
reported.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

# PLAN.md S5.5's required fields. A result whose provenance is missing any of
# these is not reportable, so the report says which rows are and are not.
REQUIRED_PROVENANCE = (
    "code_git_sha",
    "container_image_identifier",
    "potential",
    "protocol_params_used",
    "slurm",
    "runtime",
)


def provenance_complete(provenance: dict[str, Any]) -> list[str]:
    """Missing S5.5 fields, empty if the record is complete."""
    missing = [k for k in REQUIRED_PROVENANCE if not provenance.get(k)]
    potential = provenance.get("potential") or {}
    if not potential.get("weights_sha256"):
        missing.append("potential.weights_sha256")
    return missing


def corpus_estimate(
    seconds_per_point: float,
    points_per_spec: int,
    n_specs: int,
    n_potentials: int,
    allocation_gpu_hours: Optional[float] = None,
) -> dict[str, Any]:
    """PLAN.md S9's sweep-cost estimate, redone from a measured number.

    Deliberately linear and stated as such: batching amortises model loading
    across a task, so the per-point cost inside a batch is *lower* than a
    lone point's, which makes this an upper bound rather than a guess in an
    unknown direction. An honest over-estimate is usable for a budget; an
    optimistic one is how a corpus size gets committed to that we cannot
    afford.
    """
    evaluations = points_per_spec * n_specs * n_potentials
    gcd_hours = evaluations * seconds_per_point / 3600.0
    out: dict[str, Any] = {
        "seconds_per_point_measured": seconds_per_point,
        "points_per_spec": points_per_spec,
        "n_specs": n_specs,
        "n_potentials": n_potentials,
        "evaluations": evaluations,
        "gcd_hours": gcd_hours,
        "basis": "measured on one MI250X GCD, float64, cuEquivariance off",
    }
    if allocation_gpu_hours:
        out["allocation_gpu_hours"] = allocation_gpu_hours
        out["fraction_of_allocation"] = gcd_hours / allocation_gpu_hours
    return out


def _fmt(value: Any, digits: int = 4) -> str:
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def unmatched_references(
    references: dict[str, dict[str, Any]],
    observables: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Reference values the run produced no comparable observable for.

    Silently omitting these is the failure S8 names. Measured instance: the
    M0.5 ordinary paper reports a *lattice constant* (3.92 A) and the EOS
    workflow emits V0, B0 and B1 -- so `lattice_a` carried a stated reference
    with an evidence span and simply vanished from the report. A reader would
    have concluded the paper reported one observable when it reported two.

    Deliberately *reported*, not silently converted. For that paper
    a = (5 * V0)**(1/3) is a correct conversion, but only because the cell is
    cubic with five atoms -- facts that live in the structure, not in the
    observable. A conversion that is right here and wrong for a hexagonal cell
    is exactly the quiet default S8 forbids, so the report names the gap and
    leaves the judgement to a human.
    """
    out: list[dict[str, Any]] = []
    for name, ref in sorted(references.items()):
        if ref.get("value") is None or name in observables:
            continue
        out.append(
            {
                "observable": name,
                "reference": ref.get("value"),
                "reference_unit": ref.get("unit"),
                "reference_source": ref.get("source"),
            }
        )
    return out


def compare_to_reference(
    rows: list[dict[str, Any]],
    references: dict[str, dict[str, Any]],
    observables: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Deviation against the paper, with S4.4's protocol bound beside it.

    S4.4's decision rule, applied literally: "If the protocol-induced spread is
    larger than our deviation from the paper, the comparison is
    **uninformative** and must be reported as such -- not as a model score."

    The third leg of S4.6's attribution -- the extraction bound -- is NOT
    computed here, because it does not exist yet: it comes from M4's gold-set
    per-field precision, and inventing a number for it would be the exact
    failure S8 forbids. So the verdict distinguishes `informative` (deviation
    clears the protocol bound) from `uninformative` (it does not), and every
    row is explicit that the model/extraction split is still unresolved.
    """
    from litbench.execute.collect import observable_spread

    out: list[dict[str, Any]] = []
    for name in observables:
        ref = references.get(name)
        if not ref or ref.get("value") is None:
            continue

        for key, stats in sorted(observable_spread(rows, name).items()):
            ref_value = float(ref["value"])
            deviation_pct = (stats["mean"] - ref_value) / abs(ref_value) * 100.0
            protocol_pct = stats["range_pct_of_mean"] or 0.0
            out.append(
                {
                    "observable": name,
                    "group": key,
                    "reference": ref_value,
                    "reference_unit": ref.get("unit"),
                    "reference_source": ref.get("source"),
                    "computed_mean": stats["mean"],
                    "deviation_pct": deviation_pct,
                    "protocol_bound_pct": protocol_pct,
                    "verdict": (
                        "informative"
                        if abs(deviation_pct) > protocol_pct
                        else "uninformative"
                    ),
                }
            )
    return out


def build_report(
    rows: list[dict[str, Any]],
    observables: tuple[str, ...] = ("V0", "B0", "B1"),
    allocation_gpu_hours: Optional[float] = None,
    corpus_sizes: tuple[int, ...] = (40, 400),
    references: Optional[dict[str, dict[str, Any]]] = None,
    reference_note: Optional[str] = None,
) -> str:
    """Markdown. One section per question the pilot has to answer."""
    from litbench.execute.collect import observable_spread

    if not rows:
        return "# litbench quick benchmark\n\nNo results collected.\n"

    lines: list[str] = ["# litbench quick benchmark", ""]

    spec_ids = sorted({r.get("spec_id") for r in rows if r.get("spec_id")})
    potentials = sorted({r.get("potential_name") for r in rows if r.get("potential_name")})
    workflows = sorted({r.get("workflow") for r in rows if r.get("workflow")})
    lines += [
        f"- specs: {', '.join(map(str, spec_ids))}",
        f"- potentials: {', '.join(map(str, potentials))}",
        f"- workflows: {', '.join(map(str, workflows))}",
        f"- sweep points collected: **{len(rows)}**",
        "",
    ]

    # --- 1. the protocol spread (S4.4), measured -------------------------
    lines += [
        "## Protocol-induced spread",
        "",
        "PLAN.md S4.4: *\"If the protocol-induced spread is larger than our deviation",
        "from the paper, the comparison is **uninformative** and must be reported as",
        "such -- not as a model score.\"* This is that spread, measured across the",
        "sweep rather than asserted. It is the error bar S4.6 requires before any",
        "deviation can be quoted.",
        "",
        "| observable | n | min | max | mean | range | range % of mean |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in observables:
        for key, stats in sorted(observable_spread(rows, name).items()):
            pct = stats["range_pct_of_mean"]
            lines.append(
                f"| {name} ({key}) | {stats['n_points']} | {_fmt(stats['min'])} | "
                f"{_fmt(stats['max'])} | {_fmt(stats['mean'])} | {_fmt(stats['range'])} | "
                f"{_fmt(pct, 2) if pct is not None else 'n/a'} |"
            )
    lines.append("")

    # --- 2. per-point results --------------------------------------------
    #
    # Show what each point CHANGED relative to the baseline, not its whole
    # param set. Under a one-factor-at-a-time design every point differs in
    # exactly one axis, and printing the full set makes distinct points look
    # like duplicates -- which is how a sweep gets mistaken for a bug.
    ordered = sorted(rows, key=lambda r: (r.get("point_index") or 0))
    baseline = ordered[0].get("protocol_params") or {}
    lines += [
        "## Per sweep point",
        "",
        "Each row names only what it varied from the baseline (point 0).",
        "",
        "| # | " + " | ".join(observables) + " | varied | s |",
        "|---:|" + "---:|" * len(observables) + "---|---:|",
    ]
    for row in ordered:
        values = " | ".join(_fmt(row.get(name)) for name in observables)
        params = row.get("protocol_params") or {}
        changed = {k: v for k, v in params.items() if baseline.get(k) != v}
        shown = ", ".join(f"`{k}`={v}" for k, v in sorted(changed.items())) or "_baseline_"
        lines.append(
            f"| {row.get('point_index')} | {values} | {shown} | "
            f"{_fmt(row.get('wall_seconds'), 1)} |"
        )
    lines.append("")

    # --- 3. provenance (S5.5) --------------------------------------------
    incomplete = [
        (r.get("task_id"), provenance_complete(r.get("provenance") or {}))
        for r in rows
    ]
    bad = [(t, m) for t, m in incomplete if m]
    lines += ["## Provenance", ""]
    if bad:
        lines.append(f"**{len(bad)} row(s) are NOT reportable** (PLAN.md S5.5):")
        for task_id, missing in bad[:10]:
            lines.append(f"- `{task_id}`: missing {missing}")
    else:
        first = (rows[0].get("provenance") or {})
        lines += [
            f"All {len(rows)} rows carry a complete S5.5 record.",
            "",
            f"- code git SHA: `{first.get('code_git_sha')}`",
            f"- image: `{first.get('container_image_identifier')}`",
            f"- potential: `{(first.get('potential') or {}).get('name')}` "
            f"`{(first.get('potential') or {}).get('version')}`, "
            f"weights sha256 `{str((first.get('potential') or {}).get('weights_sha256'))[:16]}...`",
            f"- node: `{(first.get('slurm') or {}).get('node')}`, "
            f"device: `{(first.get('runtime') or {}).get('device_name', 'cpu')}`",
        ]
    lines.append("")

    # --- 4. does this scale? ---------------------------------------------
    per_point = [r.get("wall_seconds") for r in rows if r.get("wall_seconds")]
    lines += ["## Would this scale?", ""]
    if per_point:
        measured = sum(per_point) / len(per_point)
        marginal = (
            sum(sorted(per_point)[:-1]) / (len(per_point) - 1) if len(per_point) > 1 else measured
        )
        lines += [
            f"The first point in a batch pays for loading the model ({max(per_point):.1f} s); "
            f"every subsequent point costs **{marginal:.1f} s**. That ratio is the whole "
            "argument for PLAN.md S5.2's batching -- one array task per sweep point would "
            f"have paid the load cost {len(per_point)} times instead of once.",
            "",
        ]
        points_per_spec = max(1, len(rows) // max(1, len(spec_ids) * len(potentials)))
        lines += [
            f"Measured **{measured:.1f} s per sweep point** on one MI250X GCD "
            "(float64, cuEquivariance off -- CUDA-derived numbers are not valid "
            "here, PLAN.md S5.8).",
            "",
            "| corpus | evaluations | GCD-hours | % of allocation |",
            "|---:|---:|---:|---:|",
        ]
        for n_specs in corpus_sizes:
            est = corpus_estimate(
                measured, points_per_spec, n_specs, len(potentials), allocation_gpu_hours
            )
            frac = est.get("fraction_of_allocation")
            lines.append(
                f"| {n_specs} papers | {est['evaluations']} | {est['gcd_hours']:.1f} | "
                f"{f'{frac * 100:.1f}%' if frac is not None else 'n/a'} |"
            )
        lines += [
            "",
            "Linear in sweep points and an **upper bound**: batching amortises model "
            "loading across a task, so the marginal point inside a batch costs less "
            "than a lone one. An honest over-estimate is usable for a budget; an "
            "optimistic one is how a corpus size gets committed to that cannot be "
            "afforded (PLAN.md S9).",
        ]
    lines.append("")

    comparisons = compare_to_reference(rows, references or {}, observables) if references else []
    orphans = unmatched_references(references or {}, observables) if references else []
    if comparisons:
        lines += [
            "## Against the paper",
            "",
        ]
        if reference_note:
            lines += [reference_note, ""]
        lines += [
            "| observable | reference | computed | deviation | protocol bound | verdict |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for c in comparisons:
            lines.append(
                f"| {c['observable']} | {_fmt(c['reference'])} | "
                f"{_fmt(c['computed_mean'])} | {c['deviation_pct']:+.2f}% | "
                f"±{c['protocol_bound_pct']:.2f}% | **{c['verdict']}** |"
            )
        lines += [
            "",
            "`informative` means the deviation clears S4.4's protocol bound: our own "
            "unstated protocol choices cannot account for it. `uninformative` would "
            "mean they could, and S4.4 requires saying so rather than reporting a "
            "model score.",
            "",
            "### What is still missing from the attribution",
            "",
            "S4.6 wants three bounded parts. Two are here:",
            "",
            "- **Protocol error** — measured above, from the sweep.",
            "- **Extraction error** — *not quantified.* It comes from M4's gold-set "
            "per-field precision, which does not exist yet. Every observable above is "
            "`source: stated` and was read from the study's own machine-readable "
            "record, so the extraction contribution is small by construction; but "
            "\"small by construction\" is an argument, not a bound, and S8 forbids "
            "substituting a number for it.",
            "- **Model error** — therefore *not separable* yet. The residual after the "
            "protocol bound is mostly model error, but until the extraction bound is "
            "real the split is S4.6's `indeterminate`.",
            "",
        ]
        if orphans:
            lines += [
                "### Reported by the paper, not compared here",
                "",
                "These carry a stated value and an evidence span, and this workflow "
                "emits no observable to compare them against. Listed rather than "
                "dropped: omitting them would understate what the paper reported, "
                "which is the measurement S7 M6 exists to make (S8).",
                "",
                "| observable | reference | unit | source |",
                "|---|---:|---|---|",
            ]
            for o in orphans:
                lines.append(
                    f"| {o['observable']} | {_fmt(o['reference'])} | "
                    f"{o['reference_unit'] or ''} | {o['reference_source'] or ''} |"
                )
            lines.append("")
    else:
        lines += [
            "## What this is not",
            "",
            "No deviation against the paper is reported: this spec carries no reference",
            "values. That needs a real extraction, and the M4 gold-set numbers that bound",
            "extraction error; without both, a deviation is the bare number PLAN.md S8",
            "forbids. The protocol spread above is real and measured; the model error is",
            "not yet separable from it (S4.6).",
            "",
        ]
    return "\n".join(lines)


def references_from_spec(spec) -> dict[str, dict[str, Any]]:
    """The paper's reported values, keyed by observable name."""
    return {
        obs.name: {"value": obs.value, "unit": obs.unit, "source": obs.source.value}
        for obs in spec.observables
        if obs.value is not None
    }


def write_report(rows: list[dict[str, Any]], out_dir: Path | str, **kwargs) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "quick.md"
    path.write_text(build_report(rows, **kwargs))
    return path
