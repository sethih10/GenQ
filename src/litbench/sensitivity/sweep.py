"""PLAN.md S4.4: 'For every field that is missing or inferred, run the
calculation across the plausible range of that field and record the
spread ... If the protocol-induced spread is larger than our deviation from
the paper, the comparison is uninformative.'

**Two designs, and the choice is now made from a measured number.** S9 left it
open -- "Use the M0-C timing to decide between an exhaustive grid,
one-factor-at-a-time, or a screening design, and check the answer against the
actual allocation before committing." M0-C measured the cost on one MI250X GCD
(NOTES/gcd-timing.md): 18.4 s for the first point in a batch, which is almost
all model loading, then 0.4 s for each point after it. So, for an EOS spec
that states nothing:

| design | EOS points | GCD-time per spec |
|---|---:|---:|
| `ofat` (default) | 9 | ~22 s |
| `grid` (exhaustive) | 144 | ~1.2 min |

At 400 papers x 2 potentials that is ~4.8 GCD-hours versus ~77 -- 0.1% of a
5000-hour allocation against 1.5%. Both are affordable; the difference is that
one leaves room for the corpus to grow and for a second potential, and the
other spends the M6 budget on interaction terms nobody asked for.

**`ofat` is also the more faithful reading of S4.4**, which says "vary *each*
missing/uncertain field ... and record the spread" -- one factor at a time,
around a baseline. The exhaustive grid additionally measures interactions
between protocol knobs, which is a real thing to want but not what S4.6's
protocol *bound* needs: that bound is "how much could our own choices have
moved this number", and the widest single-factor excursion answers it.

Use `grid` when a specific interaction is suspected, and say so when reporting.
"""

from __future__ import annotations

from itertools import product
from typing import Any, Literal

from litbench.compile.protocol import SWEEP_RANGES, ChosenBy, ProtocolLock

SweepDesign = Literal["ofat", "grid"]


def _fixed_params(protocol: ProtocolLock) -> dict[str, Any]:
    """Params the paper stated, held at their stated values throughout."""
    return {
        k: p.value
        for k, p in protocol.params.items()
        if p.chosen_by != ChosenBy.LITBENCH_DEFAULT
    }


def _baseline(protocol: ProtocolLock) -> dict[str, Any]:
    """Every param at its locked value -- paper-stated where stated, litbench's
    documented default where not. This is the point a real run would use if
    there were no sweep at all, which is what makes it the right centre."""
    return {k: p.value for k, p in protocol.params.items()}


def _axis_values(protocol: ProtocolLock, axis: str) -> list[Any]:
    values = SWEEP_RANGES.get(protocol.workflow, {}).get(axis)
    if not values:
        raise ValueError(
            f"'{axis}' is a sweep axis (chosen_by=litbench_default) but has no "
            f"registered range in SWEEP_RANGES for workflow '{protocol.workflow}'. "
            "A param litbench chose but cannot sweep is a silent default with "
            "extra steps (PLAN.md S8)."
        )
    return values


def build_sweep_grid(
    protocol: ProtocolLock, design: SweepDesign = "ofat"
) -> list[dict[str, Any]]:
    """One dict per evaluation point.

    If every param was `chosen_by=paper`, `sweep_axes()` is empty and this
    returns a single point equal to the locked params -- PLAN.md S10 step 5:
    'the grid collapses to a single point and that is a good outcome -- the
    paper was well specified.'
    """
    axes = protocol.sweep_axes()
    baseline = _baseline(protocol)
    if not axes:
        return [baseline]

    if design == "grid":
        fixed = _fixed_params(protocol)
        points: list[dict[str, Any]] = []
        for combo in product(*(_axis_values(protocol, axis) for axis in axes)):
            point = dict(fixed)
            point.update(zip(axes, combo))
            points.append(point)
        return points

    if design != "ofat":
        raise ValueError(f"unknown sweep design '{design}'; known: ofat, grid")

    # One factor at a time: the baseline, then each axis moved alone through
    # its plausible range. Deduplicated, because an axis whose range contains
    # the baseline value would otherwise repeat it.
    points = [dict(baseline)]
    seen = {_fingerprint(baseline)}
    for axis in axes:
        for value in _axis_values(protocol, axis):
            point = dict(baseline)
            point[axis] = value
            key = _fingerprint(point)
            if key not in seen:
                seen.add(key)
                points.append(point)
    return points


def _fingerprint(point: dict[str, Any]) -> tuple:
    return tuple(sorted((k, repr(v)) for k, v in point.items()))
