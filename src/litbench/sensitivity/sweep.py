"""PLAN.md S4.4: 'For every field that is missing or inferred, run the
calculation across the plausible range of that field and record the
spread ... If the protocol-induced spread is larger than our deviation from
the paper, the comparison is uninformative.'
"""

from __future__ import annotations

from itertools import product
from typing import Any

from litbench.compile.protocol import SWEEP_RANGES, ChosenBy, ProtocolLock


def build_sweep_grid(protocol: ProtocolLock) -> list[dict[str, Any]]:
    """One dict per grid point, each a full param set with the swept axes
    varied and the paper-stated/already-locked params held fixed.

    If every param was `chosen_by=paper`, `sweep_axes()` is empty and this
    returns a single-point grid equal to the locked params -- PLAN.md S10
    step 5: 'the grid collapses to a single point and that is a good
    outcome -- the paper was well specified.'
    """
    axes = protocol.sweep_axes()
    fixed = {k: p.value for k, p in protocol.params.items() if p.chosen_by != ChosenBy.LITBENCH_DEFAULT}

    if not axes:
        return [dict(fixed, **{k: p.value for k, p in protocol.params.items()})]

    ranges = SWEEP_RANGES.get(protocol.workflow, {})
    axis_values = []
    for axis in axes:
        values = ranges.get(axis)
        if not values:
            raise ValueError(
                f"'{axis}' is a sweep axis (chosen_by=litbench_default) but has no "
                f"registered range in SWEEP_RANGES for workflow '{protocol.workflow}'"
            )
        axis_values.append(values)

    grid: list[dict[str, Any]] = []
    for combo in product(*axis_values):
        point = dict(fixed)
        point.update(zip(axes, combo))
        grid.append(point)
    return grid
