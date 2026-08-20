"""Protocol lock. PLAN.md S4.1: 'Before any workflow runs, translate the
paper's stated settings into workflow parameters, and record every
parameter we had to choose ourselves.'

This is distinct from extraction's `SourceTag` (stated/inferred/missing on
what the *paper* says) -- `ChosenBy` records what workflow parameter
*litbench actually used*, which may come from the paper, from a litbench
default, or from a sensitivity-sweep point (S4.4). Conflating the two was
explicitly avoided when designing BenchmarkSpec (schema/spec.py).
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel

from litbench.schema.spec import BenchmarkSpec, Field


class ChosenBy(str, Enum):
    PAPER = "paper"
    LITBENCH_DEFAULT = "litbench_default"
    SWEEP = "sweep"


class ProtocolParam(BaseModel):
    value: Any
    chosen_by: ChosenBy


class ProtocolLock(BaseModel):
    workflow: str
    params: dict[str, ProtocolParam]

    def sweep_axes(self) -> list[str]:
        """Params litbench had to choose itself -- these are the sensitivity
        sweep's axes (S4.4). If this list is empty, the paper was fully
        specified and the sweep grid collapses to a single point (S10 step 5:
        'that is a good outcome')."""
        return [k for k, p in self.params.items() if p.chosen_by == ChosenBy.LITBENCH_DEFAULT]


# PLAN.md S10 worked example / hypothesis to confirm during M0.5: "the 2016
# Delta-protocol lineage used 7 points spanning +/-6% with a Birch-Murnaghan
# fit." These are litbench's fallback defaults when a paper doesn't state
# its own -- NOT an assumption to encode as ground truth, confirm against
# each paper's SI before trusting a specific instance.
_EOS_DEFAULTS: dict[str, Any] = {
    "n_volume_points": 7,
    "volume_range_pct": 6,
    "eos_fit_form": "birch_murnaghan",
}

# Plausible alternative values for the sensitivity sweep (S4.4), used when a
# param falls back to a default. sensitivity/sweep.py builds the grid from
# these.
SWEEP_RANGES: dict[str, dict[str, list[Any]]] = {
    "equation_of_state": {
        "n_volume_points": [5, 7, 11],
        "volume_range_pct": [4, 6, 8],
        "eos_fit_form": ["birch_murnaghan", "vinet"],
    }
}

_DEFAULTS_BY_WORKFLOW: dict[str, dict[str, Any]] = {
    "equation_of_state": _EOS_DEFAULTS,
}


def lock_protocol(spec: BenchmarkSpec) -> ProtocolLock:
    """Turn a BenchmarkSpec's (possibly partial) protocol block into a fully
    resolved ProtocolLock, tagging each param with where its value came
    from. Params the paper didn't state fall back to litbench's documented
    default and are tagged accordingly -- never silently (PLAN.md S8)."""
    workflow = spec.protocol.workflow
    defaults = _DEFAULTS_BY_WORKFLOW.get(workflow, {})
    locked: dict[str, ProtocolParam] = {}

    for name, default_value in defaults.items():
        stated: Field | None = spec.protocol.params.get(name)
        if stated is not None and not stated.is_missing():
            locked[name] = ProtocolParam(value=stated.value, chosen_by=ChosenBy.PAPER)
        else:
            locked[name] = ProtocolParam(value=default_value, chosen_by=ChosenBy.LITBENCH_DEFAULT)

    # Any paper-stated param outside the default table still gets locked in,
    # tagged as paper-sourced -- e.g. a workflow-specific field we don't
    # have a litbench default for yet.
    for name, field in spec.protocol.params.items():
        if name in locked or field.is_missing():
            continue
        locked[name] = ProtocolParam(value=field.value, chosen_by=ChosenBy.PAPER)

    return ProtocolLock(workflow=workflow, params=locked)
