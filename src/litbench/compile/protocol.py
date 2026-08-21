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
    # Whether "+/-6%" means +/-6% in volume or in linear strain. A paper that
    # says "volume" and a paper that used ASE/matcalc mean different windows
    # (+/-6.00% vs +6.00%/-5.77%), and litbench has to choose when neither is
    # stated -- so it is a locked param and a sweep axis, not a constant
    # buried in the runner. See compile/runner.py::volume_ratios.
    "eos_scan_symmetry": "volume",
    # Moved here from compile/runner.py's own defaults: a knob that only
    # exists inside the runner is invisible to `sweep_axes()`, so a spec would
    # report itself fully specified while litbench had quietly chosen it.
    "fmax": 0.01,
    "relax_structure": True,
    "allow_shape_change": False,
}

# PLAN.md S4.1's table names, per observable, the "settings that must be
# matched" and the failure if they are not. Every one of those has to be
# lockable here, because S4.6's protocol bound -- the number that decides
# whether a comparison is `informative` at all -- is only as wide as the set
# of knobs we admit we chose.
_ELASTIC_DEFAULTS: dict[str, Any] = {
    # S4.1: "strain magnitude, finite-difference vs stress-strain fit";
    # failure mode "strain too large samples anharmonicity".
    "norm_strain_magnitude": 0.01,
    "shear_strain_magnitude": 0.06,
    "fmax": 0.01,
    "relax_structure": True,
}

_PHONON_DEFAULTS: dict[str, Any] = {
    # S4.1: "supercell size, displacement amplitude, ASR enforcement";
    # failure mode "2x2x2 vs 3x3x3 differs by ~the model error".
    "supercell_size": 2,
    "atom_disp": 0.015,
    "fmax": 0.01,
    "relax_structure": True,
}

# Plausible alternative values for the sensitivity sweep (S4.4), used when a
# param falls back to a default. sensitivity/sweep.py builds the grid from
# these.
#
# Note the grid sizes implied when a paper states nothing: EOS 3x3x2x2x2 = 72
# points, elastic 3x3x2x2 = 36, phonon 2x3x2x2 = 24. S9 already flags that an
# exhaustive grid may be unaffordable at corpus scale, and that the M0-C
# timing is what decides between "an exhaustive grid, one-factor-at-a-time, or
# a screening design". That decision belongs in sensitivity/, not here. This
# table's only job is to state what the plausible range honestly is.
SWEEP_RANGES: dict[str, dict[str, list[Any]]] = {
    "equation_of_state": {
        "n_volume_points": [5, 7, 11],
        "volume_range_pct": [4, 6, 8],
        "eos_fit_form": ["birch_murnaghan", "vinet"],
        "eos_scan_symmetry": ["volume", "linear_strain"],
        "fmax": [0.005, 0.01],
        "relax_structure": [True, False],
        "allow_shape_change": [False, True],
    },
    "elastic": {
        "norm_strain_magnitude": [0.005, 0.01, 0.02],
        "shear_strain_magnitude": [0.03, 0.06, 0.1],
        "fmax": [0.005, 0.01],
        "relax_structure": [True, False],
    },
    "phonon": {
        "supercell_size": [2, 3],
        "atom_disp": [0.01, 0.015, 0.03],
        "fmax": [0.005, 0.01],
        "relax_structure": [True, False],
    },
}

_DEFAULTS_BY_WORKFLOW: dict[str, dict[str, Any]] = {
    "equation_of_state": _EOS_DEFAULTS,
    "elastic": _ELASTIC_DEFAULTS,
    "phonon": _PHONON_DEFAULTS,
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
