"""PLAN.md S4.6: three-way attribution -- extraction / protocol / model --
plus S4.4's uninformative rule. 'A row that reports only the total
deviation is a bug, not a terse output format.'
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel


class Verdict(str, Enum):
    INFORMATIVE = "informative"
    UNINFORMATIVE = "uninformative"
    INDETERMINATE = "indeterminate"


class Attribution(BaseModel):
    observable: str
    deviation_pct: float
    extraction_bound_pct: float
    protocol_bound_pct: float
    model_residual_pct: float
    verdict: Verdict


def attribute(
    observable: str,
    deviation_pct: float,
    extraction_bound_pct: float,
    protocol_bound_pct: float,
) -> Attribution:
    """PLAN.md S4.4: 'If the protocol-induced spread is larger than our
    deviation from the paper, the comparison is uninformative and must be
    reported as such -- not as a model score.' S4.6: model error is *only*
    what remains after extraction and protocol are bounded; when the known
    error sources already cover the whole deviation, the outcome is
    `indeterminate`, not a (falsely precise) small model error.
    """
    combined_bound = extraction_bound_pct + protocol_bound_pct

    if protocol_bound_pct > abs(deviation_pct):
        verdict = Verdict.UNINFORMATIVE
        model_residual = 0.0
    elif combined_bound >= abs(deviation_pct):
        verdict = Verdict.INDETERMINATE
        model_residual = 0.0
    else:
        verdict = Verdict.INFORMATIVE
        model_residual = abs(deviation_pct) - combined_bound

    return Attribution(
        observable=observable,
        deviation_pct=deviation_pct,
        extraction_bound_pct=extraction_bound_pct,
        protocol_bound_pct=protocol_bound_pct,
        model_residual_pct=model_residual,
        verdict=verdict,
    )
