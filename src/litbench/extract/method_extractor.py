"""AGENT 1 of 4 (PLAN.md S4.7): text extraction. Reads paper text, returns
method fields (functional, cutoff, k-points, Hubbard U, ...). One LLM call
class, one job -- does not see figures (that's agent 2, observable_extractor)
and does not vote on other models' outputs (that's agent 3, validate/critic.py).

Interface only. Needs the M0 fork/depend decision (domain_config.py) and an
LLM API key neither of which exist in this repo yet -- see
NOTES/lemat-integration.md. A stub that makes a real call is worse than no
stub (PLAN.md S4.7), so `extract()` raises rather than returning a
plausible-looking empty result.

The implementation satisfying this contract lives in
`litbench.agents.text_extractor.agent.TextExtractorAgent`, not here --
see NOTES/agent-layout.md.
"""

from __future__ import annotations

from typing import Protocol

from litbench.schema.spec import MethodBlock


class MethodExtractor(Protocol):
    """Contract every method-field extraction agent must satisfy.

    A real implementation subclasses LeMat-Synth's `BaseTextMetricExtractor`
    (PLAN.md S2) once domain_config.py exists; this Protocol is what
    validate/critic.py and the M4 eval harness code against in the
    meantime, so downstream modules can be written and tested before M4
    starts.
    """

    def extract(self, paper_text: str, target: str | None = None) -> MethodBlock:
        """`target` mirrors the CLI's `--target` (PLAN.md S6.1) at L0/L1:
        when set, the extractor is scoped to that section/table/figure and
        localization failure is factored out of field-extraction accuracy."""
        ...
