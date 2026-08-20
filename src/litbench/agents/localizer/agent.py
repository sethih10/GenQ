"""AGENT 4 implementation (PLAN.md S4.7): satisfies the
`litbench.extract.localizer.Localizer` Protocol.

**L1/L2 only.** Not built until M1's gold set exists (so localization
accuracy is measurable before this agent replaces the human `--target`
step) -- PLAN.md S4.7/S6.1. Not started for the same M0-blocked reasons as
the other three agents besides.
"""

from __future__ import annotations


class LocalizerAgent:
    """Implements `Localizer` (extract/localizer.py)."""

    def localize(self, paper_text: str, workflow: str) -> str:
        raise NotImplementedError(
            "LocalizerAgent is L1/L2 scope, not built until M1's gold set exists "
            "(PLAN.md S4.7) -- and needs M0's LeMat-Synth integration besides."
        )
