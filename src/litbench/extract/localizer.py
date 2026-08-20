"""AGENT 4 of 4 (PLAN.md S4.7): localization. L1/L2 only -- not built until
M1's gold set exists, per S4.7: 'Kept as its own agent, not folded into the
text extractor, because S6.1 depends on localization and field extraction
being measurable separately.'

At L0 (M0.5 through most of the build) a human supplies `--target` directly
(schema/spec.py's BenchmarkSpec doesn't even have a field for this --
`--target` is a CLI-level scoping string, see cli.py) and this module is
not used at all. Left as an interface stub so the L1 upgrade path is
visible in the code, not just in PLAN.md S6.

The implementation satisfying this contract lives in
`litbench.agents.localizer.agent.LocalizerAgent`, not here --
see NOTES/agent-layout.md.
"""

from __future__ import annotations

from typing import Protocol


class Localizer(Protocol):
    """Finds the target table/figure/section a human would otherwise supply
    via `--target`. Not implemented before M1 (PLAN.md S4.7) -- localization
    accuracy has to be measurable against the gold set before this agent
    can be trusted to remove the human step."""

    def localize(self, paper_text: str, workflow: str) -> str:
        """Returns a `--target`-shaped string, e.g. 'Table 2, row Si'."""
        ...
