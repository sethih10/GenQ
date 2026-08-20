"""The LeMat-Synth DomainConfig for DFT papers. PLAN.md S2/S7 M0: 'Decision
to make in M0: fork vs. depend ... Evaluate and record the answer in
NOTES/lemat-integration.md.'

Interface-only until that decision is made and recorded. This module does
not import lematerial_llm_synthesis -- doing so before the fork/depend
decision would mean guessing at a dependency shape we might immediately
have to change. PLAN.md S4.7: 'a stub that makes a real call is worse than
no stub' -- the same reasoning applies to a stub that imports a real
DomainConfig base class before M0 has decided what it even looks like here.

Fill this in once NOTES/lemat-integration.md exists: subclass
lematerial_llm_synthesis's DomainConfig (or the forked equivalent),
wiring PlotFilterConfig (plot_filter.py) and the two extractor agents
(method_extractor.py, observable_extractor.py) into it.
"""

from __future__ import annotations


class DFTDomainConfig:  # noqa: D101 -- placeholder, see module docstring
    def __init__(self) -> None:
        raise NotImplementedError(
            "DFTDomainConfig depends on M0's LeMat-Synth fork/depend decision "
            "(see PLAN.md S7 M0 step 2, NOTES/lemat-integration.md), which has "
            "not been made yet in this repo. Do not stub this with a guessed "
            "base class import."
        )
