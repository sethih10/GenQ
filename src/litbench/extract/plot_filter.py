"""PlotFilterConfig for EOS / phonon / DOS plots. PLAN.md S2: 'filters
figures by axis labels/units before they reach the VLM. Presets exist for
catalysis, porosity, superconductivity' in LeMat-Synth -- this module is
where our own presets (EOS, phonon, DOS) live once M0's fork/depend
decision is made.

This is the pre-filter agent 2 (observable_extractor.py) depends on: it
runs first, deterministically (no LLM call, just axis-label/unit matching),
so the VLM agent's input is already scoped to plausibly-relevant figures.
"""

from __future__ import annotations

from pydantic import BaseModel


class PlotFilterConfig(BaseModel):
    """Deliberately minimal until M0-4 (best-of-atomistic-machine-learning
    survey) and the LeMat-Synth read confirm what LeMat-Synth's own
    PlotFilterConfig shape actually looks like -- see NOTES/lemat-integration.md.
    """

    workflow: str  # "equation_of_state" | "phonon" | "dos"
    axis_label_keywords: list[str]
    axis_unit_keywords: list[str]


# PLAN.md S1 in-scope observables -> plausible axis-label/unit keywords a
# figure needs to even be considered. Not yet validated against a real
# paper corpus; refine once M0's LeMat-Synth pass runs on real PDFs.
EOS_FILTER = PlotFilterConfig(
    workflow="equation_of_state",
    axis_label_keywords=["energy", "volume"],
    axis_unit_keywords=["eV", "A^3", "angstrom"],
)

PHONON_FILTER = PlotFilterConfig(
    workflow="phonon",
    axis_label_keywords=["frequency", "wavevector"],
    axis_unit_keywords=["THz", "cm^-1", "meV"],
)
