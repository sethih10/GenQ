"""AGENT 2 of 4 (PLAN.md S4.7): VLM extraction. Reads figures already
filtered by plot_filter.py's PlotFilterConfig, returns observables (EOS
points, phonon frequencies). Never sees a figure the filter didn't pass --
that's what keeps this agent's failure mode "misread a curve" rather than
"hallucinated a curve that wasn't the right one."

Interface only -- see method_extractor.py's docstring for why; the same
reasoning applies here.

The implementation satisfying this contract lives in
`litbench.agents.vlm_extractor.agent.VlmExtractorAgent`, not here --
see NOTES/agent-layout.md.
"""

from __future__ import annotations

from typing import Protocol

from litbench.schema.observables import ObservableRecord


class ObservableExtractor(Protocol):
    """A real implementation subclasses LeMat-Synth's
    `BaseVLMMetricProcessor` (PLAN.md S2) once domain_config.py exists."""

    def extract(
        self, filtered_figure_paths: list[str], target: str | None = None
    ) -> list[ObservableRecord]:
        ...
