"""AGENT 2 implementation (PLAN.md S4.7): satisfies the
`litbench.extract.observable_extractor.ObservableExtractor` Protocol.

Not implemented -- same reasoning as agents/text_extractor/agent.py. Once
M4 starts, this becomes the actual `BaseVLMMetricProcessor` subclass, reading
only figures `extract/plot_filter.py` has already passed.
"""

from __future__ import annotations

from litbench.schema.observables import ObservableRecord


class VlmExtractorAgent:
    """Implements `ObservableExtractor` (extract/observable_extractor.py)."""

    def extract(
        self, filtered_figure_paths: list[str], target: str | None = None
    ) -> list[ObservableRecord]:
        raise NotImplementedError(
            "VlmExtractorAgent needs M0's LeMat-Synth integration "
            "(NOTES/lemat-integration.md) and an API key not yet configured here."
        )
