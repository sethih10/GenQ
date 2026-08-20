"""AGENT 1 implementation (PLAN.md S4.7): satisfies the
`litbench.extract.method_extractor.MethodExtractor` Protocol.

Not implemented: needs M0's LeMat-Synth fork/depend decision
(NOTES/lemat-integration.md) and an LLM API key, neither of which exist in
this repo yet. Once M4 starts, this file becomes the actual
`BaseTextMetricExtractor` subclass; `prompts.py` (prompt templates,
few-shot examples) and `eval.py` (per-agent gold-set precision/recall,
PLAN.md S7 M4) get added alongside it -- see NOTES/agent-layout.md for why
they live here and not in extract/.
"""

from __future__ import annotations

from litbench.schema.spec import MethodBlock


class TextExtractorAgent:
    """Implements `MethodExtractor` (extract/method_extractor.py)."""

    def extract(self, paper_text: str, target: str | None = None) -> MethodBlock:
        raise NotImplementedError(
            "TextExtractorAgent needs M0's LeMat-Synth integration "
            "(NOTES/lemat-integration.md) and an API key not yet configured here."
        )
