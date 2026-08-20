"""AGENT 3 implementation (PLAN.md S4.7): satisfies the
`litbench.validate.critic.FieldVote` Protocol.

Not implemented -- same reasoning as agents/text_extractor/agent.py.
PLAN.md S8's hard rule still applies once this is built: votes on
text-vs-table consistency only, never on physical plausibility (that stays
in validate/physics.py, deterministic, no LLM).
"""

from __future__ import annotations

from litbench.schema.spec import Field


class CriticAgent:
    """Implements `FieldVote` (validate/critic.py)."""

    def vote(self, field_name: str, candidates: list[Field]) -> Field:
        raise NotImplementedError(
            "CriticAgent needs M0's LeMat-Synth integration "
            "(NOTES/lemat-integration.md) and an API key not yet configured here."
        )
