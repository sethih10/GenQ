"""AGENT 3 of 4 (PLAN.md S4.7): cross-model field voting. Lives in
validate/, not extract/, because its output feeds the same review gate as
validate/physics.py -- but the two must never be confused.

PLAN.md S8's hard rule: 'the critic model votes only on text-vs-table
consistency, never on whether a cutoff is reasonable.' That second kind of
judgment is validate/physics.py's job, is deterministic, and never touches
an LLM. An LLM critic approving an implausible cutoff as "looks fine" is
exactly the "looks about right" state PLAN.md S0 rules out -- so this
module's contract is deliberately narrower than "sanity-check this field."

Interface only -- needs the M0 fork/depend decision and multiple extractor
model outputs to vote across, neither of which exist yet.

The implementation satisfying this contract lives in
`litbench.agents.critic.agent.CriticAgent`, not here -- see
NOTES/agent-layout.md.
"""

from __future__ import annotations

from typing import Protocol

from litbench.schema.spec import Field


class FieldVote(Protocol):
    """A critic votes on agreement between *candidate values for the same
    field*, drawn from text and a table (or from two extractor models), and
    returns which one it believes -- never on physical plausibility."""

    def vote(self, field_name: str, candidates: list[Field]) -> Field:
        ...
