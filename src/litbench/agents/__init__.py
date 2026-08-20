"""Implementations of the four PLAN.md S4.7 agents.

One self-contained folder per agent (`text_extractor/`, `vlm_extractor/`,
`critic/`, `localizer/`), each holding `agent.py` (the implementation),
`prompts.py`, and `eval.py` once M4 actually builds them out. See
NOTES/agent-layout.md for why this is split from the Protocol contracts in
`extract/` and `validate/critic.py`.

Nothing outside `agents/` imports past those contracts, and no
`agents/<name>/` folder imports another agent's folder.
"""
