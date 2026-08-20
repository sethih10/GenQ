# Repo structure for the four §4.7 agents: contract vs. implementation

**Decided:** PLAN.md S4.7.1, in conversation on 2026-08-20.

## The question

The four dedicated agents from S4.7 (text extractor, VLM extractor, critic,
localizer) were originally placed by *pipeline stage* -- three interface
stubs in `extract/`, one (`critic.py`) in `validate/`, next to
`validate/physics.py` because its output feeds the same review gate. That
placement is right for the *contracts* (what the rest of the pipeline
imports) but doesn't hold up once each agent grows real content: prompts,
few-shot examples, model/sampling config, and -- per M4's acceptance
criterion -- its own evaluation script.

## The decision

Split every agent across two locations:

- **Contract** (`extract/method_extractor.py`, `extract/observable_extractor.py`,
  `extract/localizer.py`, `validate/critic.py`) -- a `typing.Protocol`,
  unchanged from what was already built. No prompts, no model name, no
  sampling parameters.
- **Implementation** (`agents/<name>/agent.py` + `prompts.py` + `eval.py`,
  new) -- the actual LLM-calling code, prompt wording, and a per-agent gold-set
  evaluation script.

Rule: nothing outside `agents/` imports past the Protocol contract, and no
`agents/<name>/` folder imports another agent's folder.

## Why

Two concrete payoffs, not just tidiness:

1. Prompt-engineering iteration never touches pipeline code -- a prompt
   change is confined to one `agents/<name>/` folder.
2. M4's acceptance criterion ("field-level precision/recall ... broken down
   by field **and by agent**", PLAN.md S7 M4) needs each agent's own eval
   output. Splitting the folders is what makes "which agent caused this
   miss" answerable instead of guessed at from one entangled eval script.

## Status

Structural only -- `agents/<name>/agent.py` files are `NotImplementedError`
stubs (same reasoning as the Protocol contracts: PLAN.md S4.7, "a stub that
makes a real call is worse than no stub"). `prompts.py` and `eval.py` are not
created yet; there is nothing to put in them before M0's LeMat-Synth decision
(`NOTES/lemat-integration.md`) and API keys exist. Add them when M4 actually
starts, one agent at a time, in the order S7 M4 specifies.
