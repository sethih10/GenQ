# LeMat-Synth integration: fork vs. depend

**Status: not yet started.** PLAN.md S7 M0 step 1-2. This requires cloning
`https://github.com/LeMaterial/lematerial-llm-synthesis`, running
`uv sync && uv pip install -e .`, running its porosity case study end to
end on 2 PDFs, and reading `src/llm_synthesis/config/domain_config.py`,
`plot_filter_config.py`, `domain_metrics/base.py`, `runners/batch_runner.py`
-- none of which has happened in this repo yet. Not attempted in this pass
because it needs network access to GitHub/PyPI and (for the case study run)
an LLM API key, and because guessing at the fork/depend answer before
reading the actual code would produce exactly the kind of speculative stub
PLAN.md S4.7 warns against ("a stub that makes a real call is worse than no
stub").

## Questions this note must answer once M0 actually runs

1. Can `DomainConfig` express "the unit of extraction is a *calculation*,
   not a synthesised material"? If the `materials -> {metric: value}` return
   shape is load-bearing everywhere in LeMat-Synth's code, what breaks when
   litbench substitutes a calculation for a material?
2. Fork or depend? Default assumption per PLAN.md S2 is fork -- justify or
   overturn once (1) is answered.
3. Does `BatchRunner`'s SI-PDF detection already handle per-paper SI PDFs
   as separate inputs (PLAN.md S9 open question), or does litbench need to
   handle that itself?

## What depends on this note

- `src/litbench/extract/domain_config.py` (`DFTDomainConfig`) raises
  `NotImplementedError` and stays that way until this note has an answer.
- `extract/method_extractor.py`, `extract/observable_extractor.py`, and
  `validate/critic.py` (PLAN.md S4.7's three built-now agents) are
  `Protocol` interfaces only, for the same reason. Their actual
  implementations belong in `agents/<name>/` once this note has an answer --
  see `NOTES/agent-layout.md` for that repo-structure decision.
- M4 cannot start before this note and M1 (gold set) are both done, per
  PLAN.md S7's milestone ordering.
