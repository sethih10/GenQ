# Agent 1: the first real extraction

**2026-08-21.** PDF in, spec out, scored against a hand annotation. M4's first
agent is live; the other three still raise.

```bash
litbench extract papers/ekuma2012-srtio3.pdf --out specs/proposed-ekuma2012.yaml
litbench review specs/proposed-ekuma2012.yaml
python -m litbench.agents.text_extractor.eval \
    --gold gold/papers/ekuma2012-srtio3.yaml --agent specs/proposed-ekuma2012.yaml
```

## The score

| | |
|---|---:|
| correct | 13 / 16 |
| missed | 2 |
| wrong value | 1 |
| **fabricated** | **0** |
| recall on stated fields | 62.5% |
| precision on stated | 83.3% |
| **fabrication rate** | **0.0%** |

Model: `Qwen/Qwen3.6-27B` on Aitta. One paper. **This says the harness works,
not that the agent does.**

## The number that matters is the zero

`fabrication_rate` is reported separately and named loudly because a
fabricated field is not a worse version of a missed one — it is a different
failure with a different cost. A miss understates what the literature
contains and is usually recoverable. A fabrication puts a value into a spec
that the paper never gave, passes the review gate if nobody checks the span,
and reaches a benchmark.

Zero fabrications is the evidence-span check working. Every `stated` field the
model returns is verified to be a **verbatim substring of the text we actually
sent**; a field whose quote is not there is downgraded to `missing` and
recorded. It is the only defence that does not itself depend on the model
being honest — a model can invent a plausible field, a plausible unit and a
plausible sentence, but it cannot make that sentence appear in the PDF.

## Agent 1 found two errors in the human answer key

Both times the agent was right and the annotation was wrong, and both are
recorded in `gold/papers/ekuma2012-srtio3.yaml` as `corrected_from:` rather
than quietly amended — an answer key that silently tracks the thing it grades
is not an answer key.

1. **`code`**: annotated `missing`. The paper names it — *"we utilize the
   electronic structure package from the Ames Laboratory of the US Department
   of Energy"* — in a sentence the human read past.
2. **`spacegroup`**: annotated `inferred_from_convention`. The PDF states
   *"simple cubic (O¹ₕ - Pm̄3m) perovskite structure"*.

The second is the more instructive one, and the lesson is about the
**annotator's source, not the paper**. The human annotated from the ar5iv HTML
rendering, which drops the space-group symbol; the agent read the PDF. **Annotate
from the artefact the extractor will see.**

## Every remaining error was mine, not the model's

The 2 misses and 1 wrong value have a single cause: the text window was too
narrow. At `method_chars=9000` the slice sent to the model excluded

- *"the GGA potential given by **Perdew and Wang 1992**"* → agent answered
  `functional: "generalized gradient approximation (GGA)"`, which is **correct
  for what it was shown** and wrong about the paper;
- *"**56 special k points** in the irreducible Brillouin zone"* → `missing`;
- *"a least square fit of our data to the **Murnaghan's** equation of state"* →
  `missing`.

This is the most instructive failure so far because **it is invisible from the
output**: three fabricated `missing` fields, no error, no warning, and a
plausible-looking spec. S7 M6's headline deliverable is a *count of missing
fields*, so a window bug does not produce a slightly worse benchmark — it
corrupts the measurement the project exists to make.

**When an extraction looks under-informative, suspect the window before the
model.** Window now 4,000 chars of front matter + 20,000 of methods section,
sized from this failure rather than chosen.

## Two operational findings

**The empty-string trap fired for real.** With `max_tokens=4000` the API
returned `content: ""` with completion_tokens=4000, no error and no warning.
An empty extraction is indistinguishable from "the paper stated nothing", so
`agents/llm.py` raises on it rather than passing it through. Budget is now
12,000; one extraction measured 5,670 completion tokens.

**Throughput is an unsolved problem.** That run took **582 s** — 5,670
completion tokens for ~1,300 characters of JSON, about 400 tokens of real
answer. `reasoning_content` came back empty, so it is not visible reasoning.
At this rate M6's 400 papers costs ~66 hours of wall time. Not fatal (control
plane, not allocation) but far too slow to iterate on prompts, which is the
main thing M4 does. Three things to try, in `NOTES/llm-inference.md`; none
done. **Do not optimise before accuracy is settled — a fast wrong extractor is
worth nothing — but do not discover it at corpus scale either.**

## What this does not establish

- **One paper.** M1 wants 40. Nothing here is a distribution.
- **Agents 2, 3 and 4 do not exist.** No figure is read, no cross-model vote
  happens, no localization. The `--target` flag is honoured but untested.
- **The proposed spec has not been run.** It is a proposal; `litbench review`
  is the next step and a human still has to look at it.
