# Agent 1: the first real PDF → spec extraction

**Status: working.** 2026-08-21. `litbench extract papers/*.pdf --out spec.yaml`
now does what M4's first agent is supposed to do, and the human gate
(`litbench review`) picks up from there.

This closes the gap PLAN.md S0 opens with. Before today every spec litbench
ever ran was typed by a human; the run half was real and the extraction half
was a person. Now there is a command.

## What it does

```
PDF ──▶ pypdf text (cached by sha256) ──▶ two LLM calls ──▶ proposed spec.yaml ──▶ litbench review
                                          │
                                          ├─ methods section  → method fields + system
                                          └─ front of paper   → reported observables
```

Model: `Qwen/Qwen3.6-27B` on Aitta (CSC's LUMI-hosted inference). ~390 s and
~15k tokens for one 11-page paper, across both calls.

## Measured on the M0.5 ordinary paper (arXiv:1203.4892, SrTiO₃)

Scored against the hand annotation with
`python -m litbench.agents.text_extractor.eval` — S7 M4's acceptance
criterion, on a gold set of one:

```
n_fields 12 | correct 10 | missed 1 | fabricated 0 | wrong_value 0 | tag_differs 1
precision_on_stated  1.00
recall_on_stated     0.86
fabrication_rate     0.00
```

| field | extracted | verdict |
|---|---|---|
| `code` | "electronic structure package from the Ames Laboratory" | ✅ |
| `functional` | "GGA potential given by Perdew and Wang" | ✅ **resolves to PW91** |
| `cutoff` | `not_applicable` | ✅ (LCAO, no plane waves) |
| `formula` | SrTiO₃ | ✅ |
| `spacegroup` | 221 | ✅ |
| `lattice_a` | 3.92 Å | ✅ |
| `B0` | 183 GPa | ✅ |
| `smearing`, `all_electron`, `V0`, `B1` | `missing` | ✅ |
| `kpoints` | stated, **not representable** | ✅ (see below) |
| `hubbard_u` | `missing` | ~ gold says `not_applicable` |
| `eos_fit_form` | `missing` | ❌ "Murnaghan's equation of state" is in §II, outside the observable window |

**`fabricated = 0` is the number that matters most.** Precision and recall
both move with prompt and window tuning; a fabrication is a wrong scientific
claim with an evidence span attached, and there were none.

**The functional result is the second.** The abstract says only "a generalized
gradient approximation (GGA) potential"; the attribution to Perdew–Wang appears
once, in section II, as a prose citation. The agent found it and reported the
paper's own words rather than expanding "GGA" to PBE — the specific trap that
would have made this paper look scorable against a PBE-trained potential.

**n = 1.** No precision claim generalises from one paper, and the one number
that is stable across runs (`fabricated`) is stable because it is bounded by
the evidence check, not by the model.

### `kpoints`: stated, verifiable, and unrepresentable

The paper says "based on 56 special k points in the irreducible Brillouin
zone". `MethodBlock.kpoints` is a `Field[float]` carrying a **density in Å⁻¹**,
because S7 M2 is explicit: "in Å⁻¹ not raw grid counts". A count over the
irreducible zone cannot be converted without the reciprocal cell.

The first run **crashed** on this — pydantic refused the string. The fix is not
to loosen the schema and not to guess a density. It is a third outcome:
`stated_but_unrepresentable`, reported separately from `missing`.

That distinction is not bookkeeping. S7 M6's headline number is a count of
fields the literature *fails to state*, and "the paper did not say" is a
different fact from "the paper said something our canonical units cannot
express". Folding the second into the first would overstate how
underspecified the literature is — in the project's primary result.

The gold annotation predicted this collision before the extractor hit it.

## The four things that made it work

Each was a failure first.

### 1. Evidence spans are verified against the exact text sent

Every `stated` field must quote a span that is a real substring of what we
gave the model. Fields that fail are **downgraded to `missing` and reported as
hallucinations**, per S7 M4 ("a field without an evidence span is rejected by
the validator, not accepted with low confidence").

This is the only defence that does not itself rely on the model being honest.
A model can invent a plausible value, a plausible unit and a plausible
sentence; it cannot make that sentence appear in the PDF.

It is not free: one run discarded a *correct* `formula` and `spacegroup`
because the model quoted spans that fell outside the window. False positives
in this direction cost recall and protect precision, which is the right trade
when the output is a scientific claim.

### 2. The window is where the errors come from — not the model

First attempt sent only the methods section, capped at 9000 characters. It
returned `functional: "GGA"`, `kpoints: missing`, `eos_fit_form: missing`.
All three are stated in the paper. All three fell outside the slice.

**The model was answering correctly about text it had never been shown**, and
three fabricated `missing` fields came back with no error and no warning. That
is invisible from the output, and S7 M6's headline deliverable is a *count of
missing fields* — so this failure mode corrupts the project's primary result
while looking like a clean run.

Rule: **when an extraction looks under-informative, suspect the window before
the model.**

### 3. Two calls, not one — forced by the gateway, better anyway

A single 24k-character prompt with a 12k-token budget returned **HTTP 504 from
Aitta's proxy** on every retry. The model was still working; the gateway gave
up. Two smaller calls finish comfortably.

It is also the better design: method fields and reported values live in
different parts of a paper, so one window cannot serve both, and the two
failure modes stay separately measurable.

### 4. Empty content is an error, not an empty extraction

With reasoning enabled and `max_tokens=4000`, the API returned
`content: ""` and 4000 completion tokens. No error. No warning.

An empty extraction is indistinguishable from "the paper stated nothing". The
client raises instead, and `enable_thinking` is off by default.

## The gold set got corrected by the agent

Agent 1 disagreed with the hand annotation on two fields — `spacegroup` and
`code` — and **was right on both**. The human had annotated from the ar5iv
HTML rendering, where `Pm̄3m` was lost in markup, and had read past "the
electronic structure package from the Ames Laboratory" because it does not
pattern-match to a code name.

Both human errors ran in the same direction: **under-counting what the paper
stated**, i.e. reporting the literature as worse-specified than it is. Since
the gold set is the ruler M6's headline number is measured with, that bias
would have propagated into the project's primary result undetected.
`gold/papers/ekuma2012-srtio3.md` carries the corrections.

Lesson: **annotate from the artefact the extractor reads.** A gold set built
from a different rendering is answering a different question.

## Honest limits

- **One paper, one model.** No precision/recall claim is possible from n=1.
  `agents/text_extractor/eval.py` computes the numbers; it needs a gold set to
  compute them against.
- **Not deterministic.** Two runs at `temperature=0` quoted different evidence
  spans for the same fields, and one of them lost two correct fields to the
  verification check. MoE routing is not reproducible in the way S5.5's
  provenance assumes. **This is unresolved** and it matters for M4's eval:
  a precision number that moves between runs needs repeats, not one pass.
- **Agent 2 does not exist.** Observables in figures are unreachable. The
  vision capability is confirmed (`NOTES/llm-inference.md`) but the agent is
  not built.
- **No critic.** Agent 3 would have caught the run-to-run disagreement above
  automatically. Today a human did.
- **`litbench extract` does not produce a runnable spec on its own.** It
  produces a *proposal*, deliberately: no protocol parameters, no structure
  resolution, and `review` still has to be run. That is S6.2 working, not a
  missing feature.
