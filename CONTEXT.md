# CONTEXT — start here in a new session

litbench: read a computational materials science paper, extract a
machine-executable benchmark spec, re-run the system with an MLIP on LUMI, and
score the result against what the paper reported — with the deviation split
into extraction / protocol / model error so the number means something.

**Papers that cannot be resolved into a runnable spec are not failures. They
are the primary scientific output**: a measurement of how underspecified the
computational literature is.

Read in this order: this file → [STATUS.md](STATUS.md) (what is done and not)
→ [CLAUDE.md](CLAUDE.md) (working rules) → [PLAN.md](PLAN.md) (the design; §
numbers everywhere refer to it) → [NOTES/](NOTES/) (one file per decision,
with the measurement that settled it).

---

## Where things stand, in one table

| | state |
|---|---|
| **M0** container / ROCm gate / HPC spine | **passes**, measured on LUMI |
| **M0.5** vertical slice, two papers | **closed** — exemplary *and* ordinary |
| **M1** gold set | **1 of 40** papers annotated (pilot scale, deliberate) |
| **M2** schema + validators | mostly done; three uncalibrated constants remain |
| **M3** structure resolver | OPTIMADE built and live; gold-set evaluation blocked on M1 |
| **M4** four extraction agents | **agent 1 live**; agents 2–4 interface-only. The big one. |
| **M5 / M6** | not started |

**The run half is real and measured. The extraction half has just started.**
As of 2026-08-21 `litbench extract paper.pdf --out spec.yaml` works end to end
— agent 1 of 4, scored at 13/16 fields and **0% fabrication** on its first
paper. Agents 2 (figures), 3 (critic) and 4 (localizer) still raise.

So the loop the project exists for now closes:

```bash
litbench extract papers/x.pdf --out specs/proposed.yaml   # agent 1
litbench review  specs/proposed.yaml --approve            # the human gate
litbench compile ... && litbench submit ... --execute     # LUMI
litbench collect ...                                      # scored, verdicted
```

What is not yet true: nothing reads a figure, nothing votes across models, and
one paper is not an evaluation.

---

## Environment (needed before any command works)

```bash
export PATH=$HOME/.local/bin:$PATH
export UV_PROJECT_ENVIRONMENT=/scratch/project_462001520/litbench/dev-venv
export UV_CACHE_DIR=/scratch/project_462001520/litbench/uv-cache
export UV_PYTHON_INSTALL_DIR=/scratch/project_462001520/litbench/uv-python
cd /users/harshise/benchmarking-agent/GenQ
```

- LUMI login nodes are `uan01`–`uan04`. **Not** "hostname contains lumi".
- LUMI's system `python3.11` has no `sqlite3`, so `import pymatgen` dies.
  Always `uv sync --managed-python --python 3.12`.
- Project `project_462001520`. Allocation 5000 GPU-h, ~110 used.
- Image: `/project/project_462001520/litbench/litbench-rocm.sif`.
- `.env` (gitignored) holds `AITTA_API_KEY` and `MISTRAL_API_KEY`.
  **Control plane only — never in a job script (§5.1).**

```bash
litbench chat                                  # ask it anything, in words
litbench assist <spec> --site site/lumi.yaml   # can this paper be run, and why not
make doctor        # what is broken and the exact fix for each
make test          # 194 control-plane tests, offline
make test-compute  # 181 in-image tests, CPU, no allocation
make test-network  # OPTIMADE against the live databases
```

---

## The five rules that are not negotiable (PLAN.md §8)

1. **Never fabricate a number.** Not a reference value, not a tolerance, not a
   compat-matrix result. `None` and `missing` are real, propagating states.
2. **Never default silently.** A field the paper does not state stays
   `missing` and reaches the report. A plausible default is the single most
   dangerous thing this codebase can do.
3. **Never `pip install` into a running container.**
4. **Ask before spending a real GPU allocation.**
5. **Single-GCD tasks go to `small-g`/`dev-g`, never `standard-g`.**

---

## What was learned the hard way

Each of these cost real time and is a live constraint, not history:

- **Elastic constants came back 160.2× too small, labelled GPa.** matcalc's
  `units_GPa` defaults to `False`. Would have been reported as ~99% *model*
  error. Now passed explicitly and asserted.
- **`StructureMatcher` defaults to `scale=True`** — it normalises volume, so
  diamond Si at 5.43 Å and 6.00 Å are "the same structure". When the lattice
  constant *is* the observable, that is a wrong-answer generator.
- **"±6%" is ambiguous** between a volume window and a linear-strain one
  (±6.00% vs +6.00%/−5.77%). We drove the wrong one through all of M0.5's
  first run. Bounding it via a proxy understated the effect on B₁ by 10×.
- **`Outcome` sat in the schema since M2 with nothing setting it** — litbench
  would have scored a PW91 paper against a PBE-trained potential.
- **A flag with a non-`None` default is a second source of truth.** The same
  run directory succeeded through `bench-quick` and failed through `submit`
  because of one such default. Site facts belong in `site/*.yaml` (§5.6).
- **matgl 4.0.3 cannot use a GPU here** — it depends on NVIDIA Warp, CUDA-only.
- **Aitta's thinking mode silently returns `content: ""`** if reasoning eats
  the token budget. An empty extraction is indistinguishable from a `missing`
  field. Pass `chat_template_kwargs: {"enable_thinking": false}`.
- **The extraction window is where extraction errors come from.** A window too
  narrow by 5000 characters produced three fabricated `missing` fields with no
  error and no warning. When an extraction looks under-informative, suspect
  the window before the model.
- **The gold set was wrong and the agent was right**, on two fields. The human
  annotated from an ar5iv rendering; the agent read the PDF. **Annotate from
  the artefact the extractor reads.**
- **`temperature=0` is not deterministic** on an MoE model. Two runs quoted
  different evidence spans for the same fields. M4's eval needs repeats, not
  one pass.

The pattern: **four of the worst defects were found by two-second tests
against ASE's EMT calculator or a fake provider, after surviving a container
build, a passing ROCm gate and a real GPU run.** None was found by reading the
code, including by the person who wrote it. Write the test.

---

## Do this next

**1. M4 — agents 2, 3 and 4.** Agent 1 is live (`NOTES/agent1-first-extraction.md`).
What it taught, before you write the next one:

- **The evidence-span check is what makes any of this trustworthy.** Verify
  every `stated` field's quote against the text you actually sent; downgrade
  and report the ones that fail. It caught zero fabrications on run one, and
  it is the only defence that does not depend on the model being honest.
- **When an extraction looks under-informative, suspect your text window
  before the model.** Every error in run one was the window, not Qwen.
- **582 s/paper is too slow to iterate on.** See the throughput section of
  `NOTES/llm-inference.md`. Fix it before, not during, a 400-paper run.

Still true and still unblocked:

- Aitta token works. 22 models. `Qwen/Qwen3.6-27B` read a synthetic E(V) curve
  and returned V₀, E_min and the marker count **exactly right** in 26 s, so
  agent ② is viable. `NOTES/llm-inference.md` has the operational traps.
- LeMat-Synth is read and the fork/depend question is answered:
  **neither** — take its LLM registry pattern and its two-phase cache, leave
  the pipeline. `NOTES/lemat-integration.md` has the reasoning.
- `agents/<name>/agent.py` implements a `Protocol` in `extract/`/`validate/`.
  Nothing outside `agents/` imports past that contract (§4.7.1).
- Agent 2 needs `plot_filter.py` first — §4.7 is explicit that deferring the
  filter makes the VLM agent grade itself against irrelevant figures.
- Agent 3 (critic) would have caught, automatically, the run-to-run
  disagreement a human caught by hand today.

**2. Grow the gold set.** One paper is not a distribution. Keep selecting
*before* reading, and keep papers that violate the criteria — recording their
outcome rather than discarding them is what keeps the distribution honest.

**3. Then M3 step 4**, which needs the gold set to score against.

Do **not** start binning tasks by resource profile (§5.2) before M5 — at 8
atoms, loading MACE is ~97% of the cost, and the crossover has to be measured
first.

---

## Three traps for anyone picking this up

- **`specs/example-si-diamond.yaml` carries placeholder reference values.** It
  is a *shape* example. Never quote it as a result. The real specs are
  `bosoni2024-si-diamond.yaml` and `ekuma2012-srtio3.yaml`.
- **No number here is a model-quality claim.** §4.6 wants three bounded parts
  and only two exist. `informative` means "our protocol choices cannot explain
  this deviation" — not "this is model error". The split stays
  `indeterminate` until M1 bounds extraction.
- **Three constants are live placeholders, not `None`:**
  `_MIN_RECOMMENDED_CUTOFF_EV`, `_MIN_KPOINT_DENSITY_INV_ANGSTROM`, and
  `TOLERANCE_BANDS_PCT`. They carry plausible numbers, change behaviour today,
  are marked TODO, and are uncited. `within_tolerance()` is a guess wearing a
  boolean.
