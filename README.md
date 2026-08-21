# litbench

Paper → MLIP benchmark agent. Read a computational materials science paper,
extract a **machine-executable benchmark spec**, re-run the system with a
machine-learned interatomic potential, and score the result against what the
paper reported — with the deviation split into extraction error, protocol
error, and model error, so that a number means something.

Papers that cannot be resolved into a runnable spec are not failures. They are
the primary scientific output: a measurement of how underspecified the
literature is.

Full design in [PLAN.md](PLAN.md). Current state and next steps in
[CLAUDE.md](CLAUDE.md). Decisions in [NOTES/](NOTES/).

## How the multi-agent benchmarking works

Extraction is four narrow agents, not one LLM call. The split is what makes
M4's acceptance criterion possible at all — "field-level precision/recall,
broken down by field **and by agent**" only means something if each agent's
failure mode is isolated (PLAN.md §4.7).

```mermaid
flowchart TB
    PDF[paper PDF + SI]:::input --> BR[BatchRunner<br/>OCR · SI detection · caching<br/><i>LeMat-Synth</i>]:::ext
    BR --> PF[plot_filter<br/>keeps only EOS / phonon / DOS figures]:::ext
    BR --> TXT

    subgraph agents["agents/ — implementations: prompts, sampling, per-agent eval.py"]
        direction LR
        TXT["① text_extractor<br/>method fields"]:::agent
        VLM["② vlm_extractor<br/>observables from figures"]:::agent
        CRIT["③ critic<br/>cross-model field voting"]:::agent
        LOC["④ localizer<br/>finds the target<br/><i>L1/L2 only, not in M4</i>"]:::todo
    end

    PF --> VLM
    TXT --> CRIT
    VLM --> CRIT

    subgraph contracts["extract/ + validate/ — Protocol contracts. The pipeline imports ONLY these."]
        direction LR
        C1[MethodExtractor]:::contract
        C2[ObservableExtractor]:::contract
        C3[FieldVote]:::contract
        C4[Localizer]:::contract
    end

    TXT -.implements.-> C1
    VLM -.implements.-> C2
    CRIT -.implements.-> C3
    LOC -.implements.-> C4

    CRIT --> SPEC["BenchmarkSpec<br/>every field: value · unit · SourceTag · evidence"]:::spec
    PHYS["validate/physics.py<br/><b>deterministic physics — never an LLM</b><br/>k-point density · cutoff · spacegroup ↔ lattice · units"]:::hard --> SPEC

    classDef input fill:#e8eaf6,stroke:#3949ab,color:#1a237e
    classDef ext fill:#e0f2f1,stroke:#00897b,color:#004d40
    classDef agent fill:#fff3e0,stroke:#fb8c00,color:#e65100
    classDef contract fill:#ede7f6,stroke:#5e35b1,color:#311b92
    classDef hard fill:#ffebee,stroke:#e53935,color:#b71c1c
    classDef spec fill:#e8f5e9,stroke:#43a047,color:#1b5e20
    classDef todo fill:#eceff1,stroke:#90a4ae,color:#37474f,stroke-dasharray: 4 3
```

Two rules the picture exists to carry:

- **Nothing outside `agents/` imports past the Protocol contract.** Iterating on
  a prompt is a change inside one folder; no pipeline code moves (§4.7.1).
- **The critic votes on text-vs-table consistency only** — never on whether a
  cutoff is physically reasonable. That judgement is deterministic and lives in
  `validate/physics.py`, because an LLM approving an implausible cutoff as
  "looks fine" is exactly the "looks about right" state §0 rules out.

### The run pipeline, and the line through the middle of it

```mermaid
flowchart TB
    subgraph control["CONTROL PLANE — login node. Has network."]
        direction TB
        SPEC[BenchmarkSpec]:::done
        PICK{{"litbench pick<br/><b>human chooses what to run</b><br/>prices it first"}}:::human
        REV{{"litbench review --approve<br/><b>human approves the spec</b><br/>only inferred/missing fields shown<br/>records who, and when"}}:::human
        RES["litbench resolve<br/>CIF · prototype · <b>OPTIMADE</b><br/><i>refuses on ambiguity</i>"]:::done
        COMP["litbench compile<br/>protocol lock: every param tagged<br/>paper | litbench_default | sweep"]:::done
        SWEEP["sensitivity/sweep.py<br/>each litbench-chosen param → an axis"]:::done
        FETCH["make fetch-weights<br/>weights + sha256 → shared cache"]:::done
        SPEC --> PICK --> REV --> RES --> COMP --> SWEEP --> MAN
        FETCH --> MAN[("manifest.json<br/>content-hashed tasks")]:::done
    end

    MAN ==>|"spec + CIF + LOCAL weights path<br/><b>fully self-contained, or it is a control-plane bug</b>"| GATE

    subgraph compute["COMPUTE PLANE — batch nodes. Treated as having NO network."]
        direction TB
        GATE["offline self-test<br/>proxies unset · HF_HUB_OFFLINE=1<br/><i>measured: the node CAN reach the net</i>"]:::compute
        ARR["sbatch --array — one task = one GCD =<br/><b>a batch of sweep points</b>"]:::compute
        RUN["execute/task.py<br/>MACE on one MI250X GCD, float64, cueq off"]:::compute
        PROV["provenance.json<br/>git SHA · image id · weights sha256<br/>params actually used · node · wall time"]:::compute
        GATE --> ARR --> RUN --> PROV
    end

    PROV ==>|afterok| COL

    subgraph scoring["CONTROL PLANE — scoring"]
        direction TB
        COL["litbench collect<br/>one row per sweep point"]:::done
        ATTR["score/attribute.py — three-way split"]:::todo
        VERDICT{{"informative<br/>uninformative<br/>indeterminate"}}:::todo
        COL --> ATTR --> VERDICT
    end

    E1["extraction error<br/><i>needs M4 gold set</i>"]:::todo --> ATTR
    E2["protocol error<br/><b>measured — the sweep spread</b>"]:::done --> ATTR
    E3["model error<br/><i>only what remains</i>"]:::todo --> ATTR

    classDef done fill:#e8f5e9,stroke:#43a047,color:#1b5e20
    classDef compute fill:#e3f2fd,stroke:#1e88e5,color:#0d47a1
    classDef human fill:#fff3e0,stroke:#fb8c00,color:#e65100
    classDef todo fill:#eceff1,stroke:#90a4ae,color:#37474f,stroke-dasharray: 4 3

    style control fill:#fafafa,stroke:#bdbdbd
    style scoring fill:#fafafa,stroke:#bdbdbd
    style compute fill:#e1f5fe,stroke:#0277bd,stroke-width:3px
```

Green is built and exercised on real hardware. Dashed grey is interface-only,
pending the milestone named on it. The compute-plane box is drawn heavily
because "which side of that line is this code on" is the question the diagram
exists to answer: anything crossing it must already carry its structure and its
weights, or it is a bug in the control plane (§5.1).

## How to run it

Two machines' worth of instructions, because litbench deliberately runs on
two: the **control plane** (a login node or your laptop — has network, has no
GPU) and the **compute plane** (Slurm batch nodes — has a GPU, treated as
having no network). Everything below says which one it belongs to.

### 0. Install — control plane, any machine

```bash
git clone <this repo> && cd GenQ
uv sync --managed-python --python 3.12 --extra resolve --extra dev
uv run pytest -q                 # ~170 tests, no GPU, no network
```

> **On LUMI you must pass `--managed-python`.** The system `python3.11` is
> built without `sqlite3`, so `import pymatgen` dies inside `maggroups.py`.
> `make doctor` checks this first, because it is the first thing that breaks
> on a fresh account.

If you only want to read papers into specs and inspect them, you are done —
everything up to `litbench compile` runs here with no cluster at all.

### 1. One-time LUMI setup — login node

```bash
export LITBENCH_PROJECT_ROOT=/project/<your-project>/litbench
export LITBENCH_LAIF_BASE_IMAGE=/appl/local/laifs/containers/<release>/lumi-multitorch-torch-<tag>.sif

make site-lumi       # ~90 min: layers env/litbench-rocm.txt into the LAIF image's own venv
make fetch-weights   # the ONLY step that needs the network for weights
make check-site      # the S5.8 CPU-vs-GCD gate; no potential runs until it passes
make doctor          # verifies all of the above; every failure prints its fix
```

Fill in `site/lumi.yaml`'s account and paths first. See
[NOTES/lumi-environment.md](NOTES/lumi-environment.md) for why the build layers
into the base image's venv rather than using cotainr: a conda layer beside it
resolves `torch` from PyPI — a **CUDA** wheel — on a ROCm machine.

`make check-site` is not optional and not a formality. Until a potential
passes it, `compile` refuses to emit tasks for it.

### 1. Talk to it

```bash
litbench chat
```

```
litbench — ask about a paper, a potential, or a result.

you › can we benchmark the SrTiO3 paper?
  · list_specs()
  · assess_spec(spec_id='ekuma2012-srtio3')

  Not runnable. It is blocked by a functional mismatch: the paper used PW91,
  but mace-mp-0 was trained on PBE+PBE+U. litbench refuses this comparison
  because it would measure the functional difference, not the model.

you › just give me the best silicon structure in spacegroup 227
  · resolve_structure(formula='Si', spacegroup=227)

  resolve_structure refused to pick a single match — two distinct silicon
  structures in spacegroup 227 fall within tolerance:
    mp-149    2 atoms,  conventional a = 5.4437 A
    mp-16220  34 atoms, conventional a = 14.6771 A
  Providing a target lattice constant will separate these candidates.
```

A tool-calling assistant over litbench's own functions. **The model chooses
which tool to call; it does not do the physics.** The protocol lock, the
validators, the functional check and the OPTIMADE resolver are ordinary
deterministic code — an LLM deciding whether a cutoff is reasonable is exactly
the "looks about right" state §0 rules out.

Two guardrails enforced by the loop rather than the prompt: **it cannot submit
jobs or spend allocation**, and **a tool's refusal is returned verbatim** — as
above, it declines to pick a structure even when told to. A chatbot that talks
its way past a refusal is worse than no chatbot.

Needs `AITTA_API_KEY` in an untracked `.env`. `--ask "..."` for one question
and exit.

### 2. One command that tells you if a paper is usable at all

```bash
litbench assist specs/bosoni2024-si-diamond.yaml --site site/lumi.yaml
```

Answers the question a person actually has — *can this paper be benchmarked,
and if not, why not?* — in one read-only pass. It checks what the paper stated,
runs the deterministic physics validators, decides whether the functional is
even comparable to our potentials (§4.3), works out how the structure would
resolve, lists the protocol parameters litbench would have to choose (§4.1),
prices the run in GCD-seconds (§9), and reads any results already collected.

**It spends nothing and submits nothing**, which is what makes it the safe
first thing to run on an unfamiliar paper. Every blocker names what would
change the answer.

```
■ NOT RUNNABLE — 1 blocker(s). Each names what would change the answer.

✗ mace-mp-0: functional_out_of_distribution
    the paper used PW91 and the potential was trained on PBE+PBE+U.
    → Use a potential trained on this functional, or pass
      --allow-functional-mismatch and label every number with it.
```

`--out report/assist/<name>.md` also writes the briefing as markdown.

### 3. Paper in, spec out, human checks it

This is the loop the project exists for. **Agent 1 of 4 is live**; the other
three still raise.

```bash
uv sync --extra resolve --extra dev --extra extract   # pypdf, once
litbench extract papers/some-paper.pdf --out specs/proposed.yaml
litbench review  specs/proposed.yaml                  # the §6.2 human gate
litbench review  specs/proposed.yaml --approve        # records who, and when
```

`extract` reads the PDF (cached by content hash) and makes **two** calls to an
open-weight model on **Aitta**: the methods section for method fields, the
front matter for observables. Two calls rather than one because they have
different failure modes and §7 M4 wants them scored separately — and because
one combined call over a 14k-character window exceeded Aitta's gateway timeout
(HTTP 504) while two ~6k calls finish comfortably.

It prints what it found, field by field:

```
ekuma2012-srtio3.pdf: 11 pages, 46595 chars; two calls to qwen3.6-27b
  functional    stated           generalized gradient approximation (GGA)
  cutoff        not_applicable   LCAO formalism
  lattice_a     stated    3.92   Our predicted, equilibrium lattice constant is 3.92 Å
  B0            stated    183    bulk modulus of 183 GPa
  kpoints       missing

2 field(s) discarded: the model quoted evidence that is not in the paper.
```

Three properties worth knowing before trusting it:

- **`missing` is a first-class answer**, and the prompt works to make it
  attractive. A model that helpfully fills in "400 eV" because papers usually
  say 400 eV does not produce a slightly-wrong benchmark — it produces a
  fabricated measurement of literature completeness, which is §7 M6's actual
  deliverable. Note the extractor returned `"generalized gradient
  approximation (GGA)"` verbatim rather than expanding it to PBE: that
  restraint is the whole ballgame, because this paper's functional is PW91.
- **Every `stated` field's evidence span is checked verbatim against the
  source.** A field whose quote is not in the paper is downgraded to `missing`
  and reported. This is the only defence that does not itself depend on the
  model being honest — it can invent a plausible value, a plausible unit and a
  plausible sentence, but it cannot make that sentence appear in the PDF.
- **The output is a proposal, not a result.** Nothing downstream may use it
  until a human has looked at it.

Needs `AITTA_API_KEY` in an untracked `.env` (control plane only, §5.1). Token
from `https://aitta-auth.csc.fi/myToken`.

#### Scoring the agent against a hand annotation

```bash
python -m litbench.agents.text_extractor.eval \
    --gold  gold/papers/ekuma2012-srtio3.yaml \
    --agent specs/proposed-ekuma2012.yaml
```

§7 M4's acceptance criterion, per field. `missed` and `fabricated` are
deliberately never averaged into one "accuracy": a miss usually means the text
window was too narrow, a fabrication means the prompt let the model be
helpful, and they call for opposite fixes. Measured, one paper:

| | |
|---|---:|
| correct | 13 / 16 |
| recall on stated fields | 62.5% |
| precision on stated | 83.3% |
| **fabrication rate** | **0.0%** |

The two misses were `kpoints` and `eos_fit_form` — both stated in parts of the
paper outside the window sent to the model, which is a retrieval problem, not
a reasoning one.

**One paper is not an evaluation.** It says the harness works, not that the
agent does.

### 3. The short path — one command, a few minutes, real numbers

```bash
make bench-quick SPEC=specs/bosoni2024-si-diamond.yaml
```

That is the whole loop: it asks you to confirm the selection (having priced it
in GCD-minutes first), compiles the spec into a protocol lock and a sweep
grid, submits **one** batched `dev-g` task, waits, collects, and writes
`report/quick.md`.

Useful variants:

```bash
make bench-quick                                  # the shape example, placeholder references
make bench-quick PICK_YES=--yes                   # non-interactive (CI, cron)
make bench-quick ALLOCATION_GPU_HOURS=5000        # size the corpus estimate against your grant
```

### 4. The long path — the same thing, one step at a time

Each of these is a real command you can stop at, inspect, and resume from.

```bash
# --- control plane -------------------------------------------------------
litbench pick    --site site/lumi.yaml               # what to benchmark, priced before you answer
litbench review  specs/bosoni2024-si-diamond.yaml    # shows ONLY inferred/missing fields
litbench review  specs/bosoni2024-si-diamond.yaml --approve   # records who approved it, and when
litbench resolve specs/bosoni2024-si-diamond.yaml --out structure.cif
litbench compile specs/bosoni2024-si-diamond.yaml --site site/lumi.yaml \
                 --potential mace-mp-0 --out runs/x

# --- crosses the line ----------------------------------------------------
litbench submit  runs/x --site site/lumi.yaml            # writes the scripts, submits nothing
litbench submit  runs/x --site site/lumi.yaml --execute  # spends allocation

# --- control plane again -------------------------------------------------
make status                                          # what is queued right now
litbench collect runs/x --site site/lumi.yaml        # one row per sweep point
litbench score   results.json --out report/
```

**Generating a script is free; submitting spends the allocation.** `submit`
writes and stops unless you pass `--execute`, and re-running it is a no-op
(§5.4) — a task whose `provenance.json` exists is already done.

### 5. Resolving a structure from a database

The `prototype_generated` and `cif_in_si` paths are offline. The OPTIMADE path
reaches the network, so it needs an explicit opt-in and lives only on the
control plane (§5.1):

```bash
litbench resolve specs/some-spec.yaml --out structure.cif --allow-network
```

It queries Materials Project and Alexandria, recomputes each candidate's
spacegroup locally, and **refuses rather than guessing** when the databases
disagree — printing every candidate so you can adjudicate:

```
refusing: 2 distinct structures match this spec
  mp:mp-149: 2 atoms, a=5.4437 A (conventional), V/atom=20.1648 A^3
  mp:mp-16220: 34 atoms, a=14.6771 A (conventional), V/atom=23.2480 A^3
```

Both are Si in spacegroup 227. One is diamond silicon; the other is a
34-atom clathrate. A resolver that ranked and returned the top one would have
answered confidently and wrongly. Adding the paper's own lattice constant to
the spec separates them. §7 M3 targets **wrong-answer rate under 5%, even at
the cost of a high refusal rate** — a refusal is honest, a wrong structure
silently poisons a benchmark.

### 6. Reading the output

`report/quick.md` carries four things, in this order:

1. **The protocol-induced spread** across the sweep — §4.4's bound, measured
   rather than asserted.
2. **Per sweep point** results, each row naming only what it varied.
3. **Full §5.5 provenance** — git SHA, image id, weights sha256, node, device.
4. **The corpus-scale estimate** in GCD-hours against your real allocation.

And, when the spec carries reference values, the comparison with a verdict:

| observable | reference | computed | deviation | protocol bound | verdict |
|---|---:|---:|---:|---:|---|
| V₀ | 20.4575 | 20.2969 | −0.78% | ±0.00% | **informative** |
| B₀ | 88.5113 | 74.5655 | −15.76% | ±0.07% | **informative** |
| B₁ | 4.3118 | 5.3313 | +23.64% | ±0.31% | **informative** |

`informative` means the deviation clears the protocol bound — our own unstated
choices cannot account for it. It does **not** mean "model error": §4.6 wants
three bounded parts and the extraction bound comes from M4's gold set, which
does not exist. The report says `indeterminate` rather than substituting a
number.

### Tests

```bash
make test          # control plane: schema, protocol, jobgen, provenance, offline discipline
make test-compute  # inside the image: matcalc/MACE-dependent tests, CPU only, no allocation
make test-network  # the OPTIMADE resolver against the live databases
```

`make test-compute` matters more than it looks. The two worst bugs found so
far — elastic constants off by 160× while labelled GPa, and a phonon
displacement recorded in provenance that was never applied — both survived a
container build, a passing ROCm gate and a real GPU run, and both fall out of
a two-second test against ASE's EMT calculator.

`make test-network` is kept out of `make test` on purpose: a provider being
down is not a litbench regression, and a suite that goes red for someone
else's outage stops being read.

## Status

**M0 passes.** Measured on LUMI, project_462001520, 2026-08-20:

| gate | result |
|---|---|
| M0-A image | `lumi-multitorch-torch-…+5117956050b97387`, 12.98 GB, **4 files** on `/project` against the 100k limit |
| **M0-B ROCm gate** | MACE CPU vs MI250X GCD, float64, 3 rattled structures: **ΔE ≤ 8.9e-16 eV/atom, ΔF ≤ 2.1e-15 eV/Å** against tolerances 1e-4 / 1e-3 |
| M0-C spine | 4-task `small-g` array + `afterok` collect, both COMPLETED; offline discipline enforced and self-tested |
| M0-C timing | **18.4 s** for the first point in a batch (model load), **0.4 s** each after — the measured case for §5.2's batching |
| **M0.5 vertical slice** | Bosoni et al. Si diamond, real extraction at L0 from the study's machine-readable record, run end to end on LUMI with a verdicted deviation |
| **M3 OPTIMADE resolver** | live against Materials Project + Alexandria; refuses on ambiguity, and the refusal is demonstrated on real data (Si/227 is both diamond and a clathrate) |
| **M0.5 closed** | the same trace on an *ordinary* paper (Ekuma et al., SrTiO₃) — which litbench classified `functional_out_of_distribution` and refused to score by default |
| **M4 agent 1** | `litbench extract paper.pdf --out spec.yaml` reads a real PDF and proposes a spec: precision 1.00, recall 0.86, **zero fabrications** against the hand annotation (n=1) |
| **Aitta / vision** | 22 models; a vision model read V₀, E_min and the point count off an E(V) curve exactly right in 26 s |

Built and tested: the schema and validators, structure generation and the
OPTIMADE database resolver, protocol lock and sweep grid, the
reference-energy invariant, manifest/jobgen/state including the
`small-g`/`standard-g` guardrail, the batched task runner, the offline
self-test, deferral detection, the recorded review gate, and
scoring/attribution.

Interface-only, pending their milestones: the four extraction agents (M4 —
needs the LeMat-Synth decision and an LLM token), reference chasing's
resolution half (M4), the gold set (M1), and the positive-control reference
values, which stay `None` until they can be cited.

Full breakdown, item by item: [STATUS.md](STATUS.md).
