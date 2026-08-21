# Paper → MLIP benchmark agent — build plan

Working name: `litbench`

## 0. What we are building, in one paragraph

A pipeline that reads a computational materials science paper (DFT or AIMD),
extracts a **machine-executable benchmark spec** — not a CSV of parameters — and
then re-runs the same system with an MLIP and scores the result against what the
paper reported. Papers that cannot be resolved into a runnable spec are not
failures; they are the primary scientific output (a measurement of how
underspecified the literature is).

The critical design decision, which every downstream choice follows from:

> The extractor's output type is `BenchmarkSpec`, which must deserialise into an
> ASE `Atoms` object + a calculator config + a list of
> `(observable, value, uncertainty, unit)` tuples. If it doesn't compile and run,
> the extraction failed. There is no "looks about right" state.

## 1. Scope for v0 — hold this line

**In scope:**
- Crystalline inorganic solids only. No molecules, no MOFs, no surfaces, no
  liquids, no interfaces.
- Ground-state / static observables only:
  - lattice parameters (a, b, c, α, β, γ)
  - bulk modulus, elastic constants (C_ij)
  - formation energy per atom
  - phonon frequencies at high-symmetry points
- PBE and PBE+U only. Skip hybrids, meta-GGA, and anything with a
  non-standard dispersion scheme in v0 — record them as `out_of_scope`.

**Explicitly out of scope for v0 (do not build, do not stub speculatively):**
- MD-derived observables (RDF, MSD, diffusion coefficients). These need
  ensemble/thermostat extraction and long runs. Phase 2.
- Re-running DFT ourselves. We compare MLIP → paper, not MLIP → our-own-DFT.
  Phase 3, and only if v0 shows the extraction is reliable.
- Any web UI. CLI + JSON + CSV.

Rationale: the observables above are exactly what `matcalc` already computes
out of the box, so the "run" half of the pipeline is close to free and all the
engineering effort lands on extraction and structure resolution, which is where
the actual difficulty is.

## 2. Repos to use

### Backbone — extraction (already solves ~40% of this)

**`https://github.com/LeMaterial/lematerial-llm-synthesis`** (Apache-2.0, Python,
`uv`-managed). Read `developer_guide.md` and the "Adding Your Own Case Study"
section of the README first. Relevant facts already confirmed:

- Extension surface is `DomainConfig`, composed of:
  - `PlotFilterConfig` — filters figures by axis labels/units before they reach
    the VLM. Presets exist for catalysis, porosity, superconductivity.
  - `material_extraction_instructions` / `material_output_description` — prompt
    strings for the material extractor.
  - `BaseTextMetricExtractor` — one extra LLM pass over paper text, returns
    `{material: {key: value}}`.
  - `BaseVLMMetricProcessor` — one extra VLM pass over the filtered plots,
    returns the same shape.
  - `BaseOutputWriter` — `AnnotatedJsonWriter` or `CsvMasterWriter`.
- `BatchRunner` handles PDF loading, SI detection, rate-limit retries,
  caching, progress. Do not reimplement any of this.
- Two-phase caching pattern (`--phase synthesis` then `--phase vlm`) exists so
  the expensive OCR/figure pass is done once and multiple models are swapped
  cheaply on top. **Use this pattern.** It is how we will benchmark extractor
  models against each other later.
- There is a Streamlit annotation app at
  `examples/scripts/data_curation/annotator_app.py` writing to
  `annotations/<paper_id>/result_human.json`. **This is our gold-set tool.**
  Adapt it rather than writing a new one.
- Eval scripts under `examples/scripts/evaluation/` already do
  judge-vs-human agreement and extractor ranking.

Decision to make in M0: **fork vs. depend**. Default assumption is fork, because
we need a `DomainConfig` whose "material" is a *calculation* rather than a
synthesised sample, and that may not fit their type signatures cleanly. Evaluate
and record the answer in `NOTES/lemat-integration.md`.

### Backbone — run + score

- **`https://github.com/materialyzeai/matcalc`** — the closest thing to a
  drop-in for the run half. Has `mtc.benchmark.ElasticityBenchmark`,
  `mtc.benchmark.PhononBenchmark`, `BenchmarkSuite`, `load_fp(...)` for
  pretrained potentials, `results.to_csv(...)`. Interfaces Phonopy.
  **Start here before writing any property-calculation code.**
- **`https://github.com/TorchSim/torch-sim`** (`pip: torch-sim-atomistic`) —
  batched, GPU-native relaxation and MD across MACE, Fairchem, SevenNet, ORB,
  MatterSim, metatomic, Nequix. Use when we need throughput over a few hundred
  specs, or for Phase 2 MD.
- **`https://github.com/materialsvirtuallab/matgl`** — TensorNet, M3GNet,
  CHGNet, SO3Net via `PESCalculator` (an ASE calculator). Note v2.0.0 moved to a
  PyG backend as default.
- Additional potentials, as ASE calculators: `ACEsuit/mace`,
  `FAIR-Chem/fairchem`. Verify current install instructions at build time —
  these move fast.
- **`https://github.com/phonopy/phonopy`** — finite-displacement force
  constants. Reached through matcalc; don't drive it directly unless needed.

### Structure resolution (the actual bottleneck — see §4)

- **`https://github.com/materialsproject/pymatgen`** — `StructureMatcher`,
  `SpacegroupAnalyzer`, CIF parsing, `Composition`.
- **`https://github.com/materialsproject/api`** (`mp-api`) — Materials Project
  queries by composition + spacegroup.
- **`https://github.com/Materials-Consortia/optimade-python-tools`** —
  federated query across COD, OQMD, AFLOW, NOMAD and others through one
  interface. This is the right abstraction for "find me any structure matching
  this composition and spacegroup", rather than writing a client per database.

### Utilities

- **`pint`** — unit parsing and conversion. Every numeric field is a
  `pint.Quantity`, never a bare float. Non-negotiable.
- **`pydantic`** v2 — the `BenchmarkSpec` schema, with validators.
- **`docling`** or **`marker`** — only if LeMat-Synth's existing OCR path
  (Mistral OCR) proves inadequate on our paper set. Test before adding.

### Deployment and packaging — LUMI, AMD/ROCm (see §5.6–5.8)

The target cluster is **CSC LUMI**, which is AMD/ROCm. That is now a decision,
not an open question, and it makes packaging a first-class part of the build
rather than a deployment afterthought.

- **`cotainr`** — builds a Singularity/Apptainer image from a conda
  environment file, unprivileged, on a LUMI login node. This was the intended
  primary packaging tool. **M0-A rejected it**, for a reason specific to
  building *on top of* a LAIF image: those images keep PyTorch in their own
  venv at `/opt/venv`, and a cotainr conda layer sits beside it, so
  `pip install mace-torch` into the conda env resolves torch from PyPI — a
  CUDA wheel. See §5.7 and `NOTES/lumi-environment.md`. cotainr remains the
  right tool for building an image from scratch rather than layering onto one.
- **`lumi-container-wrapper`** (Tykky) — `conda-containerize new --prefix <dir>
  env.yml` produces a container plus PATH wrappers, so `python` behaves as if
  the env were activated normally. Our fallback if an explicit `singularity
  exec` in every job script proves annoying.
- **LUMI AI Factory containers** — `/appl/local/laifs/containers/`
  (`lumi-multitorch-rocm-*` … `lumi-multitorch-full-*`), reached via
  `module use /appl/local/laifs/modules && module load
  lumi-aif-singularity-bindings`. Prefer building on top of the ROCm/PyTorch
  layer over compiling PyTorch ourselves. As of the January 2026 system update
  these are timestamp-versioned and ship a JSON software bill of materials —
  record the exact tag in provenance.
- **`https://github.com/Looong01/pyg-rocm-build`** — prebuilt PyG /
  `torch-scatter` / `torch-sparse` wheels for ROCm. Needed only if matgl's PyG
  backend pulls in the compiled extras. Check before assuming it does.
- **`apptainer`/`singularity`** — how every compute-plane job is launched.
  Users **cannot** `singularity build` on LUMI login nodes (no root/fakeroot),
  which is why cotainr exists; for a `.def`-file build use `module load
  CrayEnv PRoot` instead.

### Reference reading — survey these, don't necessarily depend on them

- `https://github.com/JuDFTteam/best-of-atomistic-machine-learning` — ranked
  index of the whole ecosystem. **Task for Claude Code: read this list and
  report anything relevant we've missed, especially in the benchmarking and
  workflows categories.**
- `https://github.com/janosh/matbench-discovery` — protocol and metric design
  for MLIP benchmarks. Steal the reporting conventions.
- `https://github.com/AI4ChemS/mofsim-bench` — a recent, well-structured
  domain-specific MLIP benchmark. Good template for repo layout and how to
  present per-property results.
- `https://github.com/Quantum-Accelerators/quacc` — DFT recipe layer. Not used
  in v0, but this is what Phase 3 would build on if we re-run DFT ourselves.
  Note their elastic workflow was recently overhauled with breaking changes.
- CURIE benchmark (arXiv:2503.13517) — their DFT-P task defines a parameter
  field list (`software`, `functional`, `k-points-grid`, `pseudopotentials`,
  `basis_set`, `energy_cutoff`, `hubbard_U`, ...) with `NaN` for missing. Use it
  as a starting point for our schema and as an external eval to compare against.
- RESCORE (arXiv:2604.04324) — Analyzer/Coder/Verifier loop for
  paper-to-simulation recovery in control systems. Their recoverability framing
  is what we're porting to materials.

## 3. Repo layout

```
litbench/
  pyproject.toml            # uv, python 3.11 (match LeMat-Synth)
  src/litbench/
    schema/
      spec.py               # BenchmarkSpec, Field[T], Provenance, SourceTag
      observables.py        # Observable types + canonical units
    agents/                   # §4.7's four agents' IMPLEMENTATIONS -- prompts, sampling
                              #   config, few-shot examples, and each agent's own eval
                              #   script live here, one self-contained folder per agent.
                              #   Nothing outside agents/ imports from inside a specific
                              #   agent's folder -- only the Protocol contracts below.
      text_extractor/
        agent.py             # AGENT 1: implements extract.method_extractor.MethodExtractor
        prompts.py            # (added when M4 starts -- nothing to put here yet)
        eval.py                # per-agent gold-set precision/recall (§7 M4 acceptance)
      vlm_extractor/
        agent.py             # AGENT 2: implements extract.observable_extractor.ObservableExtractor
        prompts.py
        eval.py
      critic/
        agent.py             # AGENT 3: implements validate.critic.FieldVote
        prompts.py
        eval.py
      localizer/               # L1/L2 only; not built until M1's gold set exists
        agent.py             # AGENT 4: implements extract.localizer.Localizer
        prompts.py
        eval.py
    extract/                  # CONTRACTS the four agents satisfy, plus non-agent glue.
                              #   This is what cli.py and the rest of the pipeline
                              #   import -- never an agents/<name>/ module directly.
      domain_config.py      # the LeMat-Synth DomainConfig for DFT papers
      method_extractor.py   # Protocol AGENT 1 implements -- text -> method fields
      observable_extractor.py  # Protocol AGENT 2 implements -- filtered figures -> observables
      plot_filter.py         # PlotFilterConfig for EOS / phonon / DOS plots (pre-filters agent 2's input)
      localizer.py           # Protocol AGENT 4 implements; see §6.1
    resolve/
      structure.py          # composition+spacegroup -> candidate structures
      references.py         # chase "same settings as ref [17]"
      digitize.py           # curve extraction (Phase 2)
    validate/
      units.py              # pint normalisation, canonical unit table
      physics.py            # deterministic sanity checks (see §5) -- NO LLM, ever
      critic.py             # Protocol AGENT 3 implements -- cross-model field voting, text-vs-table only (§4.7)
    compile/
      to_ase.py             # BenchmarkSpec -> Atoms + calculator config
      protocol.py           # protocol lock: paper settings -> workflow params
      references.py         # elemental reference states, computed with the MLIP
      runner.py             # thin wrapper over matcalc BenchmarkSuite
    sensitivity/
      sweep.py              # vary each missing/uncertain field, record spread
      controls.py           # positive controls with known-good MLIP accuracy
    potentials/
      registry.py           # name -> weights, version, training functional (§4.3),
                            #   rocm_status (§5.8). First-class, not looked up.
      fetch.py              # control-plane weight pre-fetch into the shared cache
    execute/
      jobgen.py             # BenchmarkSpec set -> sbatch array scripts
      manifest.py           # content-hashed task manifest, the source of truth
      state.py              # poll sacct, classify tasks, drive resubmission
      collect.py            # gather array outputs -> results table
    score/
      metrics.py            # per-observable deviation, tolerance bands
      attribute.py          # split deviation: extraction / protocol / model
      report.py             # CSV + JSON + markdown summary
    cli.py                  # extract / review / submit / collect / score
  env/
    litbench-cpu.yml        # control plane: no torch
    litbench-rocm.txt       # compute plane: pip requirements layered into the LAIF
                            #   base image's own venv. MACE + torch-sim + matcalc;
                            #   never torch itself (§5.7)
    litbench-rocm.lock.txt  # the resolved transitive closure, written by the build
  site/
    lumi.yaml               # THE site. account, small-g/standard-g, /project paths,
                            #   container path, GCD accounting, walltime defaults
    <other>.yaml            # nothing site-specific in src/, even with one site
  bootstrap/
    lumi.sh                 # singularity build + PRoot -> .sif on /project, one command
    litbench-rocm.def       # the recipe lumi.sh renders and builds
    check_site.py           # §5.8 CPU-vs-GCD gate; pass/fail per potential
  Makefile                  # site-lumi / fetch-weights / check-site
  gold/                     # hand-annotated ground truth, version controlled
  NOTES/                    # decision log, one file per major choice
  tests/
```

## 4. The run stage — how we actually benchmark against DFT/MD

Once a spec is resolved, the naive move is "load the MLIP, relax, compare
numbers." That produces a deviation that is **uninterpretable**, because it
silently sums three unrelated error sources. The run stage exists to keep them
separable.

### 4.1 Protocol lock

Before any workflow runs, translate the paper's stated settings into workflow
parameters, and record every parameter we had to choose ourselves. Each
observable has settings that shift the answer by more than the MLIP-vs-DFT gap
we are trying to measure:

| Observable | Settings that must be matched | Failure if not matched |
|---|---|---|
| Lattice params | cell+positions vs positions-only relax, `fmax`, symmetry constraints | unconstrained relax breaks symmetry; downstream phonons go imaginary as a protocol artifact |
| EOS / bulk modulus | volume range, fit form (Birch–Murnaghan vs Vinet) | fit form alone moves B₀ at the percent level |
| Elastic constants | strain magnitude, finite-difference vs stress-strain fit | strain too large samples anharmonicity |
| Phonons | supercell size, displacement amplitude, ASR enforcement | 2×2×2 vs 3×3×3 differs by ~the model error |
| MD (Phase 2) | ensemble, thermostat + coupling, timestep, equilibration length, system size | equilibration and finite-size effects dominate transport quantities |

Anything the paper did not state becomes an input to the sensitivity sweep
(§4.4), not a silently chosen default.

**Recorded instance (2026-08-21).** "±6%" is ambiguous between a *volume*
window and a *linear-strain* one, and the two differ: ±6.00% against
+6.00%/−5.77%. `matcalc.EOSCalc` implements the second and papers usually mean
the first, so litbench drove the wrong window for the whole of M0.5's first
run. It is now `eos_scan_symmetry`, a locked param and a sweep axis, with the
scan driven in `compile/runner.py` rather than by `EOSCalc`.

Two things this taught that generalise beyond EOS:

- **Bounding a protocol error through a proxy can understate it by an order of
  magnitude.** The mismatch was first bounded indirectly, via the measured
  sensitivity to `volume_range_pct`, at "far below 0.01%". Measured directly it
  is 0.015% on B₀ — and **0.28% on B₁**, because B₁ is a *shape* parameter of
  the E(V) curve and an asymmetric window is a shape perturbation, which is
  exactly what a width proxy cannot see.
- **Admitting a choice widens the bound, and that is the system working.**
  Making `eos_scan_symmetry` an axis moved B₁'s protocol bound from ±0.17% to
  ±0.31%. Nothing about the physics changed; litbench stopped pretending it had
  not made a choice.

### 4.2 Reference states — the formation-energy trap

**Never mix methods across a reference subtraction.** If we take the paper's
elemental references (DFT) and subtract an MLIP total energy, the residual is
dominated by the reference mismatch and tells us nothing about the model.

Rules:
- Elemental (or other) reference states are always recomputed with the *same*
  MLIP, under the *same* protocol, as the target.
- Record the paper's reference convention as its own field. MP-convention
  formation energies use fitted elemental corrections that a raw MLIP
  total-energy difference does not reproduce — if the paper used them, the
  comparison needs the same correction applied or it is not a comparison.
- `compile/references.py` owns this. No other module may construct a
  reference energy.

### 4.3 Functional mismatch is a stratification variable, not noise

A uMLIP trained on MPtrj / OMat24 / MatPES learned one specific flavour of PBE.
If the paper used PBEsol, or PBE+U with a different U, or a dispersion
correction absent from the training distribution, **the model cannot match by
construction** and its deviation is not a model quality signal.

- Record the training-data functional of every potential we run.
- Split every reported number by functional family. Never average across them.
- Add a fourth outcome category alongside `resolved` / `underspecified` /
  `out_of_scope`: **`functional_out_of_distribution`**.

### 4.4 Sensitivity sweep — this is why `sensitivity/` is a real module

For every field that is `missing` or `inferred`, run the calculation across the
plausible range of that field and record the spread.

The decision rule that falls out of it:

> If the protocol-induced spread is larger than our deviation from the paper,
> the comparison is **uninformative** and must be reported as such — not as a
> model score.

This is expensive, which is exactly what torch-sim's batching is for. It is also
the step most MLIP benchmarks skip, and skipping it is how you end up with a
table of numbers that has no error bars.

### 4.5 Positive controls

Never report a model error without them. Take a handful of systems whose MLIP
accuracy is independently known (Matbench Discovery entries) and push them
through the **entire** pipeline, extraction included where the source paper
exists. If those come out wrong, the harness is broken, not the model.

Run as a regression test on every pipeline change. Wire into CI in M5.

### 4.6 Attribution — the actual deliverable of the run stage

Every reported deviation is decomposed into three bounded parts:

1. **Extraction error** — bounded by propagating per-field precision from the
   M4 gold-set evaluation, weighted by how much of this spec was `stated`
   versus `inferred` versus defaulted.
2. **Protocol error** — bounded by the §4.4 sweep.
3. **Model error** — *only what remains* after the first two are bounded.

`score/report.py` must emit all three. A row that reports only the total
deviation is a bug, not a terse output format.

When the residual can't be cleanly assigned, the outcome is
`indeterminate` — which is an honest and useful result, and far better than
attributing a literature ambiguity to a model.

### 4.7 The extraction side is four dedicated agents, not one

M4 (Extractor) is not "call an LLM on the PDF." It is four narrow, separately
evaluable agents, each with one job and a contract that does not leak into the
others. This split is what makes M4's acceptance criterion possible at all —
"field-level precision/recall, `stated` vs `inferred` reported separately" only
means something if each agent's failure mode is isolated.

1. **Text extraction agent** (`agents/text_extractor/`, contract in
   `extract/method_extractor.py`) — a `BaseTextMetricExtractor` subclass.
   Reads paper text, returns method fields (functional, cutoff, k-points,
   Hubbard U, ...). One LLM call class, one job.
2. **VLM extraction agent** (`agents/vlm_extractor/`, contract in
   `extract/observable_extractor.py`) — a `BaseVLMMetricProcessor` subclass.
   Reads figures *already filtered* by `plot_filter.py`'s `PlotFilterConfig`,
   returns observables (EOS points, phonon frequencies). Never sees a figure
   the filter didn't pass — that filtering is what keeps this agent's failure
   mode "misread a curve," not "hallucinated a curve that wasn't the right
   one."
3. **Critic agent** (`agents/critic/`, contract in `validate/critic.py`) —
   cross-model field voting when extractor models disagree. Scoped narrowly,
   and the scope is a hard rule from §8: it votes on **text-vs-table
   consistency only, never on whether a cutoff is physically reasonable**.
   That judgment is deterministic (`validate/physics.py`) and never delegated
   to an LLM, because an LLM critic approving an implausible cutoff as "looks
   fine" is exactly the "looks about right" state §0 rules out.
4. **Localization agent** (`agents/localizer/`, contract in
   `extract/localizer.py`) — **L1/L2 only, not built until M1's gold set
   exists.** Finds the target table/figure/section that a human supplies via
   `--target` at L0. Kept as its own agent, not folded into the text
   extractor, because §6.1 depends on localization and field extraction being
   measurable separately: debugging both failure modes at once, on a
   40-paper corpus, is "how a month disappears."

### 4.7.1 Repo structure: contract in `extract/`/`validate/`, implementation in `agents/`

Each agent is split across two locations, deliberately:

- **The contract** — a `typing.Protocol` in `extract/method_extractor.py`,
  `extract/observable_extractor.py`, `extract/localizer.py`, or
  `validate/critic.py`. This is what the rest of the pipeline (`cli.py`, the
  M4 eval harness, `validate/physics.py`'s neighbours) imports and depends
  on. It has no prompts, no model name, no sampling parameters — just the
  input/output shape.
- **The implementation** — `agents/<name>/agent.py`, satisfying that
  contract, plus (once M4 actually starts building it) `agents/<name>/prompts.py`
  and `agents/<name>/eval.py`. Prompt wording, few-shot examples, and
  model/temperature choices live only here.

Two things this buys, both load-bearing rather than tidiness:

- **Prompt-engineering churn never touches pipeline code.** Iterating on a
  prompt is a change inside one `agents/<name>/` folder; nothing importing
  the Protocol has to change, and nothing outside that folder can accidentally
  come to depend on a specific prompt's phrasing.
- **Each agent is independently evaluable**, which is what actually makes
  M4's acceptance criterion possible: "field-level precision/recall ...
  broken down by field **and by agent**" (§7 M4) needs each agent's own
  `eval.py` producing its own numbers against the M1 gold set, not one
  entangled eval script guessing which agent caused a miss.

No `agents/<name>/` module is ever imported from another agent's folder, and
nothing outside `agents/` imports past the Protocol contract. If code in
`resolve/`, `compile/`, or `score/` ever needs to import from inside
`agents/text_extractor/` directly, that is this rule being violated.

None of the four agents exists before M0's LeMat-Synth fork/depend decision is
written down (`NOTES/lemat-integration.md`) and API keys are available — the
Protocol contracts can be (and are) stubbed earlier, but a stub that makes a
real call is worse than no stub, so both `agents/` and the contract modules
stay interface-only until M4 actually starts. See
`NOTES/agent-layout.md` for the repo-structure decision itself.

## 5. Execution model — Slurm, not local

Simulations run as batch jobs on a cluster. This is not a deployment detail
bolted on at the end; it puts a hard boundary through the middle of the
pipeline and the module structure has to respect it from M0.

### 5.1 The control plane / compute plane split

**Control plane** — login node or laptop. Has network. Runs: PDF fetching, LLM
and VLM API calls, structure resolution (OPTIMADE / MP queries), reference
chasing, job generation, result collection, scoring.

**Compute plane** — batch nodes. **Assume no outbound network.** Runs: MLIP
evaluation only.

A correction worth stating plainly, because it removes a tempting excuse: LUMI
compute nodes *do* reach the internet, through NAT gateways in the same address
block as the login nodes. The offline rule is therefore **self-imposed**, and it
stays. A job that downloads a checkpoint at runtime is not reproducible (the
artefact can change under us), not restartable (the download is a failure mode
inside the walltime), and not attributable (we cannot say which weights produced
a number). Treat available network on a compute node the way you would treat an
unlocked door in a clean room.

The rule that follows, and it is the one most likely to be violated by accident:

> A `BenchmarkSpec` crossing into the compute plane must be **fully
> self-contained**: a JSON spec, a resolved CIF on disk, and a local path to
> pre-downloaded model weights. If a job would need to query a database,
> download a checkpoint, or call an API, that is a bug in the control plane.

Practical consequences:
- Model weights are pre-fetched on the login node into a shared cache.
  Set `HF_HOME` / `TORCH_HOME` to a project-filesystem path and export
  `HF_HUB_OFFLINE=1` in the job script so a missing cache fails loudly at
  startup instead of hanging on a network timeout for the whole walltime.
- Structure resolution (M3) must fully complete before submission. A spec that
  is `AmbiguousStructure` never becomes a job.
- No API keys in job scripts. Ever. They belong to the control plane only.
- On LUMI, additionally unset/blank the proxy variables in the job script and
  set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`. Then add a compute-plane
  self-test that asserts a network call *fails*, and run it in the M0 smoke job.
  We are enforcing our own rule, so we have to test that it is enforced.

### 5.2 Job granularity — batch inside the task, don't spam the scheduler

Naive mapping is one sweep point → one job. For a 400-paper corpus with ~80
sweep points each that is ~32,000 jobs, which is bad scheduler citizenship,
slow under fair-share, and will get someone's attention.

Correct mapping:
- **One array task = one GPU = a *batch* of sweep points**, evaluated together
  through torch-sim. Batching many structures on one GPU is torch-sim's entire
  value proposition; use it here rather than at the outer loop.

  *Measured at M0-C: batching pays for itself on compute alone, before the
  scheduler argument above is counted.* One MACE equation-of-state point on an
  8-atom Si cell, one MI250X GCD, float64, cuEquivariance off: the **first**
  point of a batch costs **18.4 s**, and every point after it **0.4 s**.
  Loading the model is essentially the whole of that difference — about 97% of
  the first point. One task per sweep point pays that load once per point;
  batched, it is paid once per task, so a 9-point sweep is **21.4 s** instead
  of ~128 s of compute, before counting nine separate queue waits. The
  corollary is that at this system size our cost is dominated by model loading
  rather than by physics, which is exactly why the binning bullet below says
  measure first: the crossover moves once a phonon supercell is in play.
  `NOTES/gcd-timing.md`.
- Group by resource profile, not by paper. Small static relaxations batch very
  well; a large phonon supercell may need its own task. `jobgen.py` bins tasks
  by estimated cost.
- Submit as `sbatch --array`, one array per (potential, workflow type).

**On LUMI, "one GPU" means one GCD, and the partition choice is a budget
decision:**
- A LUMI-G node is 4× MI250X = **8 GCDs**, each with 64 GB HBM. Slurm exposes
  each GCD as one GPU. Request `--gpus-per-node=1` for a single-GCD task.
- `standard-g` bills the **whole node** regardless of what you use. Putting a
  1-GCD task there wastes 8× the allocation. Our tasks are single-GCD, so they
  belong in `small-g` (sub-node, ≤3 d, ≤4 nodes). `jobgen.py` must refuse to
  emit a `standard-g` script for a job requesting fewer than 8 GCDs, unless
  explicitly overridden in the site YAML.
- The counterpart: if we ever have ≥8 batchable tasks of similar cost, packing
  them onto one `standard-g` node is *cheaper* than 8 `small-g` tasks, because
  we are billed for the node either way. `jobgen.py` should bin for this. Do
  not build it until M5 — measure first.
- CPU binding matters on LUMI-G: one core per node is reserved for the OS, so
  budget ~7 cores per GCD (`--cpus-per-task=7`) and set the GPU–CPU affinity
  from the site YAML. Getting this wrong costs throughput silently.
- `dev-g` (≤30 min) is for smoke tests and the §5.8 compatibility gate, never
  for production sweeps.

### 5.3 DAG shape — do not adopt a workflow engine in v0

The graph is shallow and embarrassingly parallel:

```
resolve (control plane, done)
   -> sweep array          sbatch --array=0-N
   -> collect              --dependency=afterok:<arrayjobid>
   -> score (control plane)
```

That is a job array plus one dependency. It does not need Parsl, FireWorks,
Covalent, or AiiDA, and adopting one buys a daemon, a database, and a debugging
surface in exchange for nothing at this shape. Emit static sbatch scripts plus
a manifest and drive them with a thin state machine.

Record this in `NOTES/no-workflow-engine.md` with the trigger for revisiting:
if the DAG ever grows conditional branches or multi-stage feedback (e.g. Phase 3
active-learning loops back into DFT), the upgrade path is **Snakemake** (file-based,
resumable, native Slurm executor) — not AiiDA, unless full provenance tracking
becomes a publication requirement.

### 5.4 Idempotence and resumability

Jobs will be preempted, hit walltime, and OOM. Assume every run is a partial run.

- Every task is keyed by a **content hash** of (spec, protocol params, potential
  version, code git SHA). Output path is derived from that hash.
- A task whose output exists and validates is skipped. This is the same
  `--skip-existing` pattern LeMat-Synth already uses on the extraction side;
  mirror it exactly so both halves behave the same way.
- `state.py` polls `sacct`, classifies each task as
  `pending / running / done / failed / timeout / oom`, and generates a
  resubmission array containing **only** the incomplete tasks. Timeouts and OOMs
  get resubmitted with escalated resources, not identical ones.
- Write outputs to scratch, then copy validated results to project storage.
  Never let scratch purging be the thing that loses a week of compute.

### 5.5 Provenance stamping

Every output file records: code git SHA, spec hash, potential name + version +
weight checksum, protocol params actually used, Slurm job ID, node, and wall
time. Without this you cannot answer "which run produced this number" three
months later, and the whole benchmark becomes unciteable.

### 5.6 Site configuration — decided: LUMI only

Nothing cluster-specific goes in `src/`. One YAML per cluster under `site/`
holding partitions, QoS, account, module loads, GPU type, container path,
scratch and project paths, and per-workflow walltime defaults. The site
abstraction stays even though there is currently one site — it is what keeps
LUMI-isms out of `src/`, and it costs almost nothing.

The previous version of this plan left the cluster open and warned that AMD
would fork the stack. **The cluster is now decided: CSC LUMI, LUMI-G, AMD
MI250X, ROCm — and it is the only cluster.** The warning does not go away, it
becomes §5.8's gate.

| | **LUMI** (CSC) |
|---|---|
| Role | everything: dev, control plane, production sweeps |
| GPU | 4× MI250X per node = 8 GCDs (ROCm), 64 GB per GCD |
| Environment | Apptainer `.sif` on `/project/<proj>` (§5.7) |
| Compute-node network | NAT'd; treated as absent (§5.1) |

Aalto Triton is **not** a second site. It is where the repository is edited and
where CPU-only unit tests may run during development; no GPU result from Triton
is reportable, and `site/` gains no `triton.yaml`. This was considered and
deliberately rejected in favour of a single environment — one env file, one
container, no CUDA/ROCm asymmetry to keep in sync.

**The cost of that choice, and how §5.8 absorbs it.** A single-site setup has
no CUDA reference against which "correct" is defined, and every ROCm
compatibility problem now costs a LUMI queue turnaround rather than a 30-minute
one. Two mitigations, both cheap, both mandatory:

- **The reference leg becomes CPU, inside the same container.** Torch's CPU
  backend is the trustworthy oracle: same package versions, same weights, same
  code path, different kernels. A GCD result that disagrees with the CPU result
  is a ROCm bug, and that inference is just as valid as a CUDA comparison would
  have been. It is also *better* in one respect — it isolates the kernel from
  every other variable, which a cross-site CUDA comparison does not.
- **Debug on `dev-g`, never on `small-g`.** `dev-g` has a short queue and is
  designed for exactly this. Compatibility work goes there; production goes to
  `small-g`.

Reconsider only if `dev-g` turnaround becomes the bottleneck on real debugging
work — that is the trigger, and it should be recorded in
`NOTES/single-site.md` alongside this reasoning.

**LUMI facts that constrain the design.** Re-verify each at M0; LUMI changed
substantially in the January 2026 system update and will change again.

- **Partitions.** `standard-g` (whole nodes, ≤2 d, ≤1024 nodes, billed per
  whole node), `small-g` (sub-node, ≤3 d, ≤4 nodes — where nearly all our work
  belongs), `dev-g` (≤30 min at scale, 16 node-hour cap — smoke tests only).
  CPU side: `standard`, `small`, `debug`.
- **Storage and quotas**, and the file-count column is the one that matters:

  | Path | Size | Files | Notes |
  |---|---|---|---|
  | `/users/$USER` | 20 GB | 100k | personal config only |
  | `/project/<proj>` | 50 GB (→500) | **100k** | code, container, weight cache |
  | `/scratch/<proj>` | 50 TB (→500) | 2M | job I/O; subject to cleanup |
  | `/flash/<proj>` | 2 TB (→100) | 1M | billed **3×**; only if I/O-bound |

  `lumi-workspaces` reports usage. **Nothing on LUMI is backed up** — §5.4's
  "copy validated results off scratch" is not paranoia here, it is the only
  thing standing between us and losing the corpus.
- **The 100k file limit on `/project` dictates how we install.** A plain conda
  or pip environment for this stack is tens to hundreds of thousands of small
  files. CSC explicitly rejects quota-increase requests made to accommodate
  one. So §5.7 is a constraint we are obeying, not a style preference — and it
  is why "just `pip install -e .` on the shared filesystem" is not on the table.
- **Billing** is node-hours, and `standard-g` bills the full node. See §5.2.

### 5.7 Installation — one command, container-first

"Easily installable" has a specific operational meaning here: a new person with
a LUMI account runs one command and gets an environment that is *byte-identical
to the one that produced the published numbers*. Reproducibility and
convenience are the same requirement, approached from opposite ends.

Two environment files, version-controlled, one per plane:

- `env/litbench-cpu.yml` — control plane. pydantic, pint, pymatgen, mp-api,
  optimade-python-tools, ASE, matcalc, phonopy, LeMat-Synth deps. **No torch.**
  This runs on a LUMI login node (and on a laptop or Triton for development);
  it must stay light enough to install without ceremony, because it is what
  someone reaches for when they just want to look at a spec.
- `env/litbench-rocm.txt` — compute plane. A pip requirements file: MACE,
  torch-sim, matcalc, phonopy, pymatgen, ASE and litbench's own runtime deps,
  layered into the ROCm base image's venv. **Never contains a CUDA-tagged
  wheel, and never `torch` at all** — torch belongs to the base image, and a
  stray `+cu121` pin (or a bare `torch` that pip is free to resolve from PyPI)
  produces an image that fails at runtime on a compute node rather than at
  build time. The build asserts `torch.version.hip is not None and
  torch.version.cuda is None` before the `.sif` is written, so that failure
  cannot reach a compute node silently.

There is deliberately **no CUDA env file**. Single-site means the ROCm image is
the only compute environment that exists, which is the simplification we bought
by giving up the Triton leg.

**M0-A superseded the packaging tool, not the argument.** This section was
written around `cotainr` building a conda environment from
`env/litbench-rocm.yml`; that file no longer exists, and cotainr was rejected.
The reason is worth stating because it is the same failure this section already
warns about, arriving by a route the section did not anticipate: the LUMI AI
Factory `lumi-multitorch-torch-*` base image does not put PyTorch in a system
Python, it ships a virtualenv at **`/opt/venv`** with `torch 2.10.0+rocm7.0`
inside it. A cotainr conda layer lands *beside* that venv rather than in it, so
the conda Python cannot see the base image's torch — and `pip install
mace-torch` then resolves `torch` from PyPI, which is a **CUDA** wheel, arriving
as a transitive dependency of the one potential the whole project is staked on.
Nothing in the env file would have named CUDA. Tykky fails the same way for the
same reason.

The build therefore layers `env/litbench-rocm.txt` into `/opt/venv` itself, with
`singularity build` plus PRoot (`bootstrap/litbench-rocm.def`, driven by
`bootstrap/lumi.sh`). Everything else in this section is unchanged — one `.sif`
on `/project`, the env-file hash as the identifier, nothing pip-installed into a
running container — because none of it was ever an argument about cotainr. Only
the tool that produces the `.sif` moved. `NOTES/lumi-environment.md`.

Bootstrap surface — the entire installation story is three `make` targets:

```
make site-lumi      # singularity build + PRoot -> /project/<proj>/litbench/litbench-rocm.sif
make fetch-weights  # login node only; populates the shared HF cache + checksums
make check-site     # runs the §5.8 matrix, prints pass/fail per potential
```

LUMI bootstrap, concretely:

```bash
# PRoot, not --fakeroot: LUMI login nodes have user namespaces disabled, so
# `singularity exec --fakeroot` fails with "maximum number of user namespaces
# exceeded". Anticipated in §2's packaging notes; confirmed at M0-A.
module load CrayEnv PRoot
singularity build $PROJECT/litbench/litbench-rocm.sif \
    bootstrap/litbench-rocm.def       # rendered from env/litbench-rocm.txt
```

`bootstrap/lumi.sh` wraps this: it computes the identifier, points
`SINGULARITY_TMPDIR` at scratch (PRoot unpacks the ~13 GB base image into a
sandbox of many small files, which on `/project` would blow the 100k quota
mid-build), builds to `<image>.sif.new` and moves it into place so a failed
rebuild cannot destroy the image that already-queued jobs are about to `exec`.
Budget ~90 minutes; that is the real cost of adding a package, and it is why
the rule below is a rule rather than a preference.

Rules that make this hold up:

- **One `.sif` on `/project`, never a conda tree on Lustre.** One file against
  the 100k limit instead of two hundred thousand. Measured after M0-A: **4
  files** used of 100k, 12.09 GiB of 50 GiB. The argument was never theoretical,
  and the margin is what lets §5.6's file-count check be a cheap tripwire rather
  than a recurring worry.
- Build **into** a LUMI AI Factory ROCm/PyTorch layer rather than resolving
  PyTorch through conda. M0-A sharpened this from "on top of": beside is not
  enough, it has to be the *same* Python, or pip resolves its own torch. Record
  the exact timestamped container tag (e.g. `lumi-multitorch-torch-<tag>`) and
  pin it — `latest` is a symlink and is not reproducible. Since the January
  2026 update these ship a JSON software bill of materials, which is provenance
  we get for free.
- The image is identified by the **hash of its env file plus the base tag**,
  and that identifier goes into every provenance record (§5.5). A number
  produced by an image whose identifier is not in the registry is not
  reportable. This is what makes "byte-identical" checkable rather than a
  claim.
- **`litbench` itself is bind-mounted from `/project`, not baked into the
  image.** A code change must not require an image rebuild — otherwise nobody
  will rebuild, and everyone will start pip-installing into the container at
  runtime, which defeats the whole arrangement.
- **Anything `pip install`ed after the image is built is a bug.** Missing
  package ⇒ edit the env file, rebuild, bump the identifier. No exceptions,
  because the exception is exactly how a benchmark becomes unreproducible.
- Weight cache: `HF_HOME=/project/<proj>/litbench/model-cache`, populated on
  the login node by `make fetch-weights`, read-only and `HF_HUB_OFFLINE=1` in
  jobs. Checksum every weight file at fetch time and store it in the registry —
  §5.5 requires the checksum, and fetch time is the only moment we can get it
  honestly.
- **The fallback, and why it went away.** If driving `singularity exec` in
  every job script had proved unpleasant, the plan was `conda-containerize new
  --prefix $PROJECT/litbench/env <env file>` from `lumi-container-wrapper`
  (Tykky): same containerised result, PATH wrappers so `python` just works,
  friendlier ergonomics, slightly less explicit. It is rejected for the reason
  above — it puts a second Python beside `/opt/venv` exactly as cotainr does,
  and loses the base image's ROCm torch the same way — and it is not missed,
  because the explicit `singularity exec` turned out to be four unremarkable
  lines of the job script (see §10 step 6). What survives is the instruction
  that came with it: **pick one and record it in
  `NOTES/lumi-environment.md`** — the failure mode is drifting between build
  methods and not knowing which produced a given number. That note records the
  choice, including that both of the original candidates lost.
- Also record `NOTES/venv-vs-container.md`: container on the compute plane
  (reproducibility, and the 100k-file limit leaves no alternative), plain
  `uv`/venv acceptable for the CPU control-plane env where none of that
  applies. The dividing line is "does this environment produce a number that
  gets reported" — if yes, it is the container.

### 5.8 The ROCm compatibility gate — run this before anything else

The old §5.6 said "if ROCm is the target, prove one potential runs end to end
before committing." ROCm is now the target, so that becomes a standing,
automated gate rather than a one-off M0 errand.

What we expect going in — **confirm every row, do not trust this table**:

| Package | Outlook on ROCm | Note |
|---|---|---|
| PyTorch | fine | use LUMI's ROCm build; never a pip CUDA wheel |
| **MACE** — *required* | ~~expected to work~~ **confirmed, §5.8.1** | pure PyTorch + e3nn. **cuEquivariance is CUDA-only**, so `enable_cueq=False` and we forfeit that speedup |
| **torch-sim** — *required* | expected to work | pure PyTorch; this is the batching §5.2 depends on |
| fairchem v2 | ~~expected to work~~ **refuted at M0-A** | Expected: v2 dropped PyG / torch-scatter / torch-sparse, so nothing compiled to port — "the most likely second potential". Measured, it is the *worst* candidate here. It conflicts with `mace-torch` at the resolver level (`ResolutionImpossible`, every version 1.0.0–2.22.0) so it cannot share this image; installed alone it pins `torch==2.13.0` from PyPI and pulls the whole `nvidia-cu13` stack — the §5.7 failure exactly. Needs its own image built against the ROCm index |
| matgl ≥2 | ~~verify~~ **installs clean, M0-A** | PyG-only now (DGL removed). matgl 4.0.3 resolves alongside `mace-torch` and pulls `torch-geometric` 2.8 — the pure-Python PyG core, **no compiled `torch-scatter`/`torch-sparse`** — so the `pyg-rocm-build` wheels §2 flagged are not needed. In the image; not yet gated |
| SevenNet / ORB / MatterSim | probably | pure torch; verify individually |
| phonopy, pymatgen, ASE, matcalc | fine | CPU-only |
| DGL | avoid | do not accept a dependency that reintroduces it |

**MACE is the one required potential.** Everything below it in that table is
opportunistic: attempted, recorded in `NOTES/rocm-compat.md`, and added to the
benchmark if it passes. None of them blocks a milestone. This keeps the M0 gate
narrow — one potential to make work, not five.

But note what a single required potential means: **MACE on ROCm is now a single
point of failure for the whole project.** That is the price of the narrow scope
and it is a reasonable one given MACE is the most likely of the set to work.
The insurance is §5.8's fallback list below, and it is why the CPU path is
worth keeping viable rather than treating as a curiosity.

**The gate.** For each potential in `potentials/registry.py`, run a fixed
3-structure energy-and-force check on two targets *inside the same container*:

1. **LUMI CPU** (`small` partition, or the CPU side of a `dev-g` node) — the
   reference. Same versions, same weights, same code path, different kernels.
   This is where "correct" is defined.
2. **LUMI MI250X GCD** (`dev-g`) — the one that actually runs production.

Require agreement to **1e-4 eV/atom and 1e-3 eV/Å**. This is `make check-site`.

- Do the comparison in **float64 on both legs** for the reference check.
  Otherwise fp32 non-associativity produces disagreements at roughly the
  tolerance we care about, and we will spend a day chasing a rounding artifact
  instead of a ROCm bug. Production can then run fp32/fp64 as measured.
- A potential that fails is marked `unsupported_on_rocm` in the registry and
  **excluded from runs**. It is not quietly run anyway with a caveat in a
  footnote — a silently-wrong force field is exactly the failure mode §4.6
  exists to prevent, and it would masquerade as model error forever.
- The CPU reference is not merely a stand-in for the CUDA leg we gave up. It
  isolates the GPU kernel from every other variable — package versions, weight
  files, graph construction — which a cross-site CUDA comparison would have
  confounded. On this specific question it is the better experiment.
- What it *cannot* catch: a bug in a dependency shared by both legs. Guard that
  with the §4.5 positive controls, which compare against externally known
  values rather than against ourselves. The two checks are complementary and
  neither substitutes for the other.
- Record everything in `NOTES/rocm-compat.md`. That note is a genuine secondary
  contribution — the ROCm status of the MLIP ecosystem is not written down
  anywhere public.
- `make check-site` joins the §4.5 positive controls as a regression test on
  every pipeline change and every image rebuild.

**Losing cuEquivariance is a throughput fact, not a correctness one.** It does
not threaten the science, but it does invalidate any GPU-hour estimate taken
from CUDA benchmarks. The §9 sweep-cost estimate must be redone with measured
MI250X numbers before we commit to a corpus size — see M0 step 5. (Done at
M0-C. The answer, and the caveats that come with it, are in §9.)

**The fallback, decided in advance so it is not decided under pressure.** If
MACE does not clear the gate, we do not force it. In descending preference:

1. **Run the CPU path on LUMI-C.** For 2-atom EOS work this is entirely viable
   — the M0.5 pilot system is seconds either way — and LUMI-C is large. This
   buys unlimited time to fix the GPU path without blocking the science, and
   it is the reason the CPU reference leg above is worth building properly
   rather than as a throwaway.
2. **Try the next potential in the table — matgl first**, and make *it* the
   required one. It is the only other potential we have actually installed on
   the ROCm base: it resolves alongside `mace-torch` and needs no compiled
   graph extensions. This list originally named fairchem v2 here, "being the
   cleanest pure-torch install", on the strength of the table above; M0-A
   reversed that, and fairchem is now the one candidate that provably *cannot*
   share this image. The lesson generalises past this entry: deciding a
   fallback in advance only pays if the fallback is checked as well as chosen,
   because a fallback nobody has installed is a plan with an untested step in
   the middle of it — which is the situation deciding in advance was meant to
   avoid.
3. **Debug the ROCm path properly**, with the CPU leg as the oracle — layer by
   layer until the disagreement is localised. Report upstream.
4. **Narrow and report.** "These are the potentials that run correctly on
   Europe's largest public GPU machine, and these are the ones that don't" is
   itself a finding worth publishing, and it is honest.

What is *not* on the list, now that this is a single-site project: quietly
moving GPU production to Triton. If that becomes the answer, it is a change to
§5.6 with a written justification, not an improvisation under deadline.

### 5.8.1 Recorded result — MACE cleared the gate (M0-B)

The fallback list was not needed. On 2026-08-20, from `litbench-rocm.sif` on
LUMI `dev-g`, MACE `mace-mp-0` agreed between the LUMI CPU leg and one MI250X
GCD — float64 on both, `enable_cueq=False`, weights checksum verified before
the calculator was built — on three structures, to **ΔE ≤ 8.9e-16 eV/atom**
against a tolerance of 1e-4 and **ΔF ≤ 2.1e-15 eV/Å** against 1e-3. Eleven
orders of magnitude inside tolerance, on the first attempt, and reproduced by
`make check-site` after the image was rebuilt. The criteria above stand exactly
as written; this subsection records that they were met, and three things about
the result that the criteria do not say.

- **The three structures are deliberately rattled** (seeded, 0.05 Å) before
  evaluation. A perfect cubic crystal has zero forces on every atom by symmetry,
  so the force half of the gate would have compared zero against zero and passed
  vacuously — a gate that cannot fail is not a gate. Rattling produces forces of
  0.19–0.90 eV/Å, which is what makes the 1e-3 eV/Å tolerance an actual test.
- **Agreement to 1e-15 says the ROCm kernels are right. It does not say MACE
  is.** The caveat above is unchanged and now load-bearing: what this gate
  cannot catch is a bug shared by both legs, and the §4.5 positive controls that
  would catch it still carry `reference_value=None`, deliberately, until a
  citable entry exists. Until they are filled in, no model-error claim is
  supportable and the gate passing must not be read as one.
- **The single point of failure was real; it simply did not fire.** MACE being
  the most likely of the set to work was the reason for accepting it, and the
  reasoning held — but the fallback list stays where it is, corrected, because
  the next required potential may not be so obliging.

Per-structure numbers, the conditions in full, and the opportunistic-potential
findings that make the note a secondary contribution are in
`NOTES/rocm-compat.md`.

## 6. Autonomy levels and human-in-the-loop

The agent is not all-or-nothing. Three levels, and we move up them as evidence
accumulates rather than starting at the top.

| Level | Localisation | Spec approval | Used in |
|---|---|---|---|
| **L0** | Human points at a section/table/figure | Human approves every field | M0.5 pilot |
| **L1** | Agent localises, human confirms target | Human approves the spec | M1–M5 |
| **L2** | Fully autonomous | Auto, with low-confidence queue | M6 scale |

### 6.1 Targeting — `--target`

At L0/L1 the human scopes extraction to a specific part of the paper:

```
litbench extract paper.pdf --target "Table 2, row Si"
litbench extract paper.pdf --target "section:3.2"
litbench extract paper.pdf --target "figure:4a"
```

This matters more than it looks. Extraction has two distinct failure modes —
**localisation** (finding the right numbers in the paper) and **field
extraction** (reading them correctly once found). `--target` removes the first
so we can measure the second in isolation. Debugging both at once, on a
40-paper corpus, is how a month disappears.

`--target` is not pilot scaffolding to be deleted later. It stays permanently
as the escape hatch for hard papers and as the interface for anyone who wants
one specific result rather than a corpus sweep.

### 6.2 Review gate — `litbench review`

The agent proposes a `BenchmarkSpec`; a human approves or edits it before it
becomes jobs. Emit a diff-able YAML with every field's `source` tag and evidence
span visible, so review is "check the four `inferred` fields" rather than
re-reading the paper.

At L2 this becomes a **queue**, not a gate: specs above a confidence threshold
proceed automatically, the rest land in a review list. The threshold is
calibrated against the M1 gold set, not guessed.

Approved and rejected specs are both persisted. Rejections are training signal
for prompt iteration and the honest denominator when reporting extraction
accuracy — silently dropping them inflates the numbers.

**The approval is written down (2026-08-21).** `litbench review --approve`
stamps `provenance.reviewed_by` / `reviewed_at` / `code_git_sha` into the spec
itself, writing through the loaded YAML so the file's comments and citations
survive — those comments are where the evidence for each field lives, and a
model round-trip would delete them. Two refusals guard it: a spec with missing
required fields cannot be approved (§10), and neither can one with an
outstanding **ERROR**-severity physics validator issue. A human may well be
right to overrule a validator, but the way to do that is to fix the spec or
fix the validator — approving over a deterministic check is the "looks about
right" state §0 rules out. `litbench compile` says so when a spec carries no
approval; it does not refuse, because compiling costs nothing and L0 legitimately
compiles before approving.

## 7. Milestones

Each milestone has a hard acceptance criterion. Do not start the next one until
the current one passes. Report results in `NOTES/` before moving on.

### M0 — Survey and decide (no production code)

1. Clone LeMat-Synth. Get `uv sync && uv pip install -e .` working. Run the
   porosity case study end to end on 2 PDFs to confirm the environment.
2. Read `src/llm_synthesis/config/domain_config.py`,
   `plot_filter_config.py`, `domain_metrics/base.py`,
   `runners/batch_runner.py`. Write `NOTES/lemat-integration.md` answering:
   - Can `DomainConfig` express "the unit of extraction is a *calculation*, not
     a synthesised material"? If the `materials -> {metric: value}` return shape
     is load-bearing everywhere, what breaks?
   - Fork or depend? Justify.
3. Read `best-of-atomistic-machine-learning` and report missed tooling.
4. Stand up a minimal `matcalc` run: load one pretrained potential, run
   `ElasticityBenchmark` on 3 known structures, confirm numbers are sane.
5. **The ROCm gate — do this first, before anything else in M0 matters.**
   The whole project is staked on an AMD machine; find out in week 1, not
   month 3. Order matters, and it is cheapest-first:

   **M0-A — the environment.** `cotainr build` the ROCm image per §5.7, on a
   LUMI login node. Record the base container tag and the env-file hash.
   Decide cotainr vs. `lumi-container-wrapper` and write
   `NOTES/lumi-environment.md`. Then verify the `/project` file count is in the
   thousands, not the hundreds of thousands (`lumi-workspaces`) — if it isn't,
   the packaging is wrong and will hit the quota wall later, when it is far
   more expensive to fix.

   **M0-B — the ROCm gate. This is the step the project is staked on.**
   `make fetch-weights` on the login node (checksums into the registry), then
   run the §5.8 two-leg check for **MACE**: LUMI CPU vs. one MI250X GCD on
   `dev-g`, float64, 3 structures, agreeing to 1e-4 eV/atom and 1e-3 eV/Å.

   **If MACE fails this, stop and work the §5.8 fallback list** — do not
   proceed to M0-C, and do not start M0.5. Everything downstream assumes a
   working potential, and building on top of a broken one wastes weeks.

   Then attempt the opportunistic potentials (fairchem v2, matgl, SevenNet) and
   record each outcome in `NOTES/rocm-compat.md`. **None of these blocks M0** —
   timebox the attempt, record what happened, move on. The note is a real
   secondary output; the debugging is not the project.

   **M0-C — the HPC spine.**
   - Run a job with `HF_HUB_OFFLINE=1` and the proxies unset, including the
     assert-network-fails self-test from §5.1.
   - Submit a trivial 4-task `sbatch --array` on `small-g` with an `afterok`
     collect job.
   - Confirm `jobgen.py` refuses to emit a `standard-g` script for a 1-GCD
     task (§5.2). Test the guardrail, not just the happy path.
   - **Time one representative calculation on one MI250X GCD**, with
     cuEquivariance off, and redo the §9 sweep-cost estimate in GPU-hours
     against the actual allocation. A CUDA-derived estimate is not valid here
     and using one is how a corpus size gets committed to that we cannot
     afford.

6. Fill in `site/lumi.yaml` from the M0-A/M0-C results. Nothing learned in
   step 5 may end up hard-coded in `src/`.

**Acceptance:**
- Both halves of the pipeline run independently on toy input.
- The fork/depend decision is written down with reasons.
- **MACE passes the §5.8 CPU-vs-GCD agreement check on LUMI**, and
  `make check-site` reproduces that result in one command. Other potentials
  are recorded in `NOTES/rocm-compat.md`, pass or fail, and neither outcome
  blocks acceptance.
- A Slurm array job with an `afterok` dependency has completed on LUMI
  `small-g` from a compute node with the offline discipline enforced and
  self-tested.
- **A fresh clone plus one `make site-lumi` reproduces the environment**, and
  the resulting image identifier matches the one recorded in M0-A. If someone
  else cannot do this without asking us questions, M0 has not passed.
- A measured MI250X GCD-hour figure exists for one representative calculation,
  and the §9 sweep-cost estimate has been redone from it against the real
  allocation.

> **Passed on LUMI (`project_462001520`), 2026-08-20/21.** The criteria above
> are left exactly as written — this line records that they were met, not what
> they should have been. The gate result is in §5.8.1; the evidence behind the
> other bullets is in `NOTES/lumi-environment.md` (the environment, and why
> M0-A's answer to "cotainr vs. Tykky" was *neither* — §5.7),
> `NOTES/rocm-compat.md`, `NOTES/gcd-timing.md` (the redone §9 estimate) and
> `NOTES/compute-plane-network.md`.

### M0.5 — Vertical slice: one paper, one observable, L0

Before the gold set. The point is to prove the whole spine works end to end on
the easiest possible input, so that every later failure can be attributed to
difficulty rather than to plumbing.

**Paper:** Bosoni et al., *How to verify the precision of density-functional-theory
implementations via reproducible and universal workflows*, Nat. Rev. Phys. 6,
45–58 (2024). arXiv:2305.17274. Data archived on Materials Cloud (CC-BY).

Why this one:
- The observable is an equation of state on cubic unaries — a 2-atom cell, so
  the simulation cost is seconds and the HPC path can be exercised without
  waiting on an allocation.
- Cubic elemental structures make resolution trivially checkable: the resolver
  returns the right prototype or it doesn't, with nothing to adjudicate.
- The underlying dataset is separately published in machine-readable form, so
  we have **independent ground truth for the extraction itself**, not only for
  the simulation. Both halves can be validated separately — no other paper
  choice gives us this.
- It is a verification paper, so its methods section is specified far above the
  norm.

**Target:** one element's unary EOS (Si diamond or Cu fcc). Extract V₀, B₀, B₁.
Run L0 — human supplies `--target`, human approves the spec.

**A full stage-by-stage trace of this milestone is in §10.** Read it before
writing any code for M0.5; it shows exactly what each stage consumes and emits.

Steps:
1. `litbench extract --target <table/row>` → proposed spec.
2. `litbench review` → human approves, logging which fields needed correction.
3. Resolve structure, compile, submit a **real Slurm array** (even though it is
   trivially small — the point is to exercise §5 end to end, offline node
   included).
4. Collect, score, attribute.

**Acceptance:** one number, produced end to end, with provenance and a three-way
attribution attached — and the extracted spec cross-checked against the
Materials Cloud record. Then repeat on a *second, deliberately ordinary* paper
of the same observable class, chosen for being typical rather than exemplary.

> **Do not read a reproducibility rate off M0.5.** This paper is atypically
> well-specified; that is exactly why it was chosen. The pilot measures whether
> our machinery works, not whether the literature is reproducible. The second,
> ordinary paper is the first honest signal.

### M1 — Gold set first (this comes before the extractor, deliberately)

Build the ground truth before building the thing that predicts it. Otherwise we
will tune against vibes.

1. Select 40 papers. Constraints: open access, crystalline inorganic, PBE/PBE+U,
   report at least one in-scope observable, span at least 4 different journals
   and a 10-year date range. Record selection criteria in `gold/CRITERIA.md`
   so the sample isn't quietly cherry-picked toward easy cases.
2. Adapt the LeMat-Synth Streamlit annotator to our schema.
3. Annotate all 40 by hand. For every field record the value, the unit, the
   page/section it came from, and one of:
   `stated` | `inferred_from_ref` | `inferred_from_convention` | `missing`.
4. For the structure: record the resolution path actually available
   (`cif_in_si` | `database_id` | `composition+spacegroup+lattice` |
   `unresolvable`).

**Acceptance:** 40 annotated papers committed. Report the distribution of
`missing` per field, and the distribution of structure resolution paths. This
number alone is publishable-adjacent and it tells us whether the project is
viable before we've written the hard parts.

### M2 — Schema and validator

1. `BenchmarkSpec` in pydantic. Every field is
   `Field[T] = {value, unit, source: SourceTag, evidence: str, confidence: float}`.
   **There is no bare-float field type in this schema.** `Optional` means
   `missing`, which is a real state that propagates, not a `None` to be
   defaulted away.
2. Deterministic physics validators (`validate/physics.py`). No LLM. Minimum:
   - k-point density vs. cell dimensions (flag if effective density is below a
     configurable threshold, in Å⁻¹ not raw grid counts)
   - plane-wave cutoff vs. the pseudopotential family's recommended minimum
   - `U` present but functional recorded as plain PBE → contradiction
   - formation energy sign and reference-state convention
   - stated spacegroup consistent with stated lattice parameters
   - every unit parses under `pint` and converts to the canonical table
3. Round-trip test: hand-write 5 `BenchmarkSpec`s from the gold set, compile
   them to ASE and run them through matcalc.

**Acceptance:** 5 hand-written specs compile and run. Validators fire correctly
on 10 deliberately corrupted specs.

### M3 — Structure resolver (build this before the text extractor)

This is the highest-risk component and it caps the ceiling of the entire
project. If it only works 50% of the time, nothing downstream matters, and we
want to know that in week 3 rather than month 3.

1. Resolution order: CIF in SI → explicit database ID → OPTIMADE query on
   composition + spacegroup, ranked by lattice-parameter agreement.
2. Use `StructureMatcher` to score and deduplicate candidates.
3. **Refuse on ambiguity.** If the top two candidates are within tolerance of
   each other, return `AmbiguousStructure` with both. Do not pick one.
4. Evaluate against the M1 gold set's recorded resolution paths.

**Acceptance:** report top-1 accuracy, refusal rate, and — the number that
actually matters — **wrong-answer rate**, i.e. confidently returning the wrong
structure. Target: wrong-answer rate under 5%, even at the cost of a high
refusal rate. A refusal is honest; a wrong structure silently poisons a
benchmark.

#### M3.1 — Recorded result: the OPTIMADE leg is built and live

Steps 1–3 are done and running against Materials Project and Alexandria
(`resolve/optimade.py`, `NOTES/optimade-resolver.md`, 2026-08-21). Step 4 —
evaluating it against the gold set's recorded resolution paths, which is where
the three acceptance numbers come from — is blocked on M1 and stays open. So
the mechanism exists and is exercised; the *measurement* of it does not.

Three findings worth carrying forward, because each is a way the obvious
implementation would have produced confident wrong answers:

- **`StructureMatcher` defaults to `scale=True`.** It normalises volume before
  comparing, so diamond Si at 5.43 Å and at 6.00 Å are "the same structure".
  The lattice constant is the quantity being benchmarked, so that default had
  to be turned off.
- **Matching as one structure is not agreeing on the number.** The default
  tolerances group cells 0.7% apart in lattice constant, and 0.7% in V₀ is the
  size of the deviation being measured. Within-group spread is now checked
  separately.
- **Providers disagree about what is filterable.** Alexandria rejects
  `chemical_formula_reduced` in a filter with HTTP 400; only OPTIMADE's
  mandatory subset works everywhere. A hardcoded filter would have made a live
  provider look like an empty one — and a provider that silently contributes
  nothing removes candidates, which is how an ambiguous query turns into a
  confident answer. Failures and truncation are reported and travel into
  provenance.

### M4 — Extractor

Only now. Build the four agents from §4.7 in this order: `agents/text_extractor/`
first (method fields), then `agents/vlm_extractor/` plus its `PlotFilterConfig`
(deferring the filter means the VLM agent grades itself against irrelevant
figures), then `agents/critic/` wired to vote text-vs-table only. Each gets its
own `agent.py` (implementing the Protocol contract in `extract/`/`validate/`),
`prompts.py`, and `eval.py`, per §4.7.1 — do not implement an agent by editing
the contract file directly. `agents/localizer/` stays out of scope for M4 — it
is an L1/L2 concern and the M1–M5 milestones run at L0/L1 with human-supplied
`--target`. Every field must carry an evidence span; a field without one is
rejected by the validator, not accepted with low confidence.

**Acceptance:** each agent's `eval.py` reports field-level precision/recall
against the M1 gold set, broken down by field — a text-extractor miss and a
VLM-extractor miss are different bugs, live in different `agents/<name>/eval.py`
runs, and must not be reported as one number. Report precision separately for
`stated` vs. `inferred` fields — they will differ a lot and the aggregate
number hides it.

### M5 — End-to-end

Wire compile → protocol lock → matcalc → sensitivity sweep → score. Emit
per-paper JSON and an aggregate CSV. Scoring is per-observable relative
deviation with an explicit tolerance band per observable type (lattice
constants and formation energies do not deserve the same tolerance).

Build §4 in this order, and don't skip ahead: protocol lock → references →
positive controls → sensitivity sweep → attribution. The controls come *before*
the sweep because there is no point measuring protocol spread on a harness that
hasn't been shown to reproduce a known-good result.

**Acceptance:**
- All 40 gold papers run.
- Positive controls reproduce their known Matbench Discovery values, and are
  wired into CI.
- Headline table: for each paper, `resolved` / `underspecified` /
  `out_of_scope` / `functional_out_of_distribution`, and for the resolved ones,
  per-observable deviation **with the three-way attribution from §4.6 and an
  error bar from the sweep**. Stratified by functional family.
- Every row where protocol spread exceeds the deviation is flagged
  `uninformative`. Report what fraction of the corpus that is — if it's most
  of it, that is the finding.

### M6 — Scale and report

Run on 300–500 papers. The deliverable is two things:
1. An MLIP benchmark derived entirely from published literature.
2. **A measurement of literature reproducibility**: what fraction of published
   DFT results contain enough information to be re-run, and which fields go
   missing most often. Nobody has this number for computational materials
   science.

## 8. Standing rules for the whole build

- **Never default silently.** If a field is absent from the paper, it stays
  `missing` and propagates to the report. A plausible default is the single
  most dangerous thing this codebase can do, because it converts an honest
  "unreproducible" into a fake benchmark number.
- **The validator is deterministic physics, not a second LLM.** The critic model
  votes only on text-vs-table consistency, never on whether a cutoff is
  reasonable.
- **Units are `pint.Quantity` everywhere.** eV/atom vs eV/f.u. vs kJ/mol will
  otherwise cost a week at the worst possible moment.
- **Cache the expensive pass.** Follow LeMat-Synth's two-phase pattern: OCR and
  figure detection once, model-dependent extraction on top.
- **Deviation from the paper is not automatically our bug.** Published settings
  are chronically underspecified — PAW variant, pseudopotential library version,
  dispersion damping, code version all shift numbers materially. When MLIP and
  paper disagree, the report must distinguish `extraction_uncertain` from
  `genuine_mlip_deviation`, and when we can't tell, say so.
- **Never mix methods across a reference subtraction.** MLIP targets get MLIP
  references, always. See §4.2.
- **No number ships without an error bar and an attribution.** A bare deviation
  is not a result. See §4.6.
- **Positive controls run on every pipeline change.** See §4.5.
- **The compute plane has no network.** Anything needing a database, a
  checkpoint download, or an API call happens on the control plane before
  submission. See §5.1.
- **Every task is idempotent and content-hashed.** Assume every run is a partial
  run. See §5.4.
- **No number ships without provenance.** Git SHA, spec hash, potential version
  and checksum, container image identifier, actual protocol params. See §5.5.
- **The environment is a build artefact, not a state of someone's shell.**
  Nothing is pip-installed into a running container; nothing is installed by
  hand on `/project`. If a package is missing, the env file was wrong — fix it
  and rebuild. See §5.7.
- **No potential runs on LUMI until it passes the §5.8 gate.** A force field
  that is subtly wrong on ROCm produces plausible numbers that we would
  attribute to model error, and we would never find it.
- **Single-GCD tasks go to `small-g`, never `standard-g`.** `standard-g` bills
  the whole 8-GCD node. See §5.2.
- **Copy validated results off LUMI scratch.** Nothing on LUMI is backed up and
  scratch is subject to cleanup. See §5.4.
- **A pilot result is not a corpus result.** M0.5 uses an exemplary paper on
  purpose. Never quote a number from it as evidence about the literature.
- **Commit the decision log.** One file per major choice in `NOTES/`. Future-us
  will not remember why we forked.

## 9. Open questions to resolve during M0/M1

- Does `DomainConfig`'s `{material: {metric: value}}` return shape survive the
  shift from "synthesised sample" to "calculation"? If not, how invasive is the
  fork?
- Do we need per-paper SI PDFs as separate inputs, and does `BatchRunner`'s SI
  detection already handle that?
- What's the right tolerance band per observable? Probably derived from the
  spread across independent DFT studies of the same system — which the gold set
  can tell us, if we deliberately include a few duplicated systems.
- Licensing and PDF access: which corpus can we legally batch-process? Check
  what LeMat-Synth-Papers on HuggingFace already covers before scraping
  anything.

**Resolved since the first draft** (kept here so the reasoning is not lost):

- ~~Which cluster, NVIDIA or AMD?~~ **CSC LUMI, AMD MI250X/ROCm, single
  site.** Triton is where code is edited, not a compute site; no `triton.yaml`.
  See §5.6, including the CPU reference leg that replaces the CUDA comparison
  we gave up.
- ~~Venv or container?~~ **Container on the compute plane**, no exceptions —
  the 100k-file `/project` quota forbids a conda tree outright, so this was
  decided for us. Plain venv is fine for the CPU control-plane env, which
  produces no reported numbers. See §5.7.
- ~~Which potentials?~~ **MACE required; everything else opportunistic.**
  Narrows the M0 gate to one package and accepts MACE-on-ROCm as a single
  point of failure, insured by the §5.8 fallback list.
- ~~Training-data functional: first-class or looked up?~~ **First-class**, in
  `potentials/registry.py`, alongside the weights checksum and the new
  `rocm_status` field. §4.3 and §5.8 both depend on it.

**New, opened by the LUMI decision:**

- Does `matcalc`'s phonon path (via phonopy) have any implicit CUDA assumption,
  or is it clean CPU + a torch calculator? Phonon supercells are our most
  expensive workflow, so a surprise here is expensive.
- Is `/flash` (3× billing) ever worth it for us, or is our I/O pattern — small
  JSON in, small JSON out, weights read once — squarely a `/scratch` profile?
  Default assumption: `/scratch`, and `/flash` needs measured justification.
- Do we need a LUMI-C (CPU) fallback path as a first-class supported mode, or
  only as the §5.8 emergency option? For 2-atom EOS work the CPU path may
  genuinely be competitive once queue time is counted — worth measuring in M0-C
  rather than assuming GPU is faster end to end. Note the §5.8 gate makes the
  CPU path exist anyway, so promoting it is cheap.
- Does `dev-g`'s 30-minute limit and 16 node-hour cap actually suffice for
  compatibility debugging, now that it is our only fast lane? If not, §5.6's
  single-site decision needs revisiting and `NOTES/single-site.md` records the
  trigger. (M0 gave no evidence either way: there was no ROCm debugging to do,
  and `dev-g` turnaround was minutes. Untested, not answered.)

**Resolved at M0** — same discipline as above, the reasoning kept rather than
deleted:

- ~~What is the actual GCD-hour cost of losing cuEquivariance for MACE?~~
  **Measured, and it does not bind.** One MACE EOS point, 8-atom Si cell, one
  MI250X GCD, float64, `enable_cueq=False`: 18.4 s for the first point of a
  batch, **0.4 s** for every point after it. Redone on those numbers, with the
  one-factor-at-a-time design at 9 points per fully-unspecified EOS spec, the
  M6 target of 400 specs × 2 potentials is **~4.8 GCD-hours against a
  5000-hour allocation** — 0.1%. Even the exhaustive-grid variant is ~77
  GCD-hours, 1.5%. The corpus fits by two orders of magnitude, so cuEquivariance
  costs us throughput we can comfortably afford to lose, which is what §5.8
  suspected and could not assert. **Do not over-read it**: the figure is for
  2-to-8-atom cubic cells and a phonon supercell is superlinearly worse, it
  counts GCD-time and not queue time, and it assumes every spec resolves —
  which the whole premise of this project says many will not. All three caveats
  move the number up; `NOTES/gcd-timing.md` carries them.
- ~~Exhaustive grid, one-factor-at-a-time, or a screening design?~~
  **One-factor-at-a-time, as the default.** Cost did not decide it — both fit
  the allocation with room to spare, which is a better problem than the one this
  question expected. What decided it is that §4.4 asks for the spread of *each*
  uncertain field, and §4.6 needs a protocol *bound*: how far our own choices
  could have moved the number. The widest single-factor excursion answers
  exactly that. An exhaustive grid additionally measures *interactions* between
  protocol knobs — a real thing to want, but not the thing being bounded, and
  paying 16× for it by default would be spending the M6 budget on a question
  nobody asked. `build_sweep_grid(..., design="grid")` stays available for when
  a specific interaction is suspected; say so when reporting one.
- ~~Allocation shape: how many GCD-hours, over what period, and does M6 fit
  inside it?~~ **5000 GPU-hours, of which 107 were spent reaching the end of
  M0, and M6 fits with two orders of magnitude to spare** — see above. The
  consequence is that the constraint which actually binds at corpus scale is
  queue time and fair-share, not the allocation. That is a further argument for
  §5.2's batching, which cuts job count rather than compute, and it means M6
  scope should be argued from extraction effort rather than from GCD-hours.
- ~~Is §5.1's offline rule enforced by the site, or only by us?~~ **Only by
  us — measured.** The M0-C self-test opened a raw TCP connection to
  `1.1.1.1:443` from compute node `nid005036`, with the proxies unset, and it
  **succeeded**; an IP rather than a hostname on purpose, so that a DNS failure
  and a routing failure would be distinguishable. Neither occurred. So §5.1's
  claim is confirmed rather than merely asserted, and its "unlocked door in a
  clean room" is literal: nothing about the site — not the network, not the
  scheduler, not the container — stops a job from downloading a checkpoint
  mid-run. The only things holding the door are the job script's environment
  discipline, `Task.require_runnable()`'s refusal to start on a non-local
  weights path, and `HF_HUB_OFFLINE=1` turning a cache miss into a loud failure.
  The reachability observation goes into every provenance record rather than
  being hidden, so any published number carries the fact that it was produced on
  a node that *could* have reached the network and did not.
  `NOTES/compute-plane-network.md`.

---

## 10. Appendix: worked example — one full trace

This is the M0.5 pilot written out end to end, as a reference for what each
stage consumes and emits. Follow the shapes, not the numbers.

> **Values written `<VERIFY>` are not known yet.** They must be read from the
> paper or the Materials Cloud record during M0.5. Do not invent them, do not
> fill them with a plausible default, and do not let a `<VERIFY>` reach a job
> script — the validator must reject it. If a `<VERIFY>` silently becomes a
> number somewhere in this pipeline, that is the exact failure mode this whole
> project exists to prevent.

**Source:** Bosoni et al., Nat. Rev. Phys. **6**, 45–58 (2024).
arXiv:2305.17274, CC-BY 4.0. Main text 23 pp, SI 68 pp.
Reference data: Materials Cloud archive record 2023.81 (CC-BY).

**Target:** Si, diamond prototype, equation of state → V₀, B₀, B₁.

### Step 1 — extract (L0, human-targeted)

```bash
litbench extract data/papers/bosoni2024.pdf \
    --target "unaries EOS, element:Si, prototype:diamond" \
    --out specs/bosoni2024-si-diamond.yaml
```

### Step 2 — proposed spec

```yaml
spec_id: bosoni2024-si-diamond
paper:
  doi: 10.1038/s42254-023-00655-3
  arxiv: 2305.17274
  license: CC-BY-4.0
  target: "unaries EOS, element:Si, prototype:diamond"

system:
  formula: Si
  prototype: diamond
  spacegroup: {value: 227, source: stated, evidence: "main text, protocol section"}
  structure_source:
    kind: prototype_generated       # no CIF needed: cubic, one free parameter
    resolver: pymatgen
    n_atoms: 2

method:
  code:        {value: <VERIFY>, unit: null,  source: stated, evidence: "<VERIFY>"}
  functional:  {value: PBE,      unit: null,  source: stated, evidence: "abstract"}
  all_electron: {value: true,    unit: null,  source: stated, evidence: "abstract"}
  cutoff:      {value: null,     unit: null,  source: not_applicable,
                note: "all-electron reference; no plane-wave cutoff"}
  kpoints:     {value: <VERIFY>, unit: "1/angstrom", source: <VERIFY>}
  smearing:    {value: <VERIFY>, unit: eV,    source: <VERIFY>}
  hubbard_u:   {value: null,     unit: null,  source: stated}

protocol:
  workflow: equation_of_state
  n_volume_points: {value: <VERIFY>, source: <VERIFY>}
  volume_range:    {value: <VERIFY>, unit: percent, source: <VERIFY>}
  eos_fit_form:    {value: <VERIFY>, source: <VERIFY>}
  # HYPOTHESIS to test in M0.5, NOT an assumption to encode:
  # the 2016 Delta-protocol lineage used 7 points spanning +/-6% with a
  # Birch-Murnaghan fit. Confirm against this paper's SI before using.

observables:
  - name: V0
    value: <VERIFY>
    unit: angstrom**3/atom
    uncertainty: <VERIFY>
    source: stated
    evidence: "Materials Cloud record 2023.81"
  - name: B0
    value: <VERIFY>
    unit: GPa
  - name: B1
    value: <VERIFY>
    unit: dimensionless

confidence: 0.0    # nothing verified yet
```

### Step 3 — review gate

```bash
litbench review specs/bosoni2024-si-diamond.yaml
```

Human sees only the fields needing attention: every `<VERIFY>`, every
`source: inferred`. Approving writes `reviewed_by` and `reviewed_at` into the
spec and bumps `confidence`. **A spec containing `<VERIFY>` cannot be approved.**

Log which fields the human had to correct — that list is the first data point
for M4's extraction accuracy.

### Step 4 — protocol lock

```bash
litbench compile specs/bosoni2024-si-diamond.yaml \
    --potential mace-mp-0 --potential tensornet-matpes-pbe \
    --out runs/bosoni2024-si-diamond/
```

Emits, per potential:
- `structure.cif` — diamond Si, generated from spacegroup 227 + one lattice
  parameter, seeded at the paper's V₀
- `protocol.json` — the workflow params actually used, with a
  `chosen_by: paper | litbench_default | sweep` tag on every one
- **A flag on the functional mismatch.** The paper is all-electron PBE; both
  potentials were trained on pseudopotential PBE. Per §4.3 this is recorded as
  a known systematic offset, *not* averaged into model error. Whether it rises
  to `functional_out_of_distribution` is a judgement call to make and document
  in M0.5 — all-electron vs PAW PBE is a much smaller gap than PBE vs PBEsol.

### Step 5 — sweep grid

Any `chosen_by: litbench_default` field becomes a sweep axis. If the SI turns
out to specify the fit form and volume range, those axes drop out and the grid
shrinks toward the single baseline point — and the limit case, a paper that
states everything litbench would otherwise have chosen, is a *good outcome*:
the paper was well specified.

```
n_volume_points    : [5, 7, 11]                 if <VERIFY> resolves to "not stated"
volume_range       : [4%, 6%, 8%]               if not stated
eos_fit_form       : [birch_murnaghan, vinet]   if not stated
fmax               : [0.005, 0.01]              litbench's own; never stated
relax_structure    : [True, False]                        "
allow_shape_change : [False, True]                        "
                   → one-factor-at-a-time from the locked baseline
                   → 9 evaluations x 2 potentials
```

Six axes rather than the three a reader of §4.1 would expect. `fmax`,
`relax_structure` and `allow_shape_change` are knobs litbench chooses and a
paper essentially never states, and §4.6's protocol bound is only ever as wide
as the set of knobs we admit to having chosen — a default that lives inside the
runner and never reaches `sweep_axes()` is a silent default with extra steps.
One factor at a time, not the exhaustive 3×3×2×2×2×2 = 144-point grid, for the
reason recorded in §9: the bound wanted is the widest single-factor excursion,
not the interaction structure.

Each evaluation is a 2-atom static energy. The whole set batches onto one GPU in
seconds via torch-sim — measured at M0-C, a 9-point batched sweep on an 8-atom
Si cell took 21.4 s wall, of which 18.4 s was loading the model (§5.2).
Submitting it as a real array job is deliberately absurd for this system size —
do it anyway, per M0.5.

### Step 6 — submit

```bash
litbench submit runs/bosoni2024-si-diamond/ --site site/lumi.yaml
```

Generated `sbatch` for LUMI (illustrative — real values come from the site
YAML; note `small-g` and one GCD, per §5.2):

```bash
#!/bin/bash
#SBATCH --job-name=litbench-eos
#SBATCH --account=project_465XXXXXX
#SBATCH --partition=small-g          # NOT standard-g: this is a 1-GCD task
#SBATCH --array=0-1                  # 2 tasks: one batch per potential
#SBATCH --gpus-per-node=1            # 1 GCD of an MI250X
#SBATCH --cpus-per-task=7            # ~7 cores per GCD on LUMI-G
#SBATCH --mem=60G
#SBATCH --time=00:20:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail

PROJ=/project/project_465XXXXXX/litbench
export HF_HOME=$PROJ/model-cache
export HF_HUB_OFFLINE=1              # fail loudly, don't hang on the network
export TRANSFORMERS_OFFLINE=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY   # §5.1: enforce our own rule

module use /appl/local/laifs/modules
module load lumi-aif-singularity-bindings

srun singularity exec \
     --bind $PROJ:$PROJ \
     --bind /scratch/project_465XXXXXX:/scratch/project_465XXXXXX \
     $PROJ/litbench-rocm.sif \
     python -m litbench.execute.task \
       --manifest runs/bosoni2024-si-diamond/manifest.json \
       --task-index $SLURM_ARRAY_TASK_ID \
       --scratch $SLURM_SUBMIT_DIR/scratch
```

Every value above that is not boilerplate — account, partition, GCD count, core
count, container path, bind mounts, walltime — comes from `site/lumi.yaml`.
Even with one site, if any of it appears in `src/`, that is a §5.6 violation:
the abstraction is what lets a second site be added later without a rewrite.

Then the dependent collect job:

```bash
sbatch --dependency=afterok:$ARRAY_JOB_ID collect.sh
```

Each task writes to a content-hashed path and skips if that path already
validates:

```
results/<sha256(spec, protocol, potential_version, code_git_sha)[:16]>/
    eos.json
    provenance.json
```

### Step 7 — collected result

```json
{
  "spec_id": "bosoni2024-si-diamond",
  "potential": {"name": "mace-mp-0", "version": "<VERIFY>",
                "weights_sha256": "<VERIFY>", "training_functional": "PBE (PAW)"},
  "protocol_used": {"n_volume_points": 7, "volume_range_pct": 6,
                    "eos_fit_form": "birch_murnaghan",
                    "chosen_by": {"n_volume_points": "paper", "...": "..."}},
  "computed":  {"V0": "<from run>", "B0": "<from run>", "B1": "<from run>"},
  "reference": {"V0": "<VERIFY>",   "B0": "<VERIFY>",   "B1": "<VERIFY>"},
  "provenance": {"git_sha": "...", "slurm_job_id": "...", "node": "...",
                 "wall_seconds": 4.2}
}
```

### Step 8 — score and attribute

```bash
litbench score runs/bosoni2024-si-diamond/ --out report/
```

```json
{
  "observable": "B0",
  "deviation_pct": "<computed>",
  "attribution": {
    "extraction": {"bound_pct": "<from gold set>", "basis": "all fields stated + human-reviewed"},
    "protocol":   {"bound_pct": "<from sweep spread>", "n_sweep_points": 9},
    "model":      {"residual_pct": "<remainder>",
                   "caveat": "all-electron reference vs PAW-trained potential"}
  },
  "verdict": "informative | uninformative | indeterminate"
}
```

`uninformative` fires when the protocol bound exceeds the deviation. On this
paper it should **not** fire — if it does, either the SI was less specific than
expected or the sweep is mis-specified, and both are worth knowing on day one.

### What "M0.5 passed" means

- [ ] Zero `<VERIFY>` remain; every one was resolved from the paper or the
      Materials Cloud record, and the resolution is logged
- [ ] The extracted spec matches the Materials Cloud record independently
- [ ] A real Slurm array ran on LUMI `small-g`, from the container, with the
      §5.1 offline discipline enforced and self-tested
- [ ] Re-running `litbench submit` is a no-op (idempotence works)
- [ ] The report carries a three-way attribution and full provenance
- [ ] The same trace, unmodified, runs on a second and deliberately ordinary
      paper of the same observable class

Only the last box licenses any claim about the literature. See §8.