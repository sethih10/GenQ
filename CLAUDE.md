# litbench — instructions for Claude Code

Read this before doing anything else in this repo. Full design is
[PLAN.md](PLAN.md) (the source of truth for *why*); this file is the living
"what's done, what's next" checklist so a fresh session doesn't have to
re-derive it from git history or conversation logs. **Keep this file
updated as you complete things** — edit the checklist below, don't just
leave it stale.

## Where am I running?

```bash
[ -d /appl/local/laifs ] && command -v lumi-workspaces >/dev/null && echo LUMI
```

- Prints `LUMI` → you are on a LUMI login node and everything below is
  unblocked.
- Anything else → control plane only. Do not SSH into LUMI and do not fake
  ROCm results; work the "open work" section instead.

**Do not test this with `hostname`.** LUMI login nodes are called
`uan01`–`uan04`; nothing in the name says "lumi". An earlier version of this
file checked for `lumi` in the hostname, which would have routed every session
to the control-plane-only path and left M0 permanently un-run.

`NOTES/single-site.md` explains why LUMI is the *only* compute site (no
`site/triton.yaml` exists on purpose).

## Non-negotiable rules (PLAN.md S8 — read the full list there)

- **Never fabricate a number.** Not a gold-set paper, not a positive-control
  reference value, not a tolerance band, not a ROCm compat-matrix result. A
  `None`/TODO placeholder is honest; a plausible-looking guess defeats the
  entire project (S8: "never default silently"). If you don't have a real
  cited value, leave it as a TODO and say so.
  - This extends to *parameters we claim to have used*. A knob recorded in
    `params_used` but never passed to the calculation is a fabricated record —
    `compile/runner.py`'s `checked_kwargs` exists because that happened once.
- **MACE is the one required potential** on ROCm (S5.8). Everything else is
  opportunistic — attempt, record the outcome either way in
  `NOTES/rocm-compat.md`, move on.
- **Never `pip install` into a running container.** Missing package → edit
  `env/litbench-rocm.txt`, rebuild via `bootstrap/lumi.sh`, record the new
  image identifier, and **re-run `make check-site`** (S5.8 makes the gate a
  regression test on every image rebuild). A rebuild is ~90 minutes.
- **Single-GCD tasks go to `small-g`, never `standard-g`.**
  `execute/jobgen.py`'s `PartitionGuardrailError` enforces this. Demonstrated
  M0-C: litbench refuses, while `sbatch --test-only` shows Slurm would happily
  have allocated 112 processors for a 1-GCD job.
- **The compute plane has no network, by our own discipline** (S5.1) — and it
  really is only our discipline: measured, a compute node reaches
  `1.1.1.1:443` with the proxies unset (`NOTES/compute-plane-network.md`).
  Every job script unsets the proxy vars and sets
  `HF_HUB_OFFLINE=1`/`TRANSFORMERS_OFFLINE=1`.
- **Ask before spending a real GPU allocation.** Generating and inspecting an
  sbatch script is free. `make bench-quick` costs ~1 GCD-minute and is fine;
  confirm before anything bigger (a real sweep, M5/M6 scale).
- **Commit the decision log.** One file per major choice in `NOTES/`.
- This *is* a git repo (single "Initial commit" as of M0). Don't commit
  without being asked.

## Status: M0 passes

All measured on LUMI, `project_462001520`, 2026-08-20/21.

- [x] **M0-A — environment.** Image
      `lumi-multitorch-torch-u24r70f21m50t210-20260807_115122+5117956050b97387`,
      13 GB, **4 files** on `/project` against the 100k limit. Built by
      layering `env/litbench-rocm.txt` into the LAIF image's own `/opt/venv`
      with `singularity build` + PRoot — **not** cotainr, which would have
      pulled a CUDA torch. Reasoning in `NOTES/lumi-environment.md`.
- [x] **M0-B — the ROCm gate.** MACE `mace-mp-0`, LUMI CPU vs one MI250X GCD,
      float64, 3 rattled structures: ΔE ≤ 8.9e-16 eV/atom, ΔF ≤ 2.1e-15 eV/Å
      against tolerances of 1e-4 and 1e-3. Re-run and passed again after the
      image rebuild. `NOTES/rocm-compat.md`.
- [x] **M0-C — the HPC spine.** Offline self-test as a real 4-task `small-g`
      array with an `afterok` collect job, both COMPLETED. Partition guardrail
      demonstrated against a real submission. One EOS point timed at 14.2 s
      standalone, **0.4 s marginal inside a batch** — `NOTES/gcd-timing.md`.
- [x] `site/lumi.yaml` filled in from the M0-A/M0-C results; nothing learned
      there is hard-coded in `src/`.

- [~] **M0.5 — vertical slice.** Bosoni et al. Si diamond run end to end at L0
      against the study's machine-readable all-electron reference: V₀ −0.78%,
      B₀ −15.76%, B₁ +23.64%, all clearing the protocol bound by two orders of
      magnitude, so all three are `informative`. Confirmed S10's protocol
      hypothesis (7 points, ±6% volume, Birch–Murnaghan) from the raw data.
      **Not closed:** S10's last box — the same trace on a second, deliberately
      ordinary paper — is not done, and S10 says only that box licenses any
      claim about the literature. `NOTES/m05-vertical-slice.md`.

## The pilot loop

```bash
make doctor        # what is broken and the exact fix for each
make bench-quick   # human confirms selection, then ~1 min on dev-g
make test          # 141 control-plane tests
make test-compute  # the same suite inside the image, incl. matcalc/MACE tests
```

`make test-compute` is not optional politeness. The two worst bugs found so far
— elastic constants off by 160× while labelled GPa, and a phonon displacement
recorded in provenance that was never applied — both survived a container
build, a passing ROCm gate and a real GPU run, and both fall out of a
two-second test against ASE's EMT calculator.

## Open work

### Next: finish M0.5 — the ordinary paper

M0.5's first half is done (`NOTES/m05-vertical-slice.md`). What remains is
S10's last box: **the same trace, unmodified, on a second and deliberately
ordinary paper of the same observable class** — chosen for being typical
rather than exemplary. Bosoni et al. was picked *because* it is atypically
well specified; every difficulty M4 exists to handle was absent by
construction. The ordinary paper is the first honest signal about anything,
and it is also the first thing that will genuinely need the extractor.

**The volume-symmetric EOS scan is fixed** (2026-08-21). litbench drives the
E(V) scan itself now, so `eos_scan_symmetry="volume"` — the default — hits a
stated ±6% volume window exactly; `"linear_strain"` reproduces `EOSCalc`'s
+6.00%/−5.77% for papers whose protocol was that. M0.5 was re-run and the
defect measured directly: 0.015% on B₀ and **0.28% on B₁**, against an
indirect estimate of "far below 0.01%". `NOTES/m05-vertical-slice.md` §2.

One trap to keep in view: `specs/example-si-diamond.yaml` is a *shape* example
with placeholder values. It is not an extraction and must never be quoted as
one. `specs/bosoni2024-si-diamond.yaml` is the real one.

### Blocked on things that cannot be invented

1. **`gold/` is empty** — M1 needs 40 real papers, individually justified,
   hand-annotated. `gold/CRITERIA.md` has the selection criteria.
2. **LeMat-Synth** — never cloned. Blocks all four agents in `agents/` and M4.
   Needs their porosity case study run on 2 PDFs, which needs an LLM API key.
   `NOTES/lemat-integration.md` has the exact questions to answer.
   *The API-key half of this blocker is solved:* **Aitta**
   (`https://aitta-api.csc.fi/openai/v1`) serves open-weight models on LUMI
   behind an OpenAI-compatible API, authenticated with a project-tied token
   any LUMI account can mint. Endpoint verified reachable from `uan01`;
   **someone still has to fetch a token** — it is a web login at
   `https://aitta-auth.csc.fi/myToken`. See `NOTES/llm-inference.md`. An
   untracked `.env` also holds a `MISTRAL_API_KEY`, useful for LeMat-Synth's
   OCR path. Both are control-plane only (S5.1: "No API keys in job scripts.
   Ever."); `.env` is now gitignored, and was not.
   M4 is still gated behind M1 by S7's milestone ordering.
3. **Uncited numbers.** Two kinds, and the second is the dangerous one:
   - `sensitivity/controls.py` reference values are `None` — inert, and they
     stay that way until a citation exists. Until they are filled in, S5.8's
     "what it cannot catch" caveat stands: CPU-vs-GCD agreement says the
     kernels are right, not that MACE is, and S4.5 says never report a model
     error without them.
   - `validate/physics.py::_MIN_RECOMMENDED_CUTOFF_EV` (PBE 400 eV / PBE+U
     450 eV), `_MIN_KPOINT_DENSITY_INV_ANGSTROM` (0.2 Å⁻¹) and
     `score/metrics.py::TOLERANCE_BANDS_PCT` are **live placeholders**: they
     carry plausible numbers and change behaviour today. All three are marked
     TODO; none is cited. The cutoff table's *shape* is wrong too — the real
     minimum is per pseudopotential family, not per functional. Do not quote
     a `within_tolerance()` result as a finding.

### Real work that is not blocked

4. ~~**`resolve_from_database`** — the OPTIMADE/MP leg of M3.~~ **Built and
   live** against Materials Project and Alexandria; needs no API key (MP's
   OPTIMADE endpoint is open). Refuses on ambiguity, and the refusal is
   demonstrated on real data: Si in spacegroup 227 is *both* diamond silicon
   and a 34-atom clathrate, and without the paper's lattice constant it
   declines to choose. `NOTES/optimade-resolver.md`. What is still open is
   M3's step 4 — evaluating it against the gold set, which needs M1.
5. **`resolve/references.py::resolve_chased_fields`** — detection is built and
   tested; *resolving* a deferral means extracting from the referenced paper,
   which is M4.
6. **`score/` end to end** — `attribute()` needs an extraction bound, which
   needs M4's gold-set numbers. Until then no number ships with a three-way
   attribution, and `report/quick.md` says so rather than reporting a bare
   deviation.
7. **Correct PLAN.md S5.8's fallback list.** It names fairchem v2 as "the
   cleanest pure-torch install" and the natural second potential. Measured, it
   is the *worst* candidate on a ROCm base: it conflicts with `mace-torch` at
   the resolver level and alone pins `torch==2.13.0` plus the whole
   `nvidia-cu13` stack. matgl is the right second candidate.
   `NOTES/rocm-compat.md`.
8. **Bin tasks by resource profile** (S5.2) — do not build before M5, and
   measure the model-load-vs-physics crossover first; at 8 atoms, loading MACE
   is ~97% of the cost (`NOTES/gcd-timing.md`).

## Where to look for more context

- `PLAN.md` — the full design, milestones, and the standing rules in S8.
- `NOTES/*.md` — one file per decision. `lumi-environment.md`,
  `rocm-compat.md`, `gcd-timing.md` and `compute-plane-network.md` carry the
  M0 evidence; `prior-art-atomisticskills.md` records what was worth taking
  from the closest public equivalent.
- `README.md` — install, the two flow diagrams, and implemented-vs-stubbed.
- `tests/` — 141 control-plane tests, 148 inside the image. Run both before
  and after any change.
