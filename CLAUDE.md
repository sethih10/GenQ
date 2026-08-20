# litbench — instructions for Claude Code

Read this before doing anything else in this repo. Full design is
[PLAN.md](PLAN.md) (the source of truth for *why*); this file is the living
"what's done, what's next" checklist so a fresh session doesn't have to
re-derive it from git history or conversation logs. **Keep this file
updated as you complete things** — edit the checklist below, don't just
leave it stale.

## Where am I running?

```bash
hostname
```

- Hostname contains `lumi` → you're on LUMI. The §"LUMI tasks" section below
  is unblocked; go there first, in order.
- Anything else (Triton, a laptop, CI) → you're on the control plane only.
  LUMI tasks are not runnable from here — do not attempt to SSH into LUMI or
  fake ROCm results. Work the "control-plane gaps" section instead.

Confirm which before doing anything: `NOTES/single-site.md` explains why
LUMI is the *only* compute site (no `site/triton.yaml` exists on purpose).

## Non-negotiable rules (PLAN.md S8 — read the full list there)

- **Never fabricate a number.** Not a gold-set paper, not a positive-control
  reference value, not a tolerance band, not a ROCm compat-matrix result. A
  `None`/TODO placeholder is honest; a plausible-looking guess defeats the
  entire project (S8: "never default silently"). If you don't have a real
  cited value, leave it as a TODO and say so.
- **MACE is the one required potential** on ROCm (S5.8). Everything else is
  opportunistic — attempt, record the outcome either way in
  `NOTES/rocm-compat.md`, move on. Don't let a failing secondary potential
  block anything.
- **Never `pip install` into a running container.** Missing package → edit
  `env/litbench-rocm.yml`, rebuild via `bootstrap/lumi.sh`, record the new
  image identifier. (S5.7)
- **Single-GCD tasks go to `small-g`, never `standard-g`.**
  `execute/jobgen.py`'s `PartitionGuardrailError` already enforces this —
  don't pass `allow_full_node=True` to work around it without a real ≥8-GCD
  batch justifying it.
- **The compute plane has no network, by our own discipline** (S5.1), even
  though LUMI compute nodes technically can reach it. Every job script must
  unset the proxy vars and set `HF_HUB_OFFLINE=1`/`TRANSFORMERS_OFFLINE=1`.
- **Ask before spending a real GPU allocation.** Generating and inspecting
  an sbatch script is free; running `make check-site` or submitting a sweep
  spends the project's LUMI hours. M0-B/M0-C below are expected and fine to
  run, but confirm before anything bigger (a real sweep, M5/M6 scale).
- **Commit the decision log.** One file per major choice in `NOTES/`,
  already the convention here — follow it, don't invent a different format.
- This repo is not a git repo yet (`git status` fails). Don't `git init` or
  commit without being asked — someone may want to review the tree first.

## LUMI tasks (only if `hostname` says you're on LUMI)

Do these **in order**; each is a hard gate for the next (PLAN.md S7 M0 step
5). Record every outcome in the relevant `NOTES/*.md` file as you go — they
already exist as templates with a "Status: not yet started" line to replace.

### M0-A — build the environment
1. Fill in `site/lumi.yaml`'s `account` and the three `/project`/`/scratch`
   paths with your real `project_465XXXXXX` ID (`lumi-workspaces` shows it).
2. Pick and pin a LAIF base image tag (`ls /appl/local/laifs/containers/` or
   check `docs.lumi-supercomputer.eu`'s LAIF page) — "latest" is not
   reproducible, per `bootstrap/lumi.sh`'s comment.
3. `export LITBENCH_PROJECT_ROOT=... LITBENCH_LAIF_BASE_IMAGE=...` and run
   `make site-lumi` (`bootstrap/lumi.sh`).
4. Check `/project` file count via `lumi-workspaces` — must be in the
   thousands, not hundreds of thousands (PLAN.md S5.6's 100k limit). If it
   isn't, something is wrong with the packaging, stop and investigate before
   continuing.
5. Write the real content of `NOTES/lumi-environment.md`: base image tag,
   resulting image identifier, the cotainr-vs-Tykky decision (default:
   cotainr, per PLAN.md S5.7, unless you hit a real reason to switch).

### M0-B — the ROCm gate (the step the project is staked on)
1. **First, `execute/task.py` needs to exist** — it doesn't yet (see
   "control-plane gaps" below). This file is what actually loads a
   calculator and runs an evaluation; `bootstrap/check_site.py`'s
   `compare`/`run_gate` functions are already written and unit-tested
   against synthetic data, but `main()` needs a real calculator to drive —
   build that first if it isn't done by the time you get here.
2. `make fetch-weights` for MACE (mace-mp-0), checksummed into the
   potentials registry (`potentials/fetch.py`).
3. Run the §5.8 two-leg check: LUMI CPU vs. one MI250X GCD on `dev-g`,
   **float64**, 3 structures, tolerances 1e-4 eV/atom / 1e-3 eV/Å
   (`bootstrap/check_site.py`'s `ENERGY_TOL_EV_PER_ATOM`/
   `FORCE_TOL_EV_PER_ANGSTROM`).
4. **If MACE fails:** stop, do not proceed to M0-C or M0.5. Work
   `PLAN.md` §5.8's fallback list in order (CPU-on-LUMI-C first). Do not
   quietly move production to a different site.
5. Attempt fairchem v2 next (cleanest install per §5.8's table), then matgl,
   then SevenNet/ORB/MatterSim if time allows — timeboxed, none of these
   block M0.
6. Fill in `NOTES/rocm-compat.md`'s table with real measured numbers, not
   placeholders.

### M0-C — the HPC spine
1. Confirm the offline self-test: a job that tries a network call must
   *fail* (PLAN.md S5.1) — write this test if it doesn't exist yet.
2. Submit a trivial 4-task `sbatch --array` on `small-g` with an `afterok`
   collect job (`execute/jobgen.py generate_sbatch` +
   `generate_collect_sbatch`, or `litbench jobgen`).
3. Confirm the `standard-g` guardrail actually refuses a real submission
   attempt, not just the unit test.
4. **Time one representative MACE calculation on one MI250X GCD.** This
   number is the input to redoing PLAN.md §9's sweep-cost estimate — a
   CUDA-derived number is not valid here (cuEquivariance is CUDA-only, and
   we have no CUDA leg on this site by design, see `NOTES/single-site.md`).
5. Update `site/lumi.yaml`'s `walltime_defaults` from what you actually
   measured.

Only after M0-A/B/C pass: M0.5 (the Bosoni et al. vertical slice, PLAN.md §7
M0.5) becomes unblocked.

## Control-plane gaps (any host — no LUMI access needed for these)

These are missing regardless of where you're running, and several block
M0-B above:

1. **`execute/task.py`** — does not exist. Needs to: load `manifest.json`,
   pick its task by `$SLURM_ARRAY_TASK_ID`, instantiate the ASE calculator
   from a `CalculatorConfig` (`compile/to_ase.py`), run the workflow
   (`compile/protocol.py`'s locked params), write `<hash>/provenance.json`
   (git SHA, spec hash, potential checksum, Slurm job ID/node, wall time —
   PLAN.md S5.5, currently written nowhere) and the result JSON. This is
   the single highest-priority gap — nothing runs without it.
2. **`compile/runner.py`** — listed in PLAN.md §3, never created. Thin
   wrapper over `matcalc`'s `BenchmarkSuite`/`ElasticityBenchmark`/
   `PhononBenchmark`. Needs `matcalc` actually installed and a smoke test
   against 3 known structures (PLAN.md §7 M0 step 4 — also not done).
3. **`resolve/references.py`** — listed in §3, never created ("chase 'same
   settings as ref [17]'" — following a paper's back-references when it
   says "same protocol as ref X").
4. **CLI gaps** — `resolve`, `compile`, `submit`, `collect` aren't wired as
   commands yet (only `extract`/`review`/`jobgen`/`score` exist); the
   underlying modules mostly work, they just aren't exposed.
5. **LeMat-Synth** — never cloned or read. This blocks all four agents in
   `agents/` and the M4 milestone entirely. See `NOTES/lemat-integration.md`
   for the exact questions to answer.
6. **`gold/` is empty** — `CRITERIA.md` has selection criteria, zero papers
   selected. M1 needs 40, real, individually justified — not generated.
7. **Spacegroup-consistency validator** (`validate/physics.py`) only
   range-checks 1–230. The real M2 check ("stated spacegroup consistent
   with stated lattice parameters") needs a schema decision first — the
   current `System` block doesn't have a place for *input* lattice
   constants separate from *observed* ones in `observables`. Decide that
   shape before implementing the check, don't bolt it on awkwardly.
8. **No test for `compile/to_ase.py`.**
9. **Not a git repo.** Ask before `git init`+first commit.

## Where to look for more context

- `PLAN.md` — the full design, milestones, and the standing rules in §8.
  This file assumes you've read it; don't duplicate it here.
- `NOTES/*.md` — one file per major decision already made, plus the
  templates above waiting for LUMI-side content.
- `README.md` — install instructions and current "implemented vs. stubbed"
  summary (keep that in sync with this file too).
- `tests/` — 77 passing tests as of this writing; run `uv run pytest -q`
  before and after any change to confirm you haven't broken something.
