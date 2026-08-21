# litbench — what is done, and what is not

Snapshot: 2026-08-21 (updated), LUMI `project_462001520`.
Design: [PLAN.md](PLAN.md). Working rules: [CLAUDE.md](CLAUDE.md). Decisions: [NOTES/](NOTES/).

Section numbers below (§4.1, §5.2 …) refer to PLAN.md.

---

## One-paragraph summary

The **run half is built and measured on real hardware**: a paper-derived spec
compiles to a locked protocol, fans out into a sweep, runs batched on an
MI250X GCD inside a ROCm container with full provenance, and comes back scored
with a measured protocol bound. It has been driven end to end against a real
published paper and produced a verdicted deviation.

The **extraction half does not exist**. All four agents are interface-only.
Every number produced so far came from a human reading a source, not a model.
That is the honest boundary: litbench today is a benchmark *executor* with a
human extractor, not yet a paper→benchmark agent.

---

## Milestone board

| Milestone | State | Note |
|---|---|---|
| **M0** — survey, container, ROCm gate, HPC spine | **passes** | measured on LUMI, evidence in `NOTES/` |
| **M0.5** — vertical slice, L0 | **closed** | exemplary *and* ordinary paper, both run end to end |
| **M1** — 40-paper gold set | **1 of 40** | pilot scale; annotation is human by construction |
| **M2** — schema + validators | **mostly done** | see caveat below |
| **M3** — structure resolver | **mostly done** | local + OPTIMADE built and live; gold-set evaluation blocked on M1 |
| **M4** — four extraction agents | **1 of 4 live** | agent 1 extracts PDF→spec with verified evidence spans; 0% fabrication on its first scored run |
| **M5** — end to end on 40 papers | **not started** | needs M1+M4 |
| **M6** — 300–500 papers + reproducibility number | **not started** | the actual deliverable |

---

## DONE — built, tested, and exercised on hardware

### M0-A — container and packaging
- ROCm image built by layering `env/litbench-rocm.txt` into the LAIF base
  image's own `/opt/venv` (`singularity build` + PRoot; LUMI has no fakeroot).
- Image `lumi-multitorch-torch-…+5117956050b97387`, 12.98 GB, **4 files** on
  `/project` against the 100k-file quota.
- **cotainr rejected, with the reason recorded**: a conda layer beside the
  base image resolves `torch` from PyPI — a **CUDA** wheel — on a ROCm
  machine. `NOTES/lumi-environment.md`.

### M0-B — the §5.8 ROCm correctness gate
- MACE `mace-mp-0`, CPU vs one MI250X GCD, float64, 3 seeded-rattle structures:
  **ΔE ≤ 8.9e-16 eV/atom, ΔF ≤ 2.1e-15 eV/Å** against tolerances 1e-4 / 1e-3.
- Gate verdict is written back into the potential registry, and
  `compile/to_ase.py` refuses to run a potential that has not passed.
- Infrastructure failure (no GCD, missing weights, bad checksum) leaves the
  potential `UNTESTED`, never `UNSUPPORTED_ON_ROCM` — only a real physics
  disagreement can condemn a potential.
- Recorded in PLAN.md §5.8.1 and `NOTES/rocm-compat.md`.

### M0-C — the HPC spine
- 4-task `small-g` array + `afterok` collect job, both COMPLETED.
- **Offline discipline enforced and self-tested** on the compute plane: proxies
  unset, `HF_HUB_OFFLINE=1`, task refuses to start if the environment is wrong.
- **`standard-g` guardrail demonstrated**: litbench refuses to emit a
  single-GCD `standard-g` script; `sbatch --test-only` confirms Slurm would
  have allocated 112 processors for it. The guardrail is the only thing
  stopping that waste.
- **Timing measured**: first point in a batch **18.4 s** (model load), each
  subsequent point **0.4 s** — a ~35× marginal speedup, which is the measured
  case for §5.2's batching. `NOTES/gcd-timing.md`.
- **Measured and recorded**: LUMI compute nodes *can* reach the internet
  (TCP to 1.1.1.1:443 from `nid005036` with all proxies unset). The offline
  rule is enforced by our own discipline, not by the network.
  `NOTES/compute-plane-network.md`.

### M0.5 first half — a real paper, run end to end
Bosoni et al. (*Nat. Rev. Phys.* **6**, 45–58, 2024), Si diamond, EOS, against
the study's all-electron average:

| observable | reference | MACE mace-mp-0 | deviation | protocol bound | verdict |
|---|---:|---:|---:|---:|---|
| V₀ (Å³/atom) | 20.4575 | 20.2969 | −0.78% | ±0.00% | informative |
| B₀ (GPa) | 88.5113 | 74.5655 | −15.76% | ±0.07% | informative |
| B₁ | 4.3118 | 5.3313 | +23.64% | ±0.31% | informative |

Every field of `specs/bosoni2024-si-diamond.yaml` is cited to a source.
`NOTES/m05-vertical-slice.md`.

Two things this produced that could not have come from anywhere else:
- **The paper's protocol was recovered from its data, not its prose** — 7
  points, ±6% volume, Birch–Murnaghan. Neither the abstract nor the repo README
  states it. A small live instance of what M6 measures at scale.
- **The schema caught an arithmetic error of mine.** A draft lattice constant
  of 3.446 Å (from `V_primitive^(1/3)` instead of `(4·V)^(1/3)` = 5.470 Å)
  looks entirely plausible. It was caught because V₀'s canonical unit is
  per-atom and the structure is generated independently — two paths to the same
  number that disagreed.

### The control plane, module by module
- **`schema/`** — `BenchmarkSpec` with no bare-float fields; every field carries
  `value · unit · SourceTag · evidence · confidence`. `LatticeInput` separates
  the *input* cell from *reported* observables.
- **`validate/units.py`** — every unit parses under `pint` and converts to the
  canonical table (incl. a defined `atom` unit for per-atom quantities).
- **`validate/physics.py`** — deterministic, never an LLM: k-point density in
  Å⁻¹, U-vs-functional contradiction, formation-energy sign convention,
  spacegroup ↔ lattice consistency, canonical-unit convertibility.
- **`resolve/structure.py` + `resolve/optimade.py`** — CIF-in-SI, prototype
  generation, explicit database id, and a live OPTIMADE query against
  Materials Project and Alexandria. **Refuses on ambiguity** rather than
  picking one, and the refusal is demonstrated on real data: Si in spacegroup
  227 is both diamond silicon and a 34-atom clathrate.
- **`resolve/references.py`** — deferral detection ("same settings as Ref. [17]")
  built and tested, including a sentence splitter that survives "Ref." itself.
- **`compile/protocol.py`** — the §4.1 protocol lock: every parameter tagged
  `paper | litbench_default | sweep`, for EOS, elastic *and* phonon.
- **`compile/runner.py`** — matcalc wrapper with `checked_kwargs`, which refuses
  to call a matcalc class with a keyword it does not have.
- **`sensitivity/sweep.py`** — OFAT by default, exhaustive grid on request.
  OFAT gives 9 EOS points; at 18.4 s + 0.4 s that is ~4.8 GCD-hours at corpus
  scale versus ~77 for the full grid.
- **`execute/`** — content-hashed manifest, batched task runner, idempotent
  submit (§5.4), §5.5 provenance (git SHA · image id · weights sha256 · params
  actually used · node · wall time), state classification, collect.
- **`score/`** — per-observable deviation with the measured protocol bound and
  an `informative | uninformative | indeterminate` verdict.

### Human-in-the-loop gates (§6)
- **`litbench pick`** — lists specs, gate-passed potentials and observables,
  **prices the run in GCD-minutes before asking**, then asks.
- **`litbench review`** — the §6.2 gate: shows *only* the `missing`/`inferred_*`
  fields (a `stated` field needs no human), runs the physics validators, and
  says whether the spec can be approved. A spec with an unresolved `<VERIFY>`
  fails to even load. **`--approve` records the approval** — who, when, and
  the code SHA — writing through the YAML so the file's comments and citations
  survive, and refusing to stamp over an ERROR-severity validator issue.
- `pick` and `bench-quick` refuse rather than hang when there is no terminal
  (see the note at the bottom of this file).

### The OPTIMADE resolver (M3 steps 1–3)
Live against Materials Project and Alexandria; no API key needed. The rule is
deliberately unforgiving because §7 M3 measures **wrong-answer rate, not
accuracy**: recompute every candidate's spacegroup locally, group them, check
each group agrees about the *number* being benchmarked, and refuse unless
exactly one candidate survives — nothing is ranked and taken as top-1, because
ranking answers every query. Failed and truncated providers are reported and
travel into provenance, because fewer candidates is how an ambiguous query
becomes a confident wrong answer. `NOTES/optimade-resolver.md`.

### Operator ergonomics
- `make doctor` / `litbench doctor` — checks what actually breaks on a fresh
  LUMI account (`sqlite3` present, image exists and its id matches the site
  YAML, weights fetched, checksums match, gate status passed). **Each failure
  prints the command that fixes it.**
- `make bench-quick` — one command, a few minutes, real scored numbers.
- `make test` (166 passed, 1 skipped), `make test-compute` (181 passed, inside
  the image, CPU only, no allocation), and `make test-network` (the OPTIMADE
  resolver against the live databases — kept out of `make test` because a
  provider outage is not a litbench regression, and a suite that goes red for
  someone else's downtime stops being read).
- Two Mermaid diagrams in [README.md](README.md): the four-agent extraction
  contract, and the run pipeline with the control/compute plane boundary drawn
  heavily, because "which side of that line is this code on" is the question.

### Defects found and fixed (kept here because they are the argument for the tests)
| # | Defect | Why it mattered |
|---|---|---|
| 1 | Elastic constants **160.2× too small while labelled GPa** | would have been reported as ~99.4% *model* error |
| 2 | Array index vs potential mismatch | second potential silently never ran; `afterok` collect fired on a table missing it |
| 3 | Phonon `displacement_distance` was fabricated | matcalc's knob is `atom_disp`; provenance recorded a displacement never applied |
| 4 | `translate_sites` broadcast bug | rattle applied the whole (N,3) array to every site |
| 5 | Checksum silently skipped for directory-shaped weights | provenance still attested `weights_sha256` |
| 6 | Gate infra failure recorded as `UNSUPPORTED_ON_ROCM` | would have permanently excluded a working potential |
| 7 | Elastic/phonon had no defaults in the lock | those specs reported "fully specified" while we chose the strain and supercell |
| 8 | `/users` symlink vs `/pfs/lustrep4` bind mismatch | task could not see its own structure file |
| 9 | `.env` holding `MISTRAL_API_KEY` was **not** gitignored | credential leak |
| 10 | EOS scan symmetric in linear strain, not volume | never matched a stated ±6% window; 0.28% on B₁ |
| 11 | `StructureMatcher` defaults to `scale=True` | diamond Si at 5.43 Å and 6.00 Å are "the same structure" — a wrong-answer generator when the lattice constant *is* the observable |
| 12 | Matched group ≠ agreement on the number | default tolerances group cells 0.7% apart; 0.7% in V₀ is the size of the deviation being measured |
| 13 | A hardcoded OPTIMADE filter silently excluded a live provider | Alexandria 400s on `chemical_formula_reduced`; fewer candidates is how ambiguity becomes false confidence |

Defects 1, 3 and 7 were found by a two-second test against ASE's EMT
calculator, after surviving a container build, a passing ROCm gate and a real
GPU run. That is why `make test-compute` exists. Defect 11 was found the same
way — a test with a fake OPTIMADE provider serving diamond Si at two different
lattice constants, which the resolver cheerfully collapsed into one answer.
None of these four were found by reading the code, including by the person who
wrote it.

---

## NOT DONE

### Blocked on things that cannot be invented
1. **`gold/` is empty (M1).** 40 papers, open access, crystalline inorganic,
   PBE/PBE+U, ≥4 journals, 10-year span — selected and hand-annotated by a
   human. `gold/CRITERIA.md` holds the criteria so the sample cannot be quietly
   cherry-picked toward easy cases. **This blocks M4, M5 and M6.**
2. ~~**LeMat-Synth never cloned.**~~ **Read.** Answer: neither fork nor
   depend — take its LLM registry pattern and its two-phase cache, leave the
   pipeline (its `{material: metric}` key cannot hold two methods for one
   material, and it pins a second torch). `NOTES/lemat-integration.md`.
3. ~~**An LLM token.**~~ **Obtained and working.** 22 models on Aitta.
4. ~~**Whether Aitta serves a vision model.**~~ **Yes, and tested end to end:**
   `Qwen/Qwen3.6-27B` read V₀, E_min and the marker count off a synthetic E(V)
   curve exactly right, in 26 s. Agent ② is viable.
   `NOTES/llm-inference.md` carries the operational traps — cold starts that
   exceed the gateway timeout, and thinking mode silently returning an empty
   string.
5. **Positive-control reference values** (`sensitivity/controls.py`).
   Deliberately `None` until citable — §8 forbids inventing them. Until they
   exist, the ROCm gate's caveat stands: CPU-vs-GCD agreement proves the
   kernels are right, **not that MACE is**. §4.5 is blunt about the
   consequence: "never report a model error without them."

6. **Three uncalibrated constants that are *live*, not `None`.** Unlike the
   controls above, these carry plausible placeholder numbers and actively
   change behaviour today. Each is marked TODO in the source; none is cited:
   - `validate/physics.py::_MIN_RECOMMENDED_CUTOFF_EV` — `{PBE: 400 eV,
     PBE+U: 450 eV}`. Fires a WARNING (not an ERROR, so it cannot block
     approval), but a warning against an invented threshold is still noise
     presented as signal. The real table is per pseudopotential family, not
     per functional, so the *shape* is wrong as well as the values.
   - `validate/physics.py::_MIN_KPOINT_DENSITY_INV_ANGSTROM` — `0.2 Å⁻¹`.
     Same status.
   - `score/metrics.py::TOLERANCE_BANDS_PCT` — the per-observable pass/fail
     bands (V₀ 2%, B₀ 5%, B₁ 10%, formation energy 15%…). §9 says these
     should be *derived* from the spread across independent DFT studies of the
     same system, which is why `gold/CRITERIA.md` requires deliberately
     duplicated systems in the sample. Until then they are guesses, and
     `within_tolerance()` is a guess wearing a boolean.

### Not blocked — real work, just not done
7. **M0.5's last box: the ordinary paper.** The same trace, unmodified, on a
   second and *deliberately ordinary* paper of the same observable class.
   Bosoni was chosen because it is exemplary — no figure to read, no ambiguous
   prose, no reference to chase, no structure to disambiguate; the "extraction"
   was a human reading JSON. §10 is explicit that **only the last box licenses
   any claim about the literature.** M0.5 is therefore *not* closed.
8. **M3's step 4: evaluating the resolver against the gold set.** The resolver
   is built and live; the three numbers §7 M3 actually asks for — top-1
   accuracy, refusal rate, and wrong-answer rate — need M1's recorded
   resolution paths to measure against. The mechanism exists; the measurement
   of it does not.
9. **`resolve/references.py::resolve_chased_fields`** — detection is built and
   tested; *resolving* a deferral means extracting from the referenced paper,
   which is M4 work. Deliberately raises rather than returning a plausible
   value.
10. **`score/attribute.py` end to end** — the §4.6 three-way split needs an
   extraction bound, which needs M1's gold set. Today the report says
   `indeterminate` rather than substituting a number.
11. **Bin tasks by resource profile (§5.2)** — not before M5. At 8 atoms,
    loading MACE is ~97% of the cost, so the model-load-vs-physics crossover
    has to be measured first.
12. **A second potential.** matgl is installed and available and is the right
    next candidate. PLAN.md §5.8 named fairchem v2 "the cleanest pure-torch
    install"; measured, it is the **worst** on a ROCm base — it conflicts with
    `mace-torch` at the resolver level and alone pins `torch==2.13.0` plus the
    whole `nvidia-cu13` stack. Corrected in `NOTES/rocm-compat.md`.

### Interface-only (deliberately — a stub that makes a real call is worse than no stub)
`agents/vlm_extractor/`, `agents/critic/`, `agents/localizer/`. Each satisfies
a Protocol contract in `extract/`/`validate/` and raises
`NotImplementedError`. **`agents/text_extractor/` is now real** — it is the
worked example the other three should copy. Nothing outside `agents/` imports past the
contract, so M4 can iterate on prompts without moving pipeline code (§4.7.1).

---

## Two traps to keep in view

- **`specs/example-si-diamond.yaml` carries placeholder reference values.** It
  is a *shape* example. It must never be quoted as a result.
  `specs/bosoni2024-si-diamond.yaml` is the real one.
- **No number here is a model-quality claim.** §4.6 wants three bounded parts
  and only two exist. The MACE B₀ deviation of −15.74% is `informative` —
  meaning our own protocol choices cannot explain it — but whether it is model
  error or extraction error is `indeterminate` until M1 exists.

---

## Appendix: what the `litbench pick` fix actually was

`litbench pick` is the human gate: it prints the specs, the potentials, and the
GCD-cost, then asks *"proceed with this selection?"* and waits for you to type
y or n.

That is fine at a terminal. But `make bench-quick` runs it from a Makefile, and
it can equally run from a Slurm job, a cron entry, or a pipe — contexts where
**stdin is not a terminal and no human is watching**. The old code asked the
question anyway. With no keyboard attached, `typer.confirm` blocks on a read
that will never return: the command hangs forever, and whatever launched it
hangs with it. In a Slurm job that means burning the walltime doing nothing.

The point is not just that hanging is annoying. A confirmation prompt that
nobody can answer **is not a safety gate** — it is a gate that has silently
stopped working. It provides no approval and no refusal, only a stall.

So it now checks `sys.stdin.isatty()` first, and if there is no terminal it
refuses immediately with exit code 2 and says which flag to use:

> refusing to proceed: this is a human-in-the-loop gate (PLAN.md §6) and stdin
> is not a terminal, so nobody can answer. Re-run interactively, or pass
> `--yes` to record that the selection was approved out of band.

Three properties, in order of importance:

1. **It fails fast and loudly** instead of hanging.
2. **Exit 2 is distinct** from exit 1 (a human said no) and exit 0 (approved).
   A caller can tell "declined" from "could not ask" — which is exactly the
   distinction that was lost when it hung.
3. **`--yes` is the honest escape hatch.** It does not skip the gate; it
   *records that the approval happened somewhere else*, which is a defensible
   thing to write into provenance in a way that "the prompt timed out" is not.

`litbench bench-quick` has the same guard on its spend confirmation, for the
same reason — that one gates a real allocation.
