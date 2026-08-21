# M0.5: the vertical slice, run end to end

**Status: run. Partially accepted.** PLAN.md S7 M0.5 + S10, on LUMI
`project_462001520`, 2026-08-21.

## What was run

Bosoni et al., *Nat. Rev. Phys.* **6**, 45–58 (2024), arXiv:2305.17274 — the
DFT-verification study — Si in the diamond prototype, equation of state,
against the study's **all-electron average** reference.

Level L0 (S6): a human supplied the target and every field of
`specs/bosoni2024-si-diamond.yaml` was read from a cited source. None of it
came from a model; the four agents in `agents/` do not exist yet. So this
milestone proves the *spine*, not the extractor.

## The result

Re-run 2026-08-21 with the volume-symmetric scan (see §2 below); these are
the current numbers, and `report/m05-volsym/quick.md` is the report.

| observable | reference (AE-average) | MACE mace-mp-0 | deviation | protocol bound | verdict |
|---|---:|---:|---:|---:|---|
| V₀ (Å³/atom) | 20.4575 | 20.2969 | −0.78% | ±0.00% | informative |
| B₀ (GPa) | 88.5113 | 74.5655 | −15.76% | ±0.07% | informative |
| B₁ | 4.3118 | 5.3313 | +23.64% | ±0.31% | informative |

The first run (linear-strain scan, `report/m05/quick.md`) gave −0.79% /
−15.74% / +23.89% against bounds ±0.00% / ±0.07% / ±0.17%. Kept rather than
overwritten: the difference between the two runs *is* the measurement in §2.

All three deviations clear S4.4's protocol bound by two orders of magnitude,
so our own unstated protocol choices cannot account for them. Provenance on every row.

**Do not read a model-quality claim off this.** S4.6 wants three bounded
parts and only two exist: the protocol bound is measured, the extraction bound
needs M4's gold set and does not exist, so the model/extraction split is
`indeterminate`. What can be said is narrower and still useful: *the deviation
is not a protocol artefact.*

And S8's own warning applies with full force — "A pilot result is not a corpus
result. M0.5 uses an exemplary paper on purpose. Never quote a number from it
as evidence about the literature."

## What M0.5 actually established

### 1. PLAN.md S10's protocol hypothesis was right — and now it is checked

S10 flagged it explicitly as a hypothesis, not an assumption:

> "the 2016 Delta-protocol lineage used 7 points spanning +/-6% with a
> Birch-Murnaghan fit. Confirm against this paper's SI before using."

**Confirmed, from the raw data rather than the prose.** The published per-code
results (`results-unaries-verification-PBE-v1-wien2k-dk_0.06.json`) give
`eos_data["Si-X/Diamond"]` as exactly 7 volumes at ratios
`[0.9401, 0.9602, 0.9802, 1.0002, 1.0202, 1.0402, 1.0602]` of V₀ — ±6% in
volume, 2% steps — and the fitted parameters live under `BM_fit_data`.

Worth noting *how* it was confirmed: the paper's abstract does not state the
protocol, and neither does the repository README. The machine-readable data
did. That is a small, concrete instance of the thing M6 is meant to measure at
scale — the method was recoverable, but not from the prose.

### 2. A real protocol mismatch — found, quantified, then fixed and re-measured

The reference scan is symmetric in **volume** (±6%). Ours was symmetric in
**linear strain**, because that is what `matcalc.EOSCalc` takes — giving
+6.00% / −5.77%. S4.1 lists the volume range as a setting that must be
matched, so this was a genuine failure to match it.

**Fixed on 2026-08-21.** `compile/runner.py` now drives the E(V) scan itself
(`energy_volume_curve`) at volumes it chooses, so `eos_scan_symmetry="volume"`
— the default, and what a paper means by "±6%" — hits the stated window
exactly. `eos_scan_symmetry="linear_strain"` reproduces `EOSCalc`'s asymmetric
window, because reproducing a matcalc-based or ASE-based paper means
reproducing its asymmetry too; silently "fixing" someone else's protocol is
the same class of error as failing to match it.

Verified on the GPU, from the run's own diagnostics:

```
volume         requested +6.000%/-6.000%   achieved +6.000%/-6.000%   B0=74.5532  B1=5.3250
linear_strain  requested +6.000%/-5.769%   achieved +6.000%/-5.769%   B0=74.5643  B1=5.3397
```

So the defect's actual size, **measured directly rather than inferred**:

| observable | volume-symmetric | linear-strain | difference |
|---|---:|---:|---:|
| V₀ | 20.2969 | 20.2968 | 0.0005% |
| B₀ | 74.5532 | 74.5643 | **0.015%** |
| B₁ | 5.3250 | 5.3397 | **0.28%** |

The earlier estimate — "far below 0.01% on B₀", inferred from the
`volume_range_pct` sensitivity — was the right order for B₀ and **understated
B₁ by more than an order of magnitude**. That is the difference between
bounding an error through a proxy and measuring it: B₁ is a *shape* parameter
of the E(V) curve, and an asymmetric window is a shape perturbation, so it is
exactly the observable a `volume_range_pct` proxy would miss. Worth
remembering the next time a protocol defect looks safe to bound indirectly.

`eos_scan_symmetry` is now a locked protocol param and a sweep axis, so when
a paper does not state which it meant, the choice is admitted and its cost
lands in S4.4's protocol bound. That is visible in the re-run: B₁'s bound
widened from ±0.17% to ±0.31% purely because litbench stopped pretending it
had not made a choice. Admitting a choice widens the bound — that is the
system working.

The verdicts do not change. All three deviations still clear the bound by two
orders of magnitude.

### 3. A per-cell/per-atom error the schema caught

The first draft of the spec derived the cubic lattice constant as
`V_primitive^(1/3)` = 3.446 Å. The correct value is
`(4 × V_primitive)^(1/3)` = 5.470 Å — the fcc primitive cell is a quarter of
the conventional cubic cell. 3.446 Å is a perfectly plausible-looking lattice
constant, and nothing about it is obviously wrong.

It was caught by cross-checking against the CIF `litbench resolve` generates
from V₀ alone (5.46991605 Å). Two design choices made that check possible:
V₀'s canonical unit is per-atom, so the primitive and conventional cells are
directly comparable; and the structure is generated from the observable rather
than from the stated lattice constant, so the two are independent paths to the
same number. This is S8's eV/atom-vs-eV/f.u. trap in volume form, and it is
the second time in this project that per-atom bookkeeping caught something.

## Against M0.5's acceptance criteria (S10)

- [x] Zero `<VERIFY>` remain; every one resolved from the paper's published
      record, and the resolution logged in the spec's `evidence` fields
- [x] The extracted spec cross-checked against the machine-readable record —
      it *is* that record, field by field
- [x] A real Slurm job ran on LUMI from the container with the S5.1 offline
      discipline enforced and self-tested
- [x] Re-running is a no-op (idempotence works — verified across two
      different run directories, since the content hash is over the spec and
      protocol, not the path)
- [~] The report carries full provenance and **two** of three attribution
      legs. The extraction bound needs M4.
- [x] **The same trace, unmodified, on a second and deliberately ordinary
      paper.** Done 2026-08-21 — Ekuma et al., SrTiO3 (arXiv:1203.4892). See
      below.

So: the spine is proven end to end on both papers. **M0.5 is closed.**

## The caveat that matters most

This paper was chosen *because* it is exemplary — a verification study whose
methods section is specified far above the norm, with its data separately
published in machine-readable form. Every difficulty M4 exists to handle was
absent here by construction: no figure to read, no ambiguous prose, no
reference to chase, no structure to disambiguate. The extraction was a human
reading a JSON file.

What M0.5 measures is whether our machinery works. It says nothing whatever
about whether the literature is reproducible.


---

# Part 2: the ordinary paper

Ekuma et al., *First principle electronic, structural, elastic, and optical
properties of strontium titanate*, arXiv:1203.4892. Annotation and evidence:
`gold/papers/ekuma2012-srtio3.md`. Spec: `specs/ekuma2012-srtio3.yaml`.
Report: `report/m05-ordinary/quick.md`. Run: job 21426781 on `small-g`, 42 s.

**Selected before being read**, by an unfiltered relevance search of
`cond-mat.mtrl-sci` for "bulk modulus" + "lattice constant". That ordering
matters: picking the paper first and judging it second is the only way the
sample is not curated toward whatever litbench happens to handle.

## The headline

| observable | reference | MACE mace-mp-0 | deviation | protocol bound | verdict |
|---|---:|---:|---:|---:|---|
| B₀ (GPa) | 183.0 | 171.78 | −6.13% | ±0.22% | informative |
| lattice_a (Å) | 3.92 | — | — | — | **not compared** |

And the label that governs all of it:

> **`functional_out_of_distribution`.** The paper used PW91. `mace-mp-0` is
> trained on MPtrj at PBE/PBE+U settings. That number above exists only
> because `--allow-functional-mismatch` was passed; by default litbench
> refuses to compile the pairing at all.

## What the ordinary paper taught, and the exemplary one could not

### 1. `Outcome` existed since M2 and nothing set it

`schema/spec.py` has carried `resolved | underspecified | out_of_scope |
functional_out_of_distribution` since M2 — S7 M5's headline table — and **no
code assigned it**. litbench would have compared a PW91 paper against a
PBE-trained potential and handed the difference to S4.6 as model error.

PW91 and PBE give *similar* lattice constants for many solids. A −6% bulk
modulus deviation is entirely plausible as a model error. Nothing downstream
would have caught it. `score/outcome.py` now makes the call and `compile`
refuses on it.

Bosoni could not have found this: it is a PBE paper, so the check it was
missing would have passed.

### 2. "GGA" is not a functional, and the abstract is where the trap is

The abstract says *"a generalized gradient approximation (GGA) potential"*.
The attribution — *"the GGA potential given by Perdew and Wang 1992"* —
appears once, in section II, as a prose citation rather than a named
functional. An extractor reading the abstract would tag this PBE by
convention and be wrong.

So `functional_family("GGA")` returns `functional_unknown`, and a spec whose
functional does not resolve is `underspecified` rather than assumed. PW91,
PBEsol, revPBE and BLYP are all GGAs with different equilibrium volumes.

### 3. A potential's training functional is a *set*

The first version of the classifier took the most specific match and
disqualified Bosoni — a PBE paper litbench had already scored successfully on
hardware. MPtrj is plain PBE for most compounds and PBE+U for the
transition-metal oxides MP applies a U to; collapsing that to one family is
wrong, not simplified. Caught only because a known-good result went red.

### 4. The report was silently dropping a reference

The paper reports **two** observables. The EOS workflow emits V₀/B₀/B₁, so
`lattice_a` — stated, with an evidence span — vanished from the report
entirely. A reader would have concluded the paper reported one number.

Now listed under "Reported by the paper, not compared here". Deliberately
*listed*, not converted: `a = (5·V₀)^(1/3)` is right for this cubic 5-atom
cell and wrong for a hexagonal one, and that is the quiet default S8 forbids.

### 5. A validator was punishing honesty

`hubbard_u` tagged `not_applicable` — the annotator asserting "this paper used
no +U" — tripped the U-vs-functional contradiction check, which tested the
*tag* rather than the *value*. The only way to write the spec was to downgrade
a confident `not_applicable` to `missing`, i.e. to record less than the paper
actually said. Fixed to trigger on a U value.

### 6. Underspecification is measurable, and it is larger

| | Bosoni (exemplary) | Ekuma (ordinary) |
|---|---:|---:|
| sweep axes litbench had to choose | 4 | **9** |
| protocol bound on B₀ | ±0.07% | **±0.22%** |
| protocol bound on B₁ | ±0.31% | **±2.25%** |
| fields `stated` / `missing` | — | 7 / 6 |

The ordinary paper states less, so litbench chooses more, so the bound is
wider. That is the mechanism M6 measures at scale, working, on a sample of
two. **A sample of two is not a distribution and must never be quoted as one.**

## What is still not established

- **Nothing here validates the extractor**, because there is no extractor. A
  human read the paper. What is validated is that the *schema and the
  pipeline* survive an ordinary paper — including by refusing it.
- **The gold set is one paper.** Pilot scale, deliberately. `gold/CRITERIA.md`
  still describes the 40-paper sample M1 needs.
- **The most important number this paper produced is a refusal**, and refusals
  are the output S7 M6 is built to count. That is the point, but it also means
  M0.5 closes without a second scorable comparison.
