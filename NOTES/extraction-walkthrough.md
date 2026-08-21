# What the paper said, what the model returned, what a human must check

One paper, field by field. Everything in the left column is **verbatim from
the PDF text layer** (mangled spacing and all — that is what PDF extraction
actually gives you). Everything in the middle column is **verbatim from the
model**.

**Paper:** Ekuma et al., *First principle electronic, structural, elastic, and
optical properties of strontium titanate*, arXiv:1203.4892. 11 pages.
**Model:** `Qwen/Qwen3.6-27B` on Aitta (CSC, LUMI-hosted). Two calls, ~7 min,
~15k tokens.
**Command:** `litbench extract papers/ekuma2012-srtio3.pdf --out specs/proposed.yaml`

---

## The system

| | |
|---|---|
| **Paper says** | "…ab-initio electronic, structur al, elastic, and optical properties of cubic SrTiO3 perovskite." *(abstract)* |
| **Model returned** | `formula: SrTiO3` |
| **Human check** | ✅ Correct. Nothing subtle here. |

| | |
|---|---|
| **Paper says** | "In the ground state, STO has the simple cubic (O 1 h - Pm¯ 3m) perovskite structure[55], with Sr atom sitting at the origin, Ti at the body center and three oxygen atoms at the three face centers [56]" *(§II)* |
| **Model returned** | `spacegroup: 221`, `source: stated`, evidence `"simple cubic (O 1 h - Pm¯ 3m) perovskite structure"` |
| **Human check** | ✅ Correct — Pm̄3m **is** space group 221. **The human annotator got this wrong** and recorded it as "inferred from convention, never stated". The annotator had read an HTML rendering where `Pm̄3m` was lost in markup; the model read the PDF. |

---

## The method

| | |
|---|---|
| **Paper says** | "In this work, we utilize the electronic structure package from the Ames Laboratory of the US Department of Energy (DOE), Ames, Iowa [71]." *(§II)* |
| **Model returned** | `code: "electronic structure package from the Ames Laboratory"`, `source: stated` |
| **Human check** | ✅ Correct. **The human annotator got this wrong too** — recorded `missing`, because they were scanning for names like VASP or Quantum ESPRESSO and read straight past a code described in a phrase. |

### The field that matters most

| | |
|---|---|
| **Paper's abstract says** | "Our non-relativistic calculations employed **a generalized gradient approximation (GGA) potential** and the linear combination of atomic orbita ls (LCAO) formalism." |
| **Paper's §II says** | "We employ the generalized gradient approximation (GGA) potential **given by Perdew and Wang [72]**." |
| **Model returned** | `functional: "generalized gradient approximation (GGA) potential given by Perdew and Wang"`, `source: stated` |
| **Human check** | ✅ **This is the result the whole demo rests on.** |

Why: "GGA" is a *family*, not a functional. PW91, PBE, PBEsol, revPBE and BLYP
are all GGAs and they give different equilibrium volumes. The paper names its
choice **once**, in one sentence, in the middle of §II, as a prose citation
rather than a named functional.

An extractor that read only the abstract would have seen "GGA", filled in
"PBE" because that is what GGA usually means in 2012, and been wrong. litbench
would then have compared this paper against MACE — which is trained on
PBE/PBE+U — and reported the functional difference as **model error**.

Instead the pipeline resolves "Perdew and Wang" → **PW91**, and refuses:

```
refusing to compile: ekuma2012-srtio3 x mace-mp-0 is functional_out_of_distribution.
  the paper used PW91 and the potential was trained on PBE+PBE+U.
  S4.3: comparing them 'measures the functional difference, not the model'
```

**The most valuable output of this extraction is a refusal.**

### Fields correctly reported absent

| | |
|---|---|
| **Paper says** | "…the linear combination of atomic orbita ls (LCAO) formalism" and "sets of even tempered Gaussian functions with exponents from 0.12 to 10 5" |
| **Model returned** | `cutoff: {source: not_applicable}` |
| **Human check** | ✅ Correct, and the distinction is load-bearing. The cutoff is not missing because the authors were careless — a Gaussian-basis calculation **has no plane-wave cutoff**. `not_applicable` ≠ `missing`, and folding the two together would overstate how underspecified the literature is. |

| | |
|---|---|
| **Paper says** | *(nothing)* |
| **Model returned** | `smearing: missing`, `all_electron: missing` |
| **Human check** | ✅ Correct. These stay `missing` and propagate to the report. **`missing` is the product, not a failure** — the project's headline deliverable is how often published work omits what you'd need to re-run it. |

### The field that broke the schema

| | |
|---|---|
| **Paper says** | "The Brillouin zone (BZ) integration for the charge density in the self consistent procedure is based on **56 special k points in the irreducible Brillouin zone (IBZ)**." *(§II)* |
| **Model returned** | the sentence above, `source: stated` |
| **Human check** | ⚠️ **The model is right and litbench cannot store it.** |

litbench's canonical unit for k-points is a **density in Å⁻¹**, deliberately:
a raw grid count means nothing without the cell size. A *count over the
irreducible zone* cannot be converted without knowing the reciprocal cell and
the symmetry reduction.

The first run **crashed** here. The fix was not to loosen the schema and not
to guess a density — it is a third outcome:

```
1 field(s) stated but not representable: the paper says them and the quote
checks out, but litbench's canonical units cannot hold the value. This is NOT
the same as `missing`, and the distinction is what the headline number measures.
```

---

## The results

| | |
|---|---|
| **Paper says** | "…our theoretical, indirect band gap of 3.24 eV, **at the experimental lattice constant of 3.91 ˚ A**, is in excellent agreement with experiment. **Our predicted, equilibrium lattice constant is 3.92 ˚ A**, with a corresponding indirect band gap of 3.21 eV and bulk modulus of 183 GPa." *(abstract)* |
| **Model returned** | `lattice_a: 3.92 angstrom`, evidence `"Our predicted, equilibrium lattice constant is 3.92 ˚ A"` |
| **Human check** | ✅ Correct, and **not the easy answer**. Two lattice constants sit in adjacent clauses: 3.91 Å is the *experimental input* the authors borrowed, 3.92 Å is what they *computed*. Only the second is a result to benchmark. Extracting 3.91 would have produced a spec that scored the model against an experimental number. |

| | |
|---|---|
| **Paper says** | "…and bulk modulus of 183 GPa." *(abstract)* |
| **Model returned** | `B0: 183 GPa`, `source: stated` |
| **Human check** | ✅ Correct. |

| | |
|---|---|
| **Paper says** | *(nothing)* |
| **Model returned** | `V0: missing`, `B1: missing` |
| **Human check** | ✅ Correct — the paper genuinely reports neither. |

### The one it missed

| | |
|---|---|
| **Paper says** | "In calculating the lattice constant, we utilize a least square ﬁt of our data to the **Murnaghan's equation of state** [75, 76]." *(§II)* |
| **Model returned** | `eos_fit_form: missing` |
| **Human check** | ❌ **Wrong — and it is our bug, not the model's.** |

The observables call is given the *front* of the paper, where results are
previewed. The fit form is stated in §II, outside that window. **The model
answered correctly about text it was never shown.**

This is the most instructive failure in the pipeline, because it is invisible
from the output: a fabricated `missing` with no error and no warning. It
matters here — Murnaghan and Birch–Murnaghan are different fits and move B₀ at
the percent level, so litbench would silently have used the wrong one.

**Rule: when an extraction looks under-informative, suspect the window before
the model.**

---

## Scorecard against the human annotation

```
n_fields 12 | correct 10 | missed 1 | wrong_value 0 | fabricated 0 | tag_differs 1
precision_on_stated  1.00      of what it claimed the paper states, how much did
recall_on_stated     0.86      of what the paper states, how much it found
fabrication_rate     0.00
```

**`fabricated = 0` is the number to lead with.** Precision and recall move with
prompt and window tuning. A fabrication is a wrong scientific claim with a
citation attached, and there were none — because every `stated` field must
quote a span that is verifiably a substring of the text we sent. A model can
invent a plausible value, a plausible unit and a plausible sentence; it cannot
make that sentence appear in the PDF.

**The human lost 2–0 on disputed fields.** Both human errors ran the same
direction — under-counting what the paper stated, i.e. reporting the
literature as *worse specified than it is*. Since the hand annotations are the
ruler the whole project is measured with, that bias would have propagated into
the primary result undetected.

---

## What a human still has to do

`litbench extract` writes a **proposal**, and nothing downstream may touch it
until `litbench review` has been run. Concretely, a reviewer must:

1. **Check the two disputed fields.** `spacegroup` and `code` were reported
   `stated` where the annotation said otherwise. Someone has to open the PDF.
2. **Decide what to do about `kpoints`.** Stated, verified, unstorable.
3. **Notice `eos_fit_form` is missing** and ask whether the paper really is
   silent. Here it is not — and that catch is exactly what the gate is for.
4. **Accept the refusal, or override it.** PW91 vs PBE+PBE+U means litbench
   will not compile this pairing without `--allow-functional-mismatch`.

The honest one-line version: **paper in, spec out, a citation on every number,
and a refusal at the end.**

---

## Caveats to state out loud

- **n = 1.** No precision claim generalises from a single paper.
- **Not reproducible run to run.** At `temperature=0`, two runs quoted
  different evidence spans for the same fields, and one lost two correct
  fields to the verification check. Mixture-of-experts routing is not
  deterministic. M4's eval will need repeats, not single passes.
- **Only one of four agents exists.** Values printed in figures are
  unreachable; there is no critic to cross-check a second model; there is no
  localizer. A human did the cross-checking here.
