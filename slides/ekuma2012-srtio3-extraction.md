# Slide source: Ekuma et al. 2012, SrTiO₃ — the reading agent, field by field

**For Claude Design.** This file is the illustration material for the demo
slides. Everything in it is real: left-column quotes are verbatim from the
PDF's text layer, middle-column values are verbatim from the model's JSON. Do
not paraphrase the quotes — the awkward spacing is the point, it is what PDF
extraction actually produces and it makes the demo credible.

Covers the **reading** half — paper in, spec out. What MACE then *predicted*,
for this paper and for the silicon one, is in **`slides/mace-results.md`**.

Companion to `SLIDES-BRIEF.md` §2.5 and §4.

---

## SLIDE 0 — the setup a non-technical viewer needs first

Nothing below makes sense without this. Put it before the demo.

### What kind of paper is this?

A **computational materials science** paper. Nobody made any strontium
titanate. Nobody measured anything in a lab. Four physicists ran a
**simulation** of the material on a computer and published the numbers it
produced.

There are hundreds of thousands of papers like this. They are the corpus.

### What did they simulate it *with*?

**DFT — Density Functional Theory.** The standard method in this field for
~30 years. It solves the quantum-mechanical equations for a material's
electrons more or less directly.

- **Accurate.** It is the reference other methods are judged against.
- **Slow and expensive.** Minutes to hours of supercomputer time for one
  small crystal. Scaling it to a million candidate materials is impossible.

DFT is not one algorithm — it has *settings*, and the settings change the
answer. That is the crack this whole project lives in. Slide C is about
exactly one such setting.

### What are we benchmarking *against* DFT?

**MACE — a Machine-Learned Interatomic Potential (MLIP).** A neural network
trained on millions of DFT results, which then predicts what DFT *would have
said*, in a fraction of a second, without solving the quantum equations at all.

| | DFT | MACE (MLIP) |
|---|---|---|
| what it is | quantum-mechanical simulation | neural network trained on DFT output |
| speed | minutes to hours per material | ~0.4 seconds |
| in this project | the **reference** — what the paper published | the thing **being tested** |
| the specific model | varies per paper (that is the problem) | `mace-mp-0`, medium, released 2023-12-03 |
| what it learned from | — | 1.6M DFT calculations from the Materials Project |

**The pitch in one sentence:** *MLIPs are ~1000× faster than DFT and everyone
wants to use them — but how do you know when to trust one?*

### What exactly gets compared? The numbers.

Not "is the material good". Specific physical quantities, with units, that
both DFT and MACE can produce for the same crystal:

| quantity | plain English | unit |
|---|---|---|
| **lattice constant** (`lattice_a`) | how far apart the atoms sit — the size of the repeating unit of the crystal | Å (ångström, 10⁻¹⁰ m) |
| **equilibrium volume** (`V0`) | the volume the crystal settles into, per atom | Å³/atom |
| **bulk modulus** (`B0`) | how hard the material is to squeeze — stiffness under uniform pressure | GPa |
| **B1** | how the stiffness itself changes as you squeeze harder | dimensionless |
| **elastic constants** (`C11`, `C12`, `C44`) | stiffness in specific directions | GPa |
| **formation energy** | how much energy is released forming the compound from its elements | eV/atom |
| **phonon frequencies** | how fast the atoms vibrate | THz |

This paper reports two of them: **a lattice constant (3.92 Å)** and **a bulk
modulus (183 GPa)**.

**Useful visual:** a cube of atoms with an arrow labelled *lattice constant*
across one edge, and a squeeze arrow labelled *bulk modulus* pressing in on
all sides. Those two pictures carry most of the meaning.

### So what does litbench actually do?

1. **Read** the paper and pull out the material, the DFT settings, and the
   numbers the authors reported.
2. **Re-run** the same material with MACE on the LUMI supercomputer.
3. **Compare** — and split the difference into three parts: did we misread the
   paper, did we use different settings, or is the AI actually wrong?

Step 3 is the point. A raw "MACE was 6% off" number is worthless if the 6%
came from misreading the paper or from a settings mismatch.

### The two papers this deck uses, and why both

| | **Bosoni et al. 2024** — silicon | **Ekuma et al. 2012** — SrTiO₃ *(this file)* |
|---|---|---|
| chosen because | exemplary: a study designed to be reproducible | **ordinary**: picked at random, typical of the corpus |
| DFT settings | PBE — the same family MACE was trained on | **PW91** — a different one |
| outcome | **scored**: V₀ −0.78%, B₀ −15.76%, B₁ +23.64% | **refused**: not comparable |
| what it proves | the pipeline works end to end | the pipeline knows when *not* to answer |

The second is the more important result, and the less obvious one to put in a
deck. **A benchmark that always produces a number is not a benchmark.**

---

## The paper

| | |
|---|---|
| **Title** | *First principle electronic, structural, elastic, and optical properties of strontium titanate* |
| **Authors** | Chinedu E. Ekuma, Mark Jarrell, Juana Moreno, Diola Bagayoko |
| **Reference** | arXiv:1203.4892v2 [cond-mat.mtrl-sci], March 2012 |
| **Material** | SrTiO₃ (strontium titanate) — cubic perovskite |
| **Length** | 11 pages |
| **Local copy** | `papers/ekuma2012-srtio3.pdf` |

**Why this paper.** Chosen by an unfiltered search *before* anyone read it —
"bulk modulus" + "lattice constant" in the materials-science section of arXiv,
first suitable hit taken. It is deliberately **ordinary**: a normal 2012
journal-style paper about a much-studied oxide, written to report band
structure and optics, with the numbers litbench wants as a by-product. It is
the opposite of a showcase paper.

**One-line framing for a slide:** *"We did not pick a paper that would work.
We picked one at random and reported what happened."*

---

## The run

| | |
|---|---|
| **Command** | `litbench extract papers/ekuma2012-srtio3.pdf --out specs/proposed.yaml` |
| **Model** | `Qwen/Qwen3.6-27B`, open-weight, served on LUMI by CSC's Aitta |
| **Calls** | 2 — method fields from the methods section, reported values from the front matter |
| **Cost** | ~7 minutes, ~15,000 tokens |
| **Output** | `specs/proposed-ekuma2012.yaml` |

### Two different AI models are in this story — do not let them blur

This is the single most likely point of confusion in the deck, and it is worth
one explicit slide or a persistent colour convention.

| | **Qwen3.6-27B** | **MACE** |
|---|---|---|
| what kind of thing | a language model | a physics model (MLIP) |
| what it does here | **reads the paper** and writes down what it says | **predicts the material's properties** |
| its input | a PDF | a crystal structure |
| its output | a structured spec, with citations | numbers: volume, stiffness |
| is it the thing being tested? | **no** — it is the reader | **yes** — it is the subject |
| runs where | CSC's Aitta service, on LUMI | a LUMI GPU, ~0.4 s per point |

Both run on the same supercomputer, which makes it easier to conflate them.

**A one-line way to say it:** *one AI reads the paper, a different AI is the
one on trial.* Everything on Slides A–H is the **reader**. The verdict on
Slide C is about the **subject**.

---

## SLIDE A — "What goes in"

Show a page of the PDF, and beside it the raw extracted text so the audience
sees what the model actually reads. Suggested pull-quote, verbatim including
the broken words:

> "We report self-consistent ab-initio electronic, structur al, elastic, and
> optical properties of cubic SrTiO3 perovskite. Our non-relativistic
> calculations employed a generalized gradient approximation (GGA) potential
> and the linear combination of atomic orbita ls (LCAO) formalism."

**Caption:** *"structur al", "orbita ls" — that is the real text layer. No
cleanup.*

---

## SLIDE B — "What comes out"

The full spec, or a trimmed version. Every value carries the sentence it came
from.

```yaml
system:
  formula: SrTiO3
  spacegroup:
    value: 221
    source: stated
    evidence: simple cubic (O 1 h - Pm¯ 3m) perovskite structure

method:
  functional:
    value: generalized gradient approximation (GGA) potential given by Perdew and Wang
    source: stated
    evidence: We employ the generalized gradient approximation (GGA) potential
      given by Perdew and Wang [72].
  cutoff:   {source: not_applicable}   # LCAO — there is no plane-wave cutoff
  smearing: {source: missing}

observables:
  - name: lattice_a
    value: 3.92
    unit: angstrom
    source: stated
    evidence: Our predicted, equilibrium lattice constant is 3.92 ˚ A
  - name: B0
    value: 183
    unit: GPa
    source: stated
    evidence: bulk modulus of 183 GPa

provenance:
  extracted_from: papers/ekuma2012-srtio3.pdf
  extracted_sha256: d8f325e515aef127f2ef6eba2e6edea0c23767a296d1e0b59c08c19589e05098
  extracted_by_model: Qwen/Qwen3.6-27B
```

**Three labels to call out with arrows or highlights:**

1. `evidence:` on every value — *"a citation on every number"*
2. `source: missing` — *"a real answer, not a blank"*
3. `source: not_applicable` — *"different from missing, and the difference matters"*

---

## SLIDE C — the headline moment: one sentence, buried

This is the strongest single slide in the deck. Build it as a three-beat
reveal.

**Beat 1 — what the abstract says:**

> "Our non-relativistic calculations employed **a generalized gradient
> approximation (GGA) potential**…"

**Beat 2 — what §II says, once, in the middle of a paragraph:**

> "We employ the generalized gradient approximation (GGA) potential **given by
> Perdew and Wang [72]**."

**Beat 3 — why it changes everything:**

"GGA" is a *family*, not a method. PW91, PBE, PBEsol, revPBE and BLYP are all
GGAs, and they predict different answers for the same material. The paper
names its choice exactly once, as a citation rather than a name.

Read only the abstract and you fill in "PBE" — that is what GGA usually meant
in 2012. The AI being benchmarked was trained on PBE. Comparing them would
have measured **the difference between two physics settings** and reported it
as **the AI being wrong**.

The agent found the sentence. The system then refused:

```
refusing to compile: ekuma2012-srtio3 x mace-mp-0 is functional_out_of_distribution.
  the paper used PW91 and the potential was trained on PBE+PBE+U.
  comparing them 'measures the functional difference, not the model'
```

**Caption for the slide:** *"The most valuable output of this extraction is a
refusal."*

---

## SLIDE D — four judgement calls, side by side

A four-row table. Left = paper, middle = model, right = verdict. Green ticks
on the first three, an amber warning on the fourth.

| The paper says | The model returned | Verdict |
|---|---|---|
| "at the experimental lattice constant of **3.91** ˚ A … Our predicted, equilibrium lattice constant is **3.92** ˚ A" | `lattice_a: 3.92` | ✅ Two numbers in adjacent clauses. 3.91 is the experimental value they borrowed; 3.92 is what they computed. Only the second is a result. |
| "…the linear combination of atomic orbita ls (LCAO) formalism" | `cutoff: not_applicable` | ✅ Not missing through carelessness — this kind of calculation *has* no plane-wave cutoff. |
| *(nothing about smearing anywhere)* | `smearing: missing` | ✅ `missing` is the product. The project's headline number is how often papers omit what you'd need to re-run them. |
| "based on **56 special k points in the irreducible Brillouin zone**" | reported, flagged **stated but not representable** | ⚠️ The model is right and our schema cannot store it — see Slide E. |

---

## SLIDE E — the field that broke the schema

> "The Brillouin zone (BZ) integration for the charge density in the self
> consistent procedure is based on **56 special k points in the irreducible
> Brillouin zone (IBZ)**."

litbench stores k-point sampling as a **density**, deliberately: a raw count
means nothing without knowing the size of the crystal. A count over the
*irreducible* zone cannot be converted without the cell and the symmetry.

**The first run crashed here.** The fix was not to loosen the rule and not to
guess a number. It was to add a third answer:

```
1 field(s) stated but not representable: the paper says them and the quote
checks out, but litbench's canonical units cannot hold the value.
This is NOT the same as `missing`.
```

**Why a non-technical audience should care:** "the paper didn't say" and "the
paper said something we can't express" are different facts. Counting the
second as the first would make the scientific literature look *worse* than it
is — in the exact number this project exists to report.

---

## SLIDE F — the one it got wrong, and whose fault it was

> "In calculating the lattice constant, we utilize a least square ﬁt of our
> data to the **Murnaghan's equation of state** [75, 76]."

The model returned `eos_fit_form: missing`.

**Our bug, not the model's.** The call that looks for results is given the
front of the paper, where results are previewed. This sentence is in §II,
outside that window. **The model answered correctly about text it was never
shown.**

It matters: Murnaghan and Birch–Murnaghan are different curve fits and they
change the answer by about a percent — so the system would silently have used
the wrong one.

**Caption:** *"A wrong answer with no error message. When an extraction looks
thin, suspect the window before the model."*

---

## SLIDE G — the scorecard

Large numbers, one line of explanation each.

```
correct 10 / 12        fabricated 0        precision 1.00        recall 0.86
```

| number | say this |
|---|---|
| **fabricated 0** | Lead with this. Nothing was invented. Every claimed value had to quote a sentence that really appears in the PDF, checked automatically — a model can invent a plausible number, a plausible unit and a plausible sentence, but it cannot make that sentence appear in the paper. |
| **precision 1.00** | Everything it said the paper states, the paper does state. |
| **recall 0.86** | It found 6 of the 7 things the paper states. The 7th is Slide F. |
| **n = 1** | Say this out loud. One paper is not a measurement. |

---

## SLIDE H — the twist worth ending on

**The human lost 2–0.**

A person hand-annotated this paper first, to serve as the answer key. The
model disagreed on two fields — and was right both times:

| field | human said | model said | truth |
|---|---|---|---|
| `spacegroup` | "never stated" | `221`, quoting *"simple cubic (O 1 h - Pm¯ 3m) perovskite structure"* | **model** |
| `code` | "missing" | quoting *"the electronic structure package from the Ames Laboratory of the US Department of Energy (DOE), Ames, Iowa [71]"* | **model** |

Why the human missed them: they annotated from a web rendering of the paper
where the `Pm̄3m` symbol was lost in markup, and they were scanning for
software names like "VASP" so they read straight past a program described in a
phrase.

**Both human errors ran the same direction — under-counting what the paper
stated.** The hand annotations are the ruler this whole project is measured
against. That bias would have made the scientific literature look worse
specified than it is, in the project's headline result, with nothing
downstream able to catch it.

**Caption:** *"The answer key had errors. The machine found them."*

---

## What a human still has to do — the closing honesty slide

`litbench extract` writes a **proposal**. Nothing runs until a person opens
`litbench review`. Concretely, this paper left four decisions:

1. Check the two fields where the model disagreed with the annotation.
2. Decide what to do about the k-points that cannot be stored.
3. Notice `eos_fit_form` is missing — and it should not be.
4. Accept the refusal, or override it deliberately.

**The one-line summary of the whole demo:**
> *Paper in, spec out, a citation on every number, and a refusal at the end.*

---

## Caveats — put these on the slide, not in the notes

- **One paper.** No accuracy claim generalises from a single example.
- **Not reproducible run to run.** Two runs of the same model on the same
  paper quoted different sentences, and one of them lost two correct fields to
  the automatic check. The model's internal routing is not deterministic.
- **One of four agents exists.** Numbers printed inside figures cannot be read
  yet. There is no second model cross-checking the first. A human did that
  here.

---

## Assets available for these slides

| what | where |
|---|---|
| The PDF itself, for page screenshots | `papers/ekuma2012-srtio3.pdf` |
| The extracted spec, complete | `specs/proposed-ekuma2012.yaml` |
| The hand annotation, including its own corrections | `gold/papers/ekuma2012-srtio3.md` |
| Machine-readable scorecard | `NOTES/data/agent1-eval.json` |
| The long-form version of this file | `NOTES/extraction-walkthrough.md` |
| **What MACE predicted, both papers** | **`slides/mace-results.md`** |
| How the agent was built, and its five failures | `NOTES/agent1-first-extraction.md` |
