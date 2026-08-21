# litbench — a self-contained deck source

**Standalone.** Everything needed to build this deck is in this one file. No
other document is required. Every number is real, produced on the LUMI
supercomputer, and read out of run reports — nothing is illustrative.

Twelve slides. Each section below is one slide: what it says, and what to draw.

---

# SLIDE 1 — The problem

## Nobody knows when to trust a fast AI physics model

Predicting what a new material will do normally means **DFT** — a
quantum-mechanical simulation. It is the standard method in materials science
and has been for 30 years. It is also **slow**: minutes to hours of
supercomputer time for one small crystal.

A new generation of AI models predicts the same answers in **under a second**.
A thousand times faster. Everyone wants to use them.

**Nobody can tell you when they are right.**

> **Draw:** a stopwatch split in two — "DFT: hours" against "AI model: 0.4
> seconds" — with a question mark over the second.

---

# SLIDE 2 — The idea

## The answers are already published. Hundreds of thousands of them.

Every DFT paper ever written contains a result: *this material, these
settings, this answer.* That is a test case. There are hundreds of thousands
of them, free, already peer-reviewed.

So: **read the papers, re-run them with the AI model, and compare.**

The catch is that a paper is prose, and a simulation needs exact settings. To
re-run someone's calculation you must recover what they actually did — from
a PDF.

> **Draw:** a stack of papers on the left, a GPU on the right, an arrow
> between them labelled *"can a machine read the recipe?"*

---

# SLIDE 3 — The two things being compared

## DFT is the reference. MACE is on trial.

| | **DFT** | **MACE** |
|---|---|---|
| what it is | quantum-mechanical simulation | neural network trained on DFT results |
| speed | minutes to hours | **0.4 seconds** |
| role here | the **reference** — what the paper published | the thing **being tested** |
| the exact model | varies per paper — *and that is the problem* | `mace-mp-0`, medium, 2023-12-03 |
| learned from | — | 1.6 million DFT calculations |

**MACE** is an *MLIP* — a Machine-Learned Interatomic Potential.

> ⚠️ **Do not let two different AIs blur.** A **language model** reads the
> paper. **MACE** predicts the physics. Only MACE is being tested.
> *One AI reads the paper; a different AI is the one on trial.*

> **Draw:** two lanes. Top: PDF → language model → structured recipe. Bottom:
> recipe → MACE → numbers. Different colours, kept apart for the whole deck.

---

# SLIDE 4 — What actually gets compared

## Not "is this material good". Specific numbers, with units.

| quantity | plain English | unit |
|---|---|---|
| **lattice constant** | how far apart the atoms sit | Å (ten-billionth of a metre) |
| **volume V₀** | the volume the crystal settles into, per atom | Å³/atom |
| **bulk modulus B₀** | how hard the material is to squeeze | GPa |
| **B₁** | how the stiffness itself changes as you squeeze harder | — |

> **Draw:** a cube of atoms. One arrow across an edge labelled *lattice
> constant*. Arrows pressing in on all six faces labelled *bulk modulus*.
> Those two pictures carry most of the meaning in this deck.

---

# SLIDE 5 — The paper we tested on

## Picked at random. Not picked because it would work.

**Ekuma et al., "First principle electronic, structural, elastic, and optical
properties of strontium titanate"**, arXiv:1203.4892, 2012. 11 pages.

Selected by an unfiltered search — *"bulk modulus" + "lattice constant"* in
the materials-science section of arXiv — and the first suitable hit was taken,
**before anyone read it**. A perfectly ordinary 2012 paper about a
much-studied oxide.

Nobody made any strontium titanate. Nobody measured anything in a lab. Four
physicists simulated it and published the numbers.

**It reports two things we can test:** a lattice constant of **3.92 Å** and a
bulk modulus of **183 GPa**.

> **Draw:** the paper's first page as a screenshot, with those two numbers
> circled in the abstract.

---

# SLIDE 6 — What goes in

## This is the actual text the machine reads

Verbatim from the PDF's text layer:

> "We report self-consistent ab-initio electronic, **structur al**, elastic,
> and optical properties of cubic SrTiO3 perovskite. Our non-relativistic
> calculations employed a generalized gradient approximation (GGA) potential
> and the linear combination of atomic **orbita ls** (LCAO) formalism."

**"structur al". "orbita ls".** That is real. PDF text extraction breaks words.
No cleanup was applied.

> **Draw:** the PDF page beside the raw extracted text, with the broken words
> highlighted. **Do not tidy the quote** — the mess is what makes the demo
> credible.

---

# SLIDE 7 — What comes out

## A structured recipe, with a citation on every number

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
    evidence: We employ the generalized gradient approximation (GGA)
      potential given by Perdew and Wang [72].
  cutoff:   {source: not_applicable}    # this kind of calculation has none
  smearing: {source: missing}           # the paper never says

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
```

**Three things to arrow at:**

1. **`evidence:` on every value** — a citation on every number. Checked
   automatically: the quote must really appear in the PDF, or the field is
   thrown away.
2. **`source: missing`** — a real answer, not a blank. *How often papers omit
   this is the thing we are measuring.*
3. **`source: not_applicable`** — different from missing, and the difference
   matters.

---

# SLIDE 8 — The moment the whole system earns its keep

## One sentence, buried in section II

**What the abstract says:**
> "Our calculations employed **a generalized gradient approximation (GGA)
> potential**…"

**What section II says, once, mid-paragraph:**
> "We employ the GGA potential **given by Perdew and Wang [72]**."

**Why that changes everything:**

"GGA" is a *family*, not a method. PW91, PBE, PBEsol and others are all GGAs,
and they give **different answers for the same material**. This paper names
its choice exactly once, as a citation rather than a name.

Read only the abstract and you fill in "PBE" — that is what GGA usually meant
in 2012. MACE was trained on PBE. Comparing them would have measured **the gap
between two physics settings** and reported it as **the AI being wrong**.

The machine found the sentence. Then the system refused:

```
refusing to compile: ekuma2012-srtio3 x mace-mp-0
  is functional_out_of_distribution.
  the paper used PW91 and the potential was trained on PBE+PBE+U.
  comparing them measures the functional difference, not the model.
```

> **The most valuable output of this extraction is a refusal.**

> **Draw:** three beats, revealed in order. Abstract quote → §II quote → the
> refusal in a terminal box.

---

# SLIDE 9 — What MACE predicted, on a paper it *could* legitimately be compared to

## Silicon. Different paper, settings that match.

To actually score MACE we need a paper using the same physics settings it was
trained on. **Bosoni et al. 2024** (*Nature Reviews Physics*) is one: silicon,
PBE settings, published to be reproducible.

| quantity | plain English | paper (DFT) | **MACE** | difference |
|---|---|---:|---:|---:|
| **V₀** | volume per atom | 20.4575 Å³ | **20.2969 Å³** | **−0.78%** |
| **B₀** | how hard to squeeze | 88.51 GPa | **74.57 GPa** | **−15.76%** |
| **B₁** | how stiffness changes | 4.3118 | **5.3313** | **+23.64%** |

**The shape is the story, and it is not "the AI is bad":**

- **Volume — essentially right.** Under 1% off, a thousand times faster.
- **Stiffness — 16% off.** Fine for screening a million candidates. Not fine
  if you need the number.
- **The derivative of stiffness — 24% off.**

**The harder the question, the worse it does.** Nobody could have told you
which was which without doing this.

> **Draw:** three horizontal bars from a zero line: −0.78%, −15.76%, +23.64%,
> each labelled in plain English. The escalation reads instantly.

---

# SLIDE 10 — The error bar nobody else reports

## How much of that gap could be *our own* fault?

Beside every number above: **±0.00%, ±0.07%, ±0.31%.**

Papers leave settings unstated. When they do, litbench **re-runs the whole
calculation with each unstated setting changed**, and reports how far the
answer moved. Measured, not asserted.

That is what licenses the comparison:

> A **−15.76%** deviation against a **±0.07%** bound is **informative** — our
> own choices cannot account for it.
>
> Had the bound been ±20%, the same −15.76% would be **uninformative**, and
> the honest report is *"we cannot tell"* — not a score.

**Most benchmarks report the deviation. This one reports the deviation and how
much of it might be our own fault.**

> **Draw:** the −15.76% bar from Slide 9, with a tiny ±0.07% error bar beside
> it. The size difference is the argument.

---

# SLIDE 11 — The number we threw away

## Back to strontium titanate. Forced to run anyway.

Overriding the refusal, purely to show what would have happened:

| quantity | paper (DFT, PW91) | **MACE** | difference |
|---|---:|---:|---:|
| **B₀** — how hard to squeeze | 183.0 GPa | **171.78 GPa** | **−6.13%** |
| **lattice constant** | 3.92 Å | **3.9429 Å** | **+0.58%** |

**−6.13% is an entirely reasonable-looking number.** It is *better* than the
silicon result. In a benchmark table nobody would question it.

**And it is meaningless.** Some unknown part of that 6% is the gap between
PW91 and PBE, and there is no way to separate it after the fact.

Nothing about the number looks wrong. That is exactly the danger. **Publishing
it would be worse than publishing nothing** — a plausible figure with no
defensible interpretation, sitting in a table, being cited.

| | **Silicon** | **SrTiO₃** |
|---|---|---|
| chosen | to be exemplary | **at random** |
| settings match MACE? | ✅ yes | ❌ no |
| deviation | −15.76% | **−6.13%** |
| **verdict** | **report it** | **refuse it** |

> **The second number looks better than the first. The second number is the
> one we throw away.**

---

# SLIDE 12 — Where it stands, honestly

## What works

- **Reads a real PDF and produces a runnable recipe** — 1.00 precision, 0.86
  recall, and **zero invented values** against a hand annotation.
- **Runs on the supercomputer end to end** and returns scored numbers with a
  measured error bar.
- **Refuses when the comparison is not valid** — the hardest part, and the
  reason to believe the numbers it does report.
- **It scales.** 400 papers costs **2.4 GPU-hours** of a 5,000-hour
  allocation — about 0.05%. *The compute is free. Reading the literature is
  the bottleneck.*

## What does not, and must be said out loud

- **Two papers.** That is a pilot, not a benchmark.
- **One AI physics model.** A second was fetched, installed and tested — and
  **could not run**: it needs an NVIDIA-only library, and this supercomputer
  is AMD. Every number here is about MACE specifically.
- **The reading is not repeatable yet.** Two runs of the same model on the
  same paper quoted different sentences. Real results will need repeats.
- **Only one of four planned reading agents exists.** Numbers printed inside
  charts cannot be read yet.

## The twist worth ending on

**A human hand-annotated this paper first, as the answer key. The machine
disagreed on two fields — and was right both times.**

The human had read a web rendering where a symbol was lost in the markup, and
was scanning for software names like "VASP" so read straight past a program
described in a phrase.

Both human errors ran the **same direction**: under-counting what the paper
stated — making the scientific literature look *worse* than it is, in the exact
number this project exists to report.

> **The answer key had errors. The machine found them.**

---

# Design notes

- **Do not clean up the quotes.** "structur al", "orbita ls", "Pm¯ 3m" — the
  mess is evidence.
- **Keep the two AIs visually separate** all the way through (Slide 3).
- **Do not lead with accuracy.** The refusal is the story; precision and recall
  are a footnote on Slide 12.
- **Every number here is real.** If something needs to be rounded for a chart,
  round it — but do not invent one to make a slide balance.
- **Suggested arc:** problem (1–2) → the pieces (3–4) → the paper (5–7) → the
  catch (8) → the results (9–11) → honesty (12).
