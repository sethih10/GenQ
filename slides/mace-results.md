# Slide source: what MACE actually predicted

**For Claude Design.** The numbers on this page are real — produced on LUMI,
on AMD MI250X GPUs, and read out of the run reports. Nothing here is
illustrative or rounded for effect.

Companion to `slides/ekuma2012-srtio3-extraction.md` (which covers the
*reading* half) and `SLIDES-BRIEF.md`.

**Reports these come from:** `report/m05-volsym/quick.md` (silicon) and
`report/m05-ordinary/quick.md` (strontium titanate).

---

## The model on trial

| | |
|---|---|
| **Name** | MACE — `mace-mp-0`, medium, released 2023-12-03 |
| **What it is** | a Machine-Learned Interatomic Potential (MLIP): a neural network that predicts what a quantum simulation *would have said* |
| **Trained on** | ~1.6M DFT calculations from the Materials Project (PBE / PBE+U settings) |
| **Weights checksum** | `01bfe22100139f42…` — recorded on every result |
| **Ran on** | one AMD MI250X GPU, node `nid005057` / `nid005009`, LUMI |
| **Speed** | 18.4 s for the first calculation (loading the model), **0.4 s** for every one after |

That 0.4 s is the number the whole field cares about. The DFT calculations it
is being compared against took minutes to hours each.

---

## RESULT 1 — Silicon (Bosoni et al. 2024). The one that scored.

**Paper:** a 2024 verification study in *Nature Reviews Physics*, deliberately
written to be reproducible. Settings: **PBE** — the same family MACE was
trained on. So the comparison is legitimate.

**Material:** silicon, diamond structure — the most-studied material in the
field.

### The comparison

| quantity | plain English | paper (DFT) | **MACE predicted** | difference |
|---|---|---:|---:|---:|
| **V₀** | volume per atom | 20.4575 Å³ | **20.2969 Å³** | **−0.78%** |
| **B₀** | how hard to squeeze | 88.51 GPa | **74.57 GPa** | **−15.76%** |
| **B₁** | how stiffness changes under pressure | 4.3118 | **5.3313** | **+23.64%** |

### How to present this

**The shape of the result is the story, and it is not "the AI is bad".**

- **Volume: essentially right.** Under 1% off. If you want to know how big the
  crystal is, MACE is as good as the simulation, ~1000× faster.
- **Stiffness: 16% off.** Usable for screening a million candidates; not
  usable if you need the real number.
- **The derivative of stiffness: 24% off.** The harder the quantity, the worse
  it does.

**A suggested visual:** three horizontal bars from a zero line, −0.78%,
−15.76%, +23.64%, with the quantity name and its plain-English gloss beside
each. The escalation is immediately readable and needs no explanation.

**The honest caption:** *"MACE gets the easy question nearly perfectly and the
hard question badly. That is worth knowing before you trust it — and nobody
could tell you which was which without doing this."*

### The error bar nobody else reports

Alongside every number: **±0.00%, ±0.07%, ±0.31%.**

That is the **protocol bound** — how much the answer moves when litbench
varies the settings the paper never specified. It is measured by re-running
the whole calculation with each unstated setting changed, not asserted.

It matters because it is what licenses the comparison at all:

> A −15.76% deviation against a ±0.07% protocol bound is **informative** — our
> own unstated choices cannot account for it.
>
> Had the bound been ±20%, the same −15.76% would be **uninformative**, and
> the honest report is "we cannot tell", not a model score.

**This is the slide that separates litbench from a leaderboard.** Most
benchmarks report the deviation. This one reports the deviation *and how much
of it could be our own fault*.

---

## RESULT 2 — Strontium titanate (Ekuma et al. 2012). The one that was refused.

**Paper:** an ordinary 2012 paper, picked at random. Settings: **PW91** — a
*different* DFT family from the one MACE was trained on.

**By default, litbench will not run this comparison at all:**

```
refusing to compile: ekuma2012-srtio3 x mace-mp-0 is functional_out_of_distribution.
  the paper used PW91 and the potential was trained on PBE+PBE+U.
  comparing them 'measures the functional difference, not the model'
```

### The number it refuses to report

Forced with `--allow-functional-mismatch`, purely to show what would have
happened:

| quantity | paper (DFT, PW91) | **MACE predicted** | difference |
|---|---:|---:|---:|
| **B₀** — how hard to squeeze | 183.0 GPa | **171.78 GPa** | **−6.13%** |
| **lattice constant** | 3.92 Å | **3.9429 Å** *(from MACE's V₀)* | **+0.58%** |

**Protocol bound: ±0.22% on B₀.** Nine settings were varied; the answer barely
moved.

### Why this is the best slide in the deck

**−6.13% is an entirely reasonable-looking number.** It is better than the
silicon result. If it appeared in a benchmark table nobody would question it.

And it is **meaningless**, because the paper and the model are using different
physics settings. Some unknown part of that 6% is the gap between PW91 and
PBE, and there is no way to separate it after the fact.

The trap is that nothing about the number looks wrong. It looks like a good
result. **Publishing it would be worse than publishing nothing** — it is a
plausible number with no defensible interpretation, and it would sit in a
table being cited.

The only reason litbench caught it: one sentence in section II of the paper
said *"given by Perdew and Wang"* rather than PBE. See
`slides/ekuma2012-srtio3-extraction.md`, Slide C.

**The caption:** *"This is the number we refuse to publish. It looks fine.
That is the problem."*

---

## SUGGESTED SLIDE — the two results side by side

This single table carries the whole argument.

| | **Silicon** (Bosoni 2024) | **SrTiO₃** (Ekuma 2012) |
|---|---|---|
| how the paper was chosen | exemplary, on purpose | **at random** |
| DFT settings | PBE | **PW91** |
| same family as MACE's training? | ✅ yes | ❌ no |
| MACE's answer for stiffness | 74.57 GPa vs 88.51 | 171.78 GPa vs 183.0 |
| deviation | −15.76% | −6.13% |
| protocol bound | ±0.07% | ±0.22% |
| **verdict** | **informative — report it** | **`functional_out_of_distribution` — refuse it** |

**The line to say out loud:** *"The second number looks better than the first.
The second number is the one we throw away."*

---

## What these numbers do NOT establish — say this on the slide

- **Not a model-quality verdict.** A full attribution needs three bounded
  parts: how much we misread the paper, how much came from settings, and how
  much is really the model. Two of the three exist. The extraction bound needs
  a larger hand-annotated set, so the model-vs-extraction split is formally
  **`indeterminate`** and the report says so instead of substituting a number.
- **Two papers.** Two data points are not a benchmark. This is a pilot that
  proves the machinery, not a result about MACE.
- **One MLIP.** A second model was fetched, registered and put through the
  compatibility gate — and **could not run**: it depends on an NVIDIA-only
  library, and LUMI is AMD. So every statement here is about MACE
  specifically, not about MLIPs. (`NOTES/rocm-compat.md`)

---

## Scale — the "does this generalise" slide

Measured from the real runs, against the project's actual 5,000 GPU-hour
allocation:

| corpus | GPU-hours needed | % of allocation |
|---:|---:|---:|
| 40 papers | 0.2 | ~0% |
| **400 papers** | **2.4** | **~0.05%** |

**The compute is free.** Reading 400 papers at ~7 minutes each is the real
cost, and that is a control-plane problem, not a supercomputer one.

**Caption:** *"The bottleneck was never the physics. It is reading the
literature."*

---

## Assets

| what | where |
|---|---|
| Silicon run report, full | `report/m05-volsym/quick.md` |
| SrTiO₃ run report, full | `report/m05-ordinary/quick.md` |
| Per-point results, CSV | `runs/m05-volsym/results.csv`, `runs/m05-ordinary/results.csv` |
| Why the ordinary paper was refused | `NOTES/m05-vertical-slice.md` |
| Why the second MLIP could not run | `NOTES/rocm-compat.md` |
| Speed measurements | `NOTES/gcd-timing.md` |
