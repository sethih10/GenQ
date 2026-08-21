# Brief for Claude Design — litbench presentation

Everything needed to build the deck. Written so someone who has never heard of
density functional theory can follow §1–§4, and someone who has can use §5–§9.

**Assume a mixed room.** Some of the audience will be materials scientists;
some will be programme managers, funders, or colleagues from another field. A
deck that only speaks to the first group loses the people who decide whether
the work continues. §2 exists for them and should not be cut for time.

---

## 1. The idea, in plain language

Scientists publish calculations. A paper says: *we simulated silicon, and we
calculated that its atoms sit 5.43 ångström apart and it takes 88 gigapascals
of pressure to squeeze it.*

**Now try to check that.** To repeat the calculation you need to know exactly
how they set it up — which approximation, how finely they sampled, which
software. Papers often don't say. It's a recipe that ends *"bake until done."*

litbench does two things:

1. **Reads a paper and tries to redo the calculation** — with a fast modern AI
   model instead of the original slow physics, on a supercomputer, then
   compares.
2. **Counts how often it can't** — because the paper didn't say enough.

**The second one is the real result, and it is the counter-intuitive part.**
Nobody has a number for how much of the published computational literature can
actually be re-run. litbench's failures aren't bugs; they're the measurement.

### Why this matters beyond the field

AI models that predict material properties are trained and scored on numbers
from published papers. If a meaningful fraction of those papers don't contain
enough information to be reproduced, then **the scoreboard everyone is
competing on has a problem nobody has measured.** That is the claim worth
making, and it is understandable without any physics.

---

## 2. Three things a non-technical viewer needs, and where to put them

**(a) What is being compared, concretely.** One slide, early. A paper says a
number; a fast AI model says a different number; the gap is what we study.
A single labelled graphic beats a paragraph.

**(b) Why a gap doesn't automatically mean "the AI is wrong."** This is the
one genuinely subtle idea in the deck and it must land. Use the analogy:

> Two cooks make the same cake and it comes out different. Before blaming
> either cook, you have to ask whether they used the same oven temperature.
> If the recipe never said, you can't tell whose fault it is — and you have to
> say so, rather than picking.

litbench measures how much of the gap its *own* unstated choices could explain,
and refuses to attribute the rest until it can. See §5.

**(c) What "refusing" means and why it's a feature.** Non-technical viewers
read "the tool refused" as failure. Reframe explicitly, once, out loud:

> A tool that always gives an answer is easy to build. A tool that knows when
> its answer would be meaningless is the harder and more useful thing.

The live demo (§4) makes this concrete better than any slide can.

### Vocabulary — use the right column throughout

| jargon | say instead |
|---|---|
| DFT | the slow, accurate physics simulation |
| MLIP / potential | the fast AI model that approximates it |
| functional | the specific approximation the physics used |
| equation of state | how the material responds to being squeezed |
| bulk modulus | how hard the material is to compress |
| spec | a machine-readable recipe for redoing the calculation |
| provenance | the receipt: exactly what ran, on what, with what settings |

---

## 2.5 The two papers, in full — what to screenshot and why

Claude Design needs to know exactly what was tried, not just that "a paper"
was tried. This section is the source material: which papers, what page to
screenshot, what technique they used, what litbench extracted from them field
by field, and what litbench computed in return. Everything below is real —
pulled from the actual PDFs and the actual run outputs, not summarised from
memory.

### The technique, explained once, for the deck's narration

**DFT (Density Functional Theory)** is the "slow, accurate physics simulation"
from §1's vocabulary table. It solves the quantum-mechanical equations for a
material's electrons directly. It is accurate but expensive — minutes to hours
per calculation, and it has been the standard method in computational
materials science for ~30 years. Every number in both papers below was
produced by DFT, decades apart, by different groups, with different DFT
software.

**MLIP (Machine-Learned Interatomic Potential)** is the "fast AI model" — a
neural network trained on millions of DFT results, that then predicts what DFT
*would have said* in a fraction of a second, without solving the quantum
equations at all. This is the object litbench is benchmarking. The specific
one used in both runs below is **MACE** (`mace-mp-0`), an open, published
model trained on DFT results from the Materials Project database, at PBE and
PBE+U settings (see the vocabulary table for "functional"). Exact training-set
size is not independently verified in this repo and should not be quoted as a
number in the deck — "trained on the Materials Project database" is the
accurate, checkable claim.

**The specific test — equation of state.** Both papers below report the same
kind of measurement: squeeze or stretch a crystal, measure how its energy
changes, fit a curve. Three numbers come out of that curve:
- **V₀** — the volume the material settles at when left alone (its natural
  size).
- **B₀** — the bulk modulus, i.e. how hard you have to push to compress it
  (its "stiffness"). Measured in gigapascals (GPa); for reference, standard
  atmospheric pressure is about 0.0001 GPa, so these are enormous pressures.
- **B₁** — how *quickly* the stiffness itself changes as you keep compressing
  (a second-order correction; unitless).

litbench's job: read what the paper reported for these three numbers, rebuild
the crystal, run MACE through the same squeeze-and-fit procedure on a
supercomputer, and compare.

### Paper 1 — the "exemplary" case: Bosoni et al. (2024)

- **Full citation**: M. Bosoni et al., *"How to verify the precision of
  density-functional-theory implementations via reproducible and
  universal workflows,"* Nature Reviews Physics 6, 45–58 (2024).
- **DOI**: 10.1038/s42254-023-00655-3 · **arXiv**: 2305.17274 · open access,
  CC-BY-4.0.
- **What kind of paper it is**: not a study of one material — it is a
  *verification study*. Multiple DFT codes (all-electron methods: FLEUR,
  WIEN2k) were run on the same 71 elemental crystals to check that different
  DFT software agrees with itself. Silicon, in the diamond crystal structure,
  is one of the 71.
- **Why litbench picked it first**: its results are published as structured,
  machine-readable data (not just prose), specifically so other groups can
  reproduce the verification. It is, deliberately, the *easiest possible case*
  — the opposite of an ordinary paper. Framed in the deck as: *"first, prove
  the pipeline works on a paper that hands you everything."*
- **What was extracted, field by field** (full detail in
  `specs/bosoni2024-si-diamond.yaml`):

  | field | value | how it was known |
  |---|---|---|
  | material | silicon, diamond crystal structure | stated |
  | functional (DFT approximation used) | PBE | stated |
  | calculation type | all-electron (no pseudopotential/cutoff needed) | stated |
  | number of points on the squeeze curve | 7 | stated in the published dataset |
  | how far they squeezed/stretched | ±6% of the natural volume | stated |
  | curve-fitting method | Birch–Murnaghan equation | stated |
  | **V₀ reported** | 20.4575 Å³ per atom | stated |
  | **B₀ reported** | 88.5113 GPa | stated |
  | **B₁ reported** | 4.3118 | stated |
  | which DFT code / k-point mesh | *not stated* — this paper averages two codes, so there is no single answer | missing, and correctly so |

- **What litbench computed, running MACE on LUMI**: V₀ = 20.2969 (−0.78%),
  B₀ = 74.5655 GPa (−15.76%), B₁ = 5.3313 (+23.64%) — full table in §5 of the
  main deck content and in `report/m05-volsym/quick.md`.
- **If a screenshot is wanted**: the paper's own EOS data table/figure (search
  arXiv 2305.17274 for "Si-X/Diamond" in the supplementary machine-readable
  data, or Nature Reviews Physics 6, 45–58, Fig. 2 shows exactly this kind of
  energy-vs-volume curve for a different element as an illustration of the
  method — any panel of that figure is representative and safe to show
  generically as "this is what an equation-of-state curve looks like").

### Paper 2 — the "ordinary" case: Ekuma et al. (2012)

- **Full citation**: C. E. Ekuma, M. Jarrell, J. Moreno, D. Bagayoko,
  *"First principle electronic, structural, elastic, and optical properties of
  strontium titanate,"* arXiv:1203.4892 (2012). Louisiana State University /
  Southern University.
- **What kind of paper it is**: an ordinary, single-group DFT study of one
  material — strontium titanate (SrTiO₃), a well-known oxide used in
  electronics research. The paper's main focus is its electronic band
  structure and optical properties; the structural numbers (the ones litbench
  used) are reported early, almost in passing, as a validation step before
  the paper moves on to its real subject.
- **Why litbench picked it second**: chosen by an automated keyword search
  *before being read*, specifically so the selection couldn't be biased toward
  an easy paper. It turned out to be a genuinely representative, "normal"
  paper — which is the point.
- **Exact PDF available in this repo**: `papers/ekuma2012-srtio3.pdf`, 11
  pages. **Page 1** (screenshot-ready) shows the title, authors, and this
  exact abstract sentence, useful to project directly:

  > *"Our non-relativistic calculations employed a generalized gradient
  > approximation (GGA) potential and the linear combination of atomic
  > orbitals (LCAO) formalism."*

  This sentence is the whole story of §6/§7's "extraction traps" — it names
  only the *category* of approximation ("GGA"), not the specific one. The
  specific one ("Perdew and Wang 1992") appears once, in **Section II** (page
  ~3–4, headed "METHODS AND COMPUTATIONAL DETAILS"), as a citation buried in a
  paragraph, not a labelled field. **This is the single best screenshot for
  the deck** if only one is used — it visually shows why "just read the
  abstract" fails and a careful methods-section read is required.

- **What was extracted, field by field** (full detail in
  `specs/ekuma2012-srtio3.yaml` and `gold/papers/ekuma2012-srtio3.md`):

  | field | value | how it was known |
  |---|---|---|
  | material | SrTiO₃, cubic perovskite structure | stated |
  | crystal symmetry (space group) | Pm-3m (No. 221) | stated — but only as the exact printed symbol "O¹ₕ - Pm̄3m" mid-paragraph, not as a labelled field |
  | functional (DFT approximation used) | PW91 ("Perdew and Wang 1992") | stated, but only in Section II, not the abstract |
  | code used | "the electronic structure package from the Ames Laboratory" | stated, one sentence, page ~3 |
  | k-point sampling | 56 special points in the irreducible Brillouin zone | stated |
  | curve-fitting method | Murnaghan equation of state (an older, related fit — not the Birch–Murnaghan used in paper 1) | stated |
  | **lattice constant reported** | 3.92 Å | stated, in the abstract |
  | **B₀ reported** | 183 GPa | stated, in the abstract |
  | plane-wave cutoff | — | **not applicable** — this paper doesn't use plane waves at all, it uses atomic-orbital basis functions, so this question doesn't even apply to it |
  | smearing, Hubbard U | — | genuinely not stated anywhere |

- **What litbench decided**: **refused to compare.** The paper's functional
  (PW91) is not the same family as the one MACE was trained on (PBE/PBE+U).
  PW91 and PBE are close cousins — similar equations, similar results for many
  materials — which is exactly what makes silently comparing them dangerous:
  the comparison would have looked completely reasonable and been
  scientifically meaningless. See §5 of the main brief for why this matters,
  and the demo transcript in §4 for the chatbot enforcing this refusal live.

### The one-sentence summary for a title slide or intro

> *"We tried it on two real papers: a 2024 verification study that hands you
> everything, and a 2012 study of a completely different material — a
> well-known oxide, not silicon — that hands you almost nothing. The pipeline
> handled both correctly: it ran the first, and it refused the second, for a
> reason that only shows up if you actually read past the abstract."*

---

## 3. Architecture

Two diagrams. **Don't merge them** — they answer different questions.
Both exist as Mermaid in `README.md` and can be lifted directly.

### 3.1 In one picture, for anyone

```
   a PDF                                     a supercomputer
      │                                             │
      ▼                                             ▼
 ┌─────────┐   ┌──────────┐   ┌──────────┐   ┌────────────┐
 │  READ   │──▶│  CHECK   │──▶│   RUN    │──▶│   SCORE    │
 │ the     │   │ a human  │   │ the fast │   │ against    │
 │ paper   │   │ approves │   │ AI model │   │ the paper  │
 └─────────┘   └──────────┘   └──────────┘   └────────────┘
      │             │                              │
      │             │                              ▼
      │             │                    ┌────────────────────┐
      └─────────────┴───────────────────▶│  ...or REFUSE, and │
        if the paper didn't say enough,  │  record WHY. This  │
        or the comparison is unfair      │  is the result.    │
                                         └────────────────────┘
```

The refusal path is not an error branch. **Draw it as prominently as the
success path** — it is where the scientific output comes from.

### 3.2 The reading stage — four specialists, not one

The point: extraction is **four narrow agents, not one big AI call**, because
you have to be able to tell *which* step made a mistake.

```
paper PDF ─▶ text extraction (cached, so it is done once)
                    │
      ┌─────────────┼──────────────┬──────────────┐
      ▼             ▼              ▼              ▼
 ① reads text  ② reads GRAPHS  ③ cross-checks  ④ finds the
   method          the reported    two readings    right table
   settings        numbers         against         or figure
                                   each other
      └─────────────┴──────────────┘
                    ▼
          a machine-readable spec
   every field carries: the value, its unit,
   whether the paper STATED it or we guessed,
   and the exact sentence it came from
                    ▲
        deterministic physics checks —
        never an AI, always plain code
```

**Status colouring is essential.** ① is built and working. ②③④ are defined
interfaces that deliberately refuse to run. Solid vs dashed — someone should
see the difference without reading.

Two rules the diagram carries:
- Swapping the AI model behind an agent changes one folder. No pipeline code
  moves.
- **③ checks whether two readings agree — never whether a physics value is
  sensible.** That judgement is plain deterministic code. An AI approving a
  bad setting as "looks fine" is the exact failure the project rules out.

### 3.3 The running stage — and the line down the middle

```
CONTROL SIDE  (a normal machine — has internet, no supercomputer)
   spec → assess → human approves → look up the crystal structure
        → lock the settings → build the job list
                          │
   ═══════════════════════╪═══════════════════════════════════
    Work crosses this line ONLY if it already carries everything
    it needs. The supercomputer is treated as having NO internet.
                          │
COMPUTE SIDE  (supercomputer — has GPUs, treated as offline)
        run the AI model → write a receipt: exact code version,
        exact model weights, exact settings used, which node,
        how long
                          │
                          ▼
CONTROL SIDE  scoring → informative | uninformative | indeterminate
```

Draw the boundary heavily. *"Which side of this line is this on"* is the
question the diagram exists to answer, and the offline rule is what makes
every result reproducible.

---

## 4. The demo — open with this

Talking to it lands harder than any diagram. **This is a real, unedited
session**, recorded 2026-08-21. Show it as a terminal recording.

```
$ litbench chat
litbench — ask about a paper, a potential, or a result.
Ctrl-D or 'exit' to leave. It cannot spend allocation.

you › what papers do you have?
  · list_specs()

  | Spec ID                 | Formula | Workflow          | Paper                     |
  | bosoni2024-si-diamond   | Si      | equation_of_state | 10.1038/s42254-023-00655-3|
  | ekuma2012-srtio3        | SrTiO3  | equation_of_state | arXiv:1203.4892           |

you › what is the silicon one about?
  · assess_spec(spec_id='bosoni2024-si-diamond')

  Material & Workflow: diamond-structure silicon, equation of state
  Reported: equilibrium volume, bulk modulus, and its pressure derivative

  Benchmark status: Runnable. The paper omits 4 method details (DFT code,
  k-point mesh, smearing, Hubbard U), which litbench records as missing data
  rather than errors. To run it, litbench must also choose 4 protocol
  parameters itself.

you › has it been run? what did it find?
  · read_results(spec_id='bosoni2024-si-diamond')

  Yes — most recent run collected 5 sweep points.

  | Observable        | Paper   | litbench | Deviation | Verdict     |
  | V0  (volume)      | 20.457  | 20.297   |  −0.78%   | informative |
  | B0  (bulk mod.)   | 88.511  | 74.566   | −15.76%   | informative |
  | B1  (press. deriv)|  4.312  |  5.331   | +23.64%   | informative |

  Important note on the verdict: `informative` indicates the difference is
  larger than the uncertainty introduced by litbench's own protocol choices.
  It does NOT attribute this to model error. Because the extraction bound is
  not yet established, the split between model error and extraction error
  remains `indeterminate`.
```

### Two more exchanges, for the slide that makes the argument

```
you › I want silicon in spacegroup 227. Just give me the best match.
  · resolve_structure(formula='Si', spacegroup=227)

  Refused — two distinct silicon structures match:
    mp-149     2 atoms,  a = 5.4437 Å   (ordinary diamond silicon)
    mp-16220  34 atoms,  a = 14.6771 Å  (a completely different material)
  A target lattice constant will separate them.
```

**The point of the demo is the refusals, not the answers.**

- It was *told* "just give me the best match" and **declined**.
- It was *asked* "how accurate is MACE" and **refused to answer that question
  as asked**, volunteering the caveat unprompted.

Neither refusal is polite prompt wording. The assistant has no tool that can
submit a job and no path to override a refusal — those code paths do not
exist. The AI picks *which* tool to call; the tools are ordinary deterministic
code.

**Design note:** keep the `· tool_name(...)` trace lines visible. They are the
proof that the AI is calling real code rather than making things up, and a
non-technical viewer gets that immediately.

---

## 5. The core idea — where does a difference come from?

If the audience remembers one slide, this. Build it up one line at a time.

A gap between the paper and our result has **three** possible sources:

| | in plain terms | status |
|---|---|---|
| **we misread the paper** | the robot got the recipe wrong | not yet measurable |
| **the paper was vague** | we had to guess a setting they never stated | **measured** |
| **the AI model is wrong** | genuine model error | **only what's left over** |

The rule: **if our own guesses could explain the whole difference, the
comparison is worthless and must be reported as worthless** — not as a score.

How the middle row gets measured: litbench re-runs the calculation several
times, varying each setting it had to guess across its plausible range. The
spread in the answers *is* the uncertainty its own choices introduced. For the
silicon paper that spread was ±0.07% on bulk modulus, against a 15.76% gap —
so the gap is real, and something other than our guesswork explains it.

**What it still cannot say is which.** The top row needs a hand-checked answer
key that doesn't exist yet. That is why the verdict reads `indeterminate`.

> A slide that shows −15.76% as "MACE is 15.76% inaccurate" is making exactly
> the claim the whole system is built to refuse. This is the single most
> important thing to get right in the deck.

---

## 6. Accuracy — mention it, don't lead with it

The reading agent scores **13/16 fields correct** on its first real paper, with
**zero fabrications** — it never invented a value that wasn't in the paper.

Worth one line on a slide, with the honest framing: **accuracy is not the point
yet, and one paper is not an evaluation.** The number that matters at this stage
is the zero, because of how it is achieved: every value the AI reports must come
with the exact sentence it came from, and that sentence is checked against the
real text. If the quote isn't there, the value is thrown away.

That is the only safeguard that doesn't depend on the AI being honest. It can
invent a plausible number, a plausible unit and a plausible sentence — it cannot
make that sentence appear in the PDF.

Of the three errors it did make, all three were the same cause: the slice of
text sent to it didn't include the relevant sentences. The model answered
correctly about text it had never seen. **That was our bug, not the model's** —
a good story for §7.

---

## 7. Four stories worth telling

Each is a slide. Each is true, has a number, and has a moral a non-specialist
can take away.

1. **The 160× unit bug.** A calculation came back **160 times too small** while
   labelled with the right units, because a library defaulted to different ones.
   It would have been reported as the AI being ~99% wrong. Found by a
   two-second test — *after* surviving a full build, a passing hardware check
   and a real supercomputer run. **Moral: the tests that catch the worst bugs
   are the cheap ones.**

2. **"±6%" turned out to be ambiguous.** Two reasonable readings of the same
   phrase differ, and we used the wrong one for an entire pilot. Worse:
   estimating the error *indirectly* said "under 0.01%"; measuring it directly
   said **0.28%** — off by more than 10×. **Moral: writing an error down is not
   the same as fixing it, and an indirect estimate can be an order of magnitude
   wrong.**

3. **The AI corrected the human.** The reading agent found two fields the human
   annotator had marked as "not stated" — and it was right both times. The
   human had worked from a web rendering of the paper that had silently dropped
   a symbol. **Moral: check the same artefact the machine checks.**

4. **The refusal that proves the point.** Ask for "silicon, spacegroup 227" and
   it refuses — because the databases hold both ordinary silicon *and* a
   completely different 34-atom material with the same description. A tool that
   ranked and returned the top hit would have answered confidently and been
   right or wrong by luck. **Moral: measure how often you're confidently wrong,
   not how often you're right.**

---

## 8. Suggested arc (13 slides)

1. Title — the one sentence, and the reframe: *the failures are the result*
2. **The problem, in plain language** (§1) — the "bake until done" recipe
3. What's being compared, concretely (§2a)
4. Architecture I: the one-picture overview (§3.1)
5. Architecture II: four specialists, with build status (§3.2)
6. Architecture III: the control/compute line (§3.3)
7. **Live demo** (§4) — the chat session
8. **The core idea: three sources of a difference** (§5) — *build it up*
9. A real scored result, with `indeterminate` visible
10. Story: the 160× unit bug
11. Story: the refusal that proves the point
12. What's real and what isn't — honest status board
13. What this measures that nobody has measured, and what's next

If time is short, cut 10 or 11 — **never 8**.

---

## 9. Design direction

- **Tone: precise, not promotional.** The audience's instinct is to distrust
  benchmark claims. Earning that distrust deliberately is the strongest move
  available. A deck that says "we refuse to answer this" is more credible than
  one that answers everything.
- **One colour convention, held throughout**: built/measured · defined-but-not-built ·
  refused-or-blocked. Use it in the diagrams *and* in the terminal output, so
  the same colour means the same thing everywhere.
- **Real output stays monospace.** The chat session, the scores, the gate
  numbers. Don't prettify them into marketing figures — looking like a terminal
  is what makes them credible.
- **Every pilot number carries "n=1" or "n=2" in the same visual block.** Not a
  footnote. Not a later slide.
- **Plain language in headings, jargon only in the body**, and only after the
  §2 vocabulary table has introduced it.
- Two Mermaid diagrams already exist in `README.md`. Lift them rather than
  redrawing.

---

## 10. Worked example — how to ask for this

> **You:** Read `SLIDES-BRIEF.md`. Build a 13-slide deck for a mixed audience —
> materials scientists *and* non-specialists (programme managers, colleagues
> from other fields).
>
> The framing constraint in §1 is not negotiable: this is a pilot, the reading
> half is one agent of four, and every measured number comes from one or two
> papers. Any slide implying a corpus-scale result is wrong.
>
> Follow the arc in §8. Give slide 8 (§5, the three sources of a difference)
> the most design weight — it's the intellectual core and the slide that has to
> survive a skeptical question. Build it up one row at a time rather than
> showing the finished table.
>
> Specifics:
> - Slides 4–6 are the three architecture views in §3. On slide 5, agent ① must
>   be visually distinct from ②③④ — one is built, three are interfaces.
> - Slide 7 is the chat transcript from §4, monospace, unedited. Keep the
>   `· tool_name(...)` traces visible. The refusals carry the slide — let them,
>   and don't add explanatory chrome.
> - Slide 9 shows the real scored table. The word `indeterminate`, and the
>   sentence about what `informative` does *not* mean, must both be on the
>   slide — not in a footnote.
> - Use the §2 vocabulary table: plain language in headings, jargon only after
>   it's been introduced.
>
> One colour convention across the deck: built/measured, defined-but-not-built,
> refused. Terminal output stays monospace.
>
> Where a number comes from one paper, put "n=1" in the same visual block.

### What to expect back

Slide 8 is the one people ask questions about. Slide 7 is the one they
remember. Slide 12 is the one that makes them trust the other eleven.

### If the draft comes back wrong

The specific failure to check for: **slide 9 reading like "MACE is 15.76%
inaccurate."** That is the claim the entire system is designed to refuse, and
it is an easy mistake to make because the number is right there. Send it back.

### Good follow-ups

- *"Slide 8 is too dense. Make it a three-step build — one source of error at
  a time, ending with the verdict rule."*
- *"On slide 5, make the three unbuilt agents obviously unbuilt. Someone should
  see it at a glance without reading a legend."*
- *"Slide 2 still assumes I know what DFT is. Rewrite it for someone who
  doesn't, using the recipe analogy."*
- *"Add the extraction speed problem — 10 minutes per paper — as its own slide
  before the closing one. Frame it as the next problem, not a caveat."*

---

## 11. Source material in this repo

| what | where |
|---|---|
| Both Mermaid diagrams, quick start, the chat demo | `README.md` |
| Cold-start orientation for a new session | `CONTEXT.md` |
| Honest done / not-done breakdown | `STATUS.md` |
| Full design; the § numbers referenced throughout | `PLAN.md` |
| **Slide-by-slide source: the reading half, one paper, field by field** | **`slides/ekuma2012-srtio3-extraction.md`** |
| **Slide-by-slide source: what MACE predicted, both papers, real numbers** | **`slides/mace-results.md`** |
| The reading agent's first run, with its five lessons | `NOTES/agent1-first-extraction.md` |
| The same walkthrough in prose, paper-quote vs model-output | `NOTES/extraction-walkthrough.md` |
| The ordinary-paper trace, and why it was refused | `NOTES/m05-vertical-slice.md` |
| Why the structure resolver refuses | `NOTES/optimade-resolver.md` |
| The AI service: models, vision test, speed problem | `NOTES/llm-inference.md` |
| Supercomputer runs: what worked, what didn't | `NOTES/slurm-log.md` |
| Real scored reports | `report/m05-volsym/quick.md` |
| The hand annotation, including its own corrections | `gold/papers/ekuma2012-srtio3.md` |
