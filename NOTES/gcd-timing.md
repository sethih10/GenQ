# Measured: MI250X GCD cost, and the redone sweep-cost estimate

**Status: measured 2026-08-20/21.** PLAN.md S7 M0-C step 4 and S9's open
question. This is the number that gates M6 scope, and S5.8 is explicit that a
CUDA-derived one would not have counted:

> "Losing cuEquivariance is a throughput fact, not a correctness one. It does
> not threaten the science, but it does invalidate any GPU-hour estimate taken
> from CUDA benchmarks. The S9 sweep-cost estimate must be redone with measured
> MI250X numbers before we commit to a corpus size."

## The measurement

One MACE `mace-mp-0` equation-of-state evaluation, 8-atom Si diamond cell,
float64, `enable_cueq=False`, one MI250X GCD on `dev-g`, inside
`litbench-rocm.sif`:

| what | wall time |
|---|---:|
| A lone point in its own job (M0-C step 4, first measurement) | **14.2 s** |
| First point of a batch — pays for loading MACE | **18.4 s** |
| **Every subsequent point in the same batch** | **0.2–0.5 s** |
| A 9-point OFAT sweep, one batched task | **21.4 s** (2.4 s/point average) |
| Slurm job total including container start | 44 s |

## The finding: batching is worth ~35x on the marginal point

This is the single most consequential number M0-C produced, and it settles
S5.2's argument with a measurement rather than an assertion:

> "Naive mapping is one sweep point → one job. […] **Correct mapping: One array
> task = one GPU = a *batch* of sweep points.**"

Loading the model dominates a small-cell EOS completely: 18.4 s to load, then
0.4 s per evaluation. One array task per sweep point pays that load cost once
per point. Batched, it is paid once per task. For a 9-point sweep that is 21 s
instead of ~128 s of compute — before counting nine separate queue waits, which
in practice dwarf both.

The corollary is that **our per-point cost is dominated by model loading, not
by physics**, at this system size. That will stop being true for a large phonon
supercell, and the crossover is worth measuring before M5 bins tasks by cost
(S5.2: "Do not build it until M5 — measure first").

## The redone S9 estimate

Using the marginal in-batch cost (0.4 s) for points after the first, and the
OFAT design (`sensitivity/sweep.py`) at 9 points per spec for a fully
unspecified EOS paper:

| corpus | specs x potentials | evaluations | GCD-hours | % of the 5000-hour allocation |
|---|---:|---:|---:|---:|
| M1 gold set | 40 x 1 | 360 | 0.2 | <0.1% |
| M6 target | 400 x 2 | 7200 | ~4.8 | 0.1% |
| M6, exhaustive grid instead of OFAT | 400 x 2 (144 pts) | 115 200 | ~77 | 1.5% |

Against the real allocation — 5000 GPU-hours, 107 used at M0 — **even the
exhaustive-grid variant fits comfortably.** So the honest answer to S9's "does
the M6 corpus size fit inside the allocation?" is: yes, by two orders of
magnitude, for static observables on small cells.

**Do not over-read this.** Three caveats, all of which move the number up:

1. It is for 2-to-8-atom cubic cells. A phonon supercell at 3x3x3 is ~200 atoms
   and the cost is superlinear in that.
2. It counts GCD-time, not queue time. At corpus scale, fair-share and queue
   waits are the real constraint, not the allocation — which is another
   argument for batching, since it cuts job count rather than compute.
3. It assumes every spec resolves. The whole premise of the project is that
   many will not, and an unresolvable spec costs extraction effort but no GCD
   time — so this over-estimates compute and says nothing about the effort that
   actually dominates.

## Consequence: OFAT, not an exhaustive grid

S9 left the design open — "decide between an exhaustive grid,
one-factor-at-a-time, or a screening design". Both fit the allocation, so cost
did not decide it. What decided it is that S4.4 asks for the spread of *each*
uncertain field ("vary each missing/uncertain field, run across the plausible
range, record the spread"), and S4.6 needs a protocol *bound* — how far our own
choices could have moved the number. The widest single-factor excursion answers
that; the exhaustive grid additionally measures interactions between protocol
knobs, which is a real thing to want but not the thing being bounded.

`build_sweep_grid(..., design="grid")` remains available for when a specific
interaction is suspected. Say so when reporting one.

## What the first real sweep showed

From `report/quick.md`, 9 OFAT points on Si diamond with mace-mp-0:

| observable | range as % of mean |
|---|---:|
| V0 | 0.01% |
| B0 | 0.15% |
| **B1** | **5.21%** |

V₀ is essentially protocol-insensitive; B₁ is not, and moves at the 5% level
with the fit form and volume range alone. That is exactly S4.1's warning ("fit
form alone moves B₀ at the percent level") showing up in data, and it means any
published B₁ comparison needs the protocol bound attached or it is
uninterpretable. Worth carrying into M5's tolerance-band decision: these three
observables do not deserve the same band.
