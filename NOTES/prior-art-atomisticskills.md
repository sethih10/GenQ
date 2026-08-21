# Prior art: learningmatter-mit/AtomisticSkills

**Status: surveyed 2026-08-21. Decision: mine it, do not depend on it.**

`https://github.com/learningmatter-mit/AtomisticSkills` (MIT) is the closest
public thing to what litbench's run half does: a Workflows → Skills → Tools
hierarchy exposing atomistic calculations to AI coding agents through MCP
servers, with `.agents/skills/<name>/SKILL.md` as the extension surface. It
overlaps us on `mat-equation-of-state`, `mat-elasticity`, `mat-phonon`,
`mat-elemental-energies`, `general-property-units`, `mat-db-optimade` and
`general-plot-digitizer` — which is most of PLAN.md S3's `compile/`,
`resolve/` and `validate/` modules.

**Why not depend on it.** Their unit of work is "run this calculation"; ours is
"decide whether a published number can be re-run at all, and if it can, bound
the three error sources separately" (S4.6). Their skills have no equivalent of
`BenchmarkSpec`'s `SourceTag`, no protocol lock, no sensitivity sweep, and — see
below — no acceptance criteria. Taking a dependency would buy calculation
wrappers we already have via matcalc, and cost us the schema that everything
downstream of S0 depends on.

## The three findings worth having

### 1. The volumetric-vs-linear strain conflation is ecosystem-wide

`mat-equation-of-state` documents `--max_abs_strain 0.1` as *"±10% volumetric
strain"*. matcalc's `EOSCalc` applies `max_abs_strain` as a **linear** strain
and scales volume by `(1+e)³` — so 0.1 is really a +33% volume window, not
+10%. matcalc's own docstring makes the same slip.

We had the identical bug, and fixing it took two passes.

**First pass:** convert explicitly in `volume_range_pct_to_linear_strain`, and
record the *achieved* volume ratios per run rather than the nominal ones. That
made the window honest — it did not make it right. The scan was still
symmetric in linear strain and therefore asymmetric in volume (+6.00% /
−5.77% for a nominal ±6%), so a paper stating a ±6% *volume* range was still
not being matched.

**Second pass (2026-08-21):** drive the scan ourselves.
`compile/runner.py::energy_volume_curve` chooses the volumes, so
`eos_scan_symmetry="volume"` hits a stated window exactly, and
`"linear_strain"` reproduces `EOSCalc`'s asymmetric one for papers whose
protocol was that — because silently "fixing" someone else's protocol is the
same class of error as failing to match it. Verified on hardware:
`requested +6.000%/-6.000%  achieved +6.000%/-6.000%`.

Worth recording the gap between the passes. After the first pass the error was
*documented*, which felt like having dealt with it, and it was bounded
indirectly at "far below 0.01%" via the sensitivity to `volume_range_pct`.
Measured directly it is 0.015% on B₀ and **0.28% on B₁** — B₁ being a shape
parameter of the E(V) curve, which is exactly what a width proxy cannot see.
Documenting an error is not the same as fixing it, and bounding one through a
proxy can be off by an order of magnitude.

This raises how loudly it deserves documenting. S4.1 says the volume range is a
setting that "must be matched" and that getting it wrong moves B₀ at the
percent level. If two independent implementations and the upstream library all
conflate the two, then **any** literature comparison of EOS volume ranges is
suspect until the convention is checked — which is a finding about the
literature, i.e. the sort of thing M6 exists to report.

### 2. They match MLIPs across the reference subtraction — and skip MP corrections

`mat-elemental-energies` maintains a precomputed database of elemental
ground-state energies, **one set per MLIP** (36 variants), in eV/atom, with
structures queried from Materials Project to guarantee true ground states.

The MLIP-matching is the same rule as S4.2's "elemental reference states are
always recomputed with the *same* MLIP", arrived at independently. Encouraging.

But their docs make **no mention of MP-convention fitted elemental
corrections**, which S4.2 names explicitly as the trap:

> "MP-convention formation energies use fitted elemental corrections that a raw
> MLIP total-energy difference does not reproduce — if the paper used them, the
> comparison needs the same correction applied or it is not a comparison."

So a formation energy from their pipeline compared against an MP-convention
published value is off by the correction, silently. This is a genuine gap in
the prior art and a point where litbench is doing something they are not —
worth stating plainly if any of this is written up.

**Worth stealing:** the precomputed-per-MLIP reference cache. `compile/
references.py` currently recomputes on demand, which is correct but wasteful at
corpus scale. A cache keyed on (element, potential, protocol) would be a pure
win, *provided* the invariant stays enforced rather than assumed — the current
`ReferenceMismatchError` check must run against the cached entry, not be
skipped because it came from a cache.

### 3. Their skills carry no acceptance criteria

`mat-equation-of-state` specifies defaults (11 points, ±10% strain, `fmax` 0.1
eV/Å, relax at each point) but states no validation procedure, no tolerance,
and no comparison benchmark. It notes only that "EOS is less sensitive to force
accuracy" than phonons.

That is the difference between a calculation wrapper and a benchmark. Every
litbench milestone has a hard acceptance criterion (S7), the run stage exists
specifically to keep three error sources separable (S4.6), and S8 forbids a
number without an error bar and an attribution. Their defaults are a useful
second opinion on ours — theirs relax at every strain point with a loose
`fmax=0.1`, ours uses `fmax=0.01` — but the numbers they produce are not
scored against anything, so the comparison stops there.

## Ideas noted for later, not acted on

- **`general-property-units`** — worth reading properly before M2 finalises the
  canonical table, specifically for how they handle per-atom vs per-formula-unit.
  We define `atom` and `f_u` as distinct dimensionless units in
  `validate/units.py` precisely so the two cannot silently interconvert.
- **`mat-db-optimade`** — read before building M3's resolver. The question that
  matters is whether they refuse on ambiguity or pick a top hit; S7 M3 makes
  refusal mandatory ("wrong-answer rate under 5%, even at the cost of a high
  refusal rate"), and if they pick, their query patterns are still reusable but
  their ranking is not.
- **`general-plot-digitizer`** — PLAN.md S3 lists `resolve/digitize.py` as
  Phase 2. When that starts, look here first rather than writing one.
- **The SKILL.md layout itself** — a self-documenting folder per capability is
  close to what `agents/<name>/` already does per S4.7.1. No change proposed;
  noted as convergent design.

## What was not checked

Only the SKILL.md documentation was read, not their implementations, and none
of it was run. Finding 2's "no MP corrections" is therefore a statement about
what their docs say, not proof that no correction exists in their code. Before
that claim is repeated anywhere public it needs verifying against the source.
