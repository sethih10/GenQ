# The OPTIMADE structure resolver (M3, step 1)

**Status: built and live.** PLAN.md S7 M3, measured against Materials Project
and Alexandria on 2026-08-21 from a LUMI login node.

M3 is the milestone PLAN.md calls "the highest-risk component" and says "caps
the ceiling of the entire project". Its acceptance criterion is not accuracy:

> "report top-1 accuracy, refusal rate, and — the number that actually matters
> — **wrong-answer rate**, i.e. confidently returning the wrong structure.
> Target: wrong-answer rate under 5%, even at the cost of a high refusal rate."

Every decision below follows from that sentence.

## The rule

1. Query each provider on the reduced formula.
2. **Recompute each candidate's spacegroup locally**, with our own `symprec`.
3. Group with `StructureMatcher`, then check each group agrees about the
   *number being benchmarked*, not just the prototype.
4. One surviving group → return it.
5. More than one → discriminate with the paper's own stated lattice parameter
   or V₀, and **only** if exactly one group agrees within tolerance. Zero
   agreeing is a refusal. Two agreeing is a refusal.

**Nothing is ranked and taken as top-1.** Ranking produces an answer for every
query, which is precisely the behaviour that drives wrong-answer rate up.

## Four things that were not obvious until it was running

### 1. `StructureMatcher` defaults to `scale=True`, and that is a wrong-answer generator

Volume is normalised before comparison, so diamond Si at 5.43 Å and diamond Si
at 6.00 Å come back as *the same structure*. For "is this the same prototype?"
that is the right default. For us the lattice constant and V₀ **are the
quantities being benchmarked**, so two candidates differing by an 11% volume
scale are two different answers to the question the paper asked — and the
matcher would have handed back whichever sorted first.

Set `scale=False`. Found by a test with a fake provider, not by reasoning.

### 2. Matching as "one structure" is not the same as agreeing on the number

Even with `scale=False`, the default tolerances (`ltol=0.2`, `stol=0.3`) are
generous: two rocksalt cells 0.7% apart in lattice constant are one group. But
0.7% in V₀ is the same size as the deviation being measured — M0.5's Si V₀
landed at −0.78% — so picking a group member would inject an error of order
the signal, and S4.6 would charge it to the model.

So after grouping, the volume-per-atom spread *within* each group is checked
against the same tolerance. A group whose members disagree about the number
being benchmarked is not one answer, and gets split back apart.

### 3. Providers disagree about what is filterable, and silence is dangerous

Measured:

| provider | `chemical_formula_reduced` in a filter | `elements HAS ALL` + `nelements` |
|---|---|---|
| Materials Project | accepted | accepted |
| Alexandria | **HTTP 400** — "only available in responses, not in filter/sort" | accepted |

`chemical_formula_hill` and `chemical_formula_anonymous` are refused by
Alexandria too. Only OPTIMADE's mandatory-filterable subset works everywhere.

The client therefore tries the precise filter, falls back to the portable one
on a 400, and screens stoichiometry locally (the portable filter is a superset
query — asking for Na–Cl binaries returns Na₃Cl and NaCl₃ as well). It records
which filter each provider actually ran.

Hardcoding the precise filter — the obvious implementation — would have made
Alexandria contribute nothing while looking exactly like a provider with
nothing to contribute. **A provider that fails is reported, never skipped**,
and truncation (`more_data_available` with no cursor) is treated the same way,
because "only one candidate matched" is worthless if we only looked at the
first twenty.

The incompleteness travels with the answer: `DatabaseCandidate.report` carries
it into provenance, so "resolved to mp-149" and "resolved to mp-149 while
Alexandria was returning 500s" stay distinguishable. Alexandria genuinely does
return HTTP 500 for `elements HAS ALL "Si" AND nelements=1` — a real, current,
reproducible provider fault, and exactly the case this design exists for.

### 4. The refusal is not hypothetical — Si is the demonstration

```
Si, spacegroup 227, no lattice parameter  ->  REFUSED
  mp:mp-149     2 atoms,  a=5.4437 A     (diamond silicon)
  mp:mp-16220   34 atoms, a=14.6771 A    (a clathrate)
```

Same formula, same spacegroup, different material. Adding the paper's stated
`a = 5.431 Å` resolves it to mp-149 (0.23% from the DFT-relaxed value). A
resolver that ranked would have answered confidently, and would have been
right or wrong depending on which one MP happened to list first.

## What is deliberately not here

- **Materials Project's own API (`mp-api`).** Not needed: MP's OPTIMADE
  endpoint answers these queries without a key. One code path, one set of
  semantics, and no credential to leak onto a compute node.
- **COD.** Configured but off by default. It holds *experimental* structures,
  which are genuinely useful when a paper cites an experimental lattice
  constant and genuinely misleading when mixed into a DFT-relaxed candidate
  pool.
- **Fuzzy or nearest-match fallback.** See the rule above.

## The S5.1 boundary

This module makes network calls, so it is control plane only.
`structure_from_spec` defaults `allow_network=False` and raises
`NetworkNotPermitted` otherwise — not ceremony, because that function is
reachable from code that also runs on the compute plane, where a network call
is a bug by definition. A task that crossed the line already carries its CIF.

## Tests

`tests/test_optimade.py`. The refusal rules are asserted offline against a
fake provider (deterministic, no outage can turn them red); the same rules are
asserted live under `-m network`, which `make test-network` runs and
`make test` deliberately does not.
