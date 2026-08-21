# Gold set selection criteria

PLAN.md S7 M1: "Record selection criteria in gold/CRITERIA.md so the sample
isn't quietly cherry-picked toward easy cases."

## Constraints (all must hold for a paper to be selected)

- Open access (the corpus must be legally batch-processable -- check what
  LeMat-Synth-Papers on HuggingFace already covers before scraping anything,
  PLAN.md S9).
- Crystalline inorganic solid (PLAN.md S1 scope).
- PBE or PBE+U functional (PLAN.md S1 scope).
- Reports at least one in-scope observable: lattice parameters, bulk
  modulus/elastic constants, formation energy per atom, or phonon
  frequencies at high-symmetry points.

## Diversity requirements across the 40-paper sample

- At least 4 different journals.
- At least a 10-year publication date range.
- PLAN.md S9 (open question): deliberately include a few systems studied by
  more than one independent paper in the sample, so the gold set can itself
  inform score/metrics.py's tolerance bands (currently placeholders).

## Pilot scale: one paper, not forty

M1's 40-paper sample is the milestone target. **This is a pilot**, and the
first paper is worth more than the next thirty-nine: it is what says whether
the annotation schema survives contact with an ordinary paper at all.

### Annotated so far

| paper | outcome | note |
|---|---|---|
| `papers/ekuma2012-srtio3.md` — Ekuma et al., SrTiO3, arXiv:1203.4892 | `functional_out_of_distribution` | PW91, not PBE |

**Selected before being read.** An unfiltered relevance search of
`cond-mat.mtrl-sci` for "bulk modulus" + "lattice constant", first suitable
hit taken. Judging a paper only after committing to it is the only way this
sample stays honest; picking papers litbench happens to handle would make the
`missing`-per-field distribution — M6's headline deliverable — meaningless.

### What one paper already changed

It failed the PBE/PBE+U constraint above. That is **not a mis-selection**: it
is the first measurement, and it says something the exemplary paper could not.
`functional_out_of_distribution` is one of S7 M5's four headline outcomes, and
until this annotation existed **nothing in litbench ever assigned one**. See
`NOTES/m05-vertical-slice.md` Part 2 for the five defects it surfaced.

The constraint stays as written. A paper that violates it is recorded with
its outcome rather than discarded — discarding it would bias the very
distribution the gold set exists to measure (S8).

### Still to do

Fill out toward 40 for M1, keeping the diversity requirements above, and
report the distribution of `missing` per field and of structure resolution
paths. One paper is not a distribution.
