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

## Not yet done

Selection has not started. This file records the criteria the selection
must satisfy, per PLAN.md S7 M1 step 1 -- it is not the selection itself.
Fill `gold/papers.csv` (or equivalent) and this file's changelog once
selection begins.
