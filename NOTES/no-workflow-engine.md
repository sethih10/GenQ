# Decision: no workflow engine in v0

**Decided:** PLAN.md S5.3. No Parsl, FireWorks, Covalent, or AiiDA.

**Why:** the DAG is shallow and embarrassingly parallel --

```
resolve (control plane) -> sweep array (sbatch --array) -> collect (afterok) -> score (control plane)
```

That's a job array plus one dependency. A workflow engine buys a daemon, a
database, and a debugging surface in exchange for nothing at this shape.
Static sbatch scripts (execute/jobgen.py) plus a content-hashed manifest
(execute/manifest.py) and a thin state machine (execute/state.py) are
sufficient and are what's implemented.

**Revisit trigger:** if the DAG ever grows conditional branches or
multi-stage feedback -- e.g. a Phase 3 active-learning loop that feeds back
into DFT -- the upgrade path is **Snakemake** (file-based, resumable, native
Slurm executor), not AiiDA, unless full provenance tracking becomes a
publication requirement in its own right (AiiDA's actual strength).

**Status as of this writing:** not revisited. No conditional branches or
feedback loops exist in the current scope (v0 through M6, PLAN.md S1/S7).
