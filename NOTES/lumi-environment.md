# LUMI environment: cotainr vs. lumi-container-wrapper, and the image identifier

**Status: not yet started.** PLAN.md S7 M0-A. This session has no SSH access
to LUMI (verified: `ssh lumi` fails to resolve, no LUMI host in
`~/.ssh/config`), so none of M0-A has actually run. This note records what
M0-A must fill in and the decision it must make, per PLAN.md S5.7.

## Decision to make here

cotainr (`bootstrap/lumi.sh`, layering `env/litbench-rocm.yml` onto a LAIF
base image) vs. `lumi-container-wrapper` (Tykky, PATH-wrapper ergonomics).
PLAN.md S5.7 defaults to cotainr and treats Tykky as the fallback "if driving
singularity exec in every job script proves unpleasant." Confirm or
overturn once M0-A actually runs `bootstrap/lumi.sh` on LUMI.

## Facts to record once M0-A runs

- Exact LAIF base image tag used (`LITBENCH_LAIF_BASE_IMAGE` in
  `bootstrap/lumi.sh`) -- "latest" is not reproducible; pin the
  timestamped tag per PLAN.md S5.7.
- The resulting image identifier (base tag + env-file hash, printed by
  `bootstrap/lumi.sh`) -- this is what goes into every provenance record
  (PLAN.md S5.5) and the potentials registry.
- `/project` file count after install, via `lumi-workspaces` -- must be in
  the thousands, not hundreds of thousands (PLAN.md S5.6's 100k-file
  limit). If it isn't, the packaging is wrong.

## What depends on this note

`site/lumi.yaml`'s `container_path` and `NOTES/venv-vs-container.md` both
assume this decision is made; `execute/jobgen.py`'s generated sbatch scripts
call `singularity exec` directly, which is consistent with cotainr but would
need adjusting if Tykky is chosen instead (Tykky's PATH-wrapper approach
doesn't need an explicit `singularity exec` in the job script).
