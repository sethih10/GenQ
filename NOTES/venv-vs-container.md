# Decision: container on the compute plane, venv on the control plane

**Decided:** PLAN.md S5.7. Not a per-site split (see NOTES/single-site.md --
there is only one site) but a per-*plane* one:

- **Compute plane (LUMI, ROCm):** Apptainer `.sif`, built by `cotainr`
  (`bootstrap/lumi.sh`), no exceptions. Forced by two independent facts,
  not merely preferred: (1) reproducibility -- a number needs to trace back
  to a specific, checksummable image; (2) PLAN.md S5.6's 100k-file limit on
  `/project` makes an actual conda/pip environment on LUMI's Lustre
  filesystem a non-starter regardless of preference.
- **Control plane (login node, or this Triton dev environment):** plain
  `uv`/venv, via `pyproject.toml`. No file-count constraint applies here in
  the same way, and iteration speed matters more than byte-identical
  reproducibility for code that produces no reported number itself.

**The dividing line:** "does this environment produce a number that gets
reported." If yes, it is the container.

**Status:** the control-plane half is implemented and working (this repo's
`pyproject.toml` + `uv sync`, exercised in this session on Triton). The
compute-plane half (`bootstrap/lumi.sh`) is written but not yet run -- no
LUMI access from this session, see NOTES/lumi-environment.md.
