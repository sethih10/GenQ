# litbench

Paper -> MLIP benchmark agent. Full design in [PLAN.md](PLAN.md); this file
is just install + what currently works.

## Install (control plane -- any machine)

```bash
uv sync --extra resolve --extra dev
uv run pytest -q
```

That's the whole control-plane install story: `pydantic`, `pint`, structure
resolution (`pymatgen`/`ase`), and the CLI. No torch, no MLIP packages --
those live in `env/litbench-rocm.yml` and only ever run inside the LUMI
container (PLAN.md S5.1/S5.7).

## Install (compute plane -- LUMI only)

Not runnable from anywhere but a LUMI login node with a project allocation.

```bash
export LITBENCH_PROJECT_ROOT=/project/<your-project>/litbench
export LITBENCH_LAIF_BASE_IMAGE=/appl/local/laifs/containers/lumi-multitorch-torch-<tag>.sif
make site-lumi
```

See `bootstrap/lumi.sh` and PLAN.md S5.7 for what this does and why. Fill in
`site/lumi.yaml`'s `account`/paths with your real project ID first.

## What's implemented vs. stubbed

Implemented and tested (control plane, no LUMI/API keys needed):
schema/validation (`schema/`, `validate/`), cubic prototype structure
generation (`resolve/`), protocol lock + sensitivity sweep grid
(`compile/protocol.py`, `sensitivity/sweep.py`), the reference-energy
invariant (`compile/references.py`), the manifest/jobgen/state machinery
including the `small-g`/`standard-g` partition guardrail (`execute/`), and
scoring/attribution (`score/`).

Interface-only, pending M0 (needs the LeMat-Synth fork/depend decision, see
`NOTES/lemat-integration.md`, and LLM API keys): the four extraction agents
described in PLAN.md S4.7. Each is split contract/implementation
(`NOTES/agent-layout.md`) -- the `Protocol` each satisfies lives in
`extract/`/`validate/critic.py`, and its (currently stubbed) implementation
lives in its own folder under `agents/` (`agents/text_extractor/`,
`agents/vlm_extractor/`, `agents/critic/`, `agents/localizer/`), where its
prompts and per-agent eval script will go once M4 starts.

Not runnable from this environment (needs LUMI, PLAN.md S7 M0-A/B/C): the
actual container build, the ROCm compatibility gate against a real
calculator, and Slurm submission. `bootstrap/check_site.py`'s comparison
logic is unit-tested against synthetic data independently of this.

## CLI

```bash
litbench review specs/some-spec.yaml     # PLAN.md S6.2 review gate
litbench jobgen manifest.json --site site/lumi.yaml --potential mace-mp-0 \
    --workflow equation_of_state --out job.sbatch   # writes, does not submit
litbench score results.json --out report/
```
