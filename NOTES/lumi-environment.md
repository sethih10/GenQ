# LUMI environment: how the compute image is built, and its identifier

**Status: done.** PLAN.md S7 M0-A, executed on `uan01` (a LUMI login node),
project `project_462001520`, 2026-08-20.

## The decision: neither cotainr nor Tykky — layer into the LAIF image's own venv

PLAN.md S5.7 framed this as cotainr (the default) vs. `lumi-container-wrapper`
(Tykky, the fallback). **Both were rejected**, for a reason that only becomes
visible once you look inside the LAIF base image — and the reason matters more
than the choice does.

The LUMI AI Factory `lumi-multitorch-torch-*` image does not put PyTorch in a
system Python. It ships a virtualenv at **`/opt/venv`** (Python 3.12.3) with
`torch 2.10.0+rocm7.0` inside it. cotainr, given `--base-image`, installs a
*conda* environment alongside that venv. The conda Python would not see the
base image's torch at all — so `pip install mace-torch` inside it resolves
`torch` from PyPI, which is a **CUDA** wheel.

That is precisely the failure S5.7 warns about:

> "a stray `+cu121` pin produces an image that fails at runtime on a compute
> node rather than at build time"

except worse, because nothing in the env file would have named CUDA. It would
arrive as a transitive dependency of the one potential the whole project is
staked on. Tykky has the same problem for the same reason.

**What we do instead:** `singularity build` with PRoot, layering
`env/litbench-rocm.txt` into `/opt/venv` itself (`bootstrap/litbench-rocm.def`,
driven by `bootstrap/lumi.sh`). Verified at M0-A: pip resolves MACE, matcalc,
torch-sim, pymatgen, ase, phonopy and matgl against the base image's torch
**without reinstalling torch**, and the def file asserts
`torch.version.hip is not None and torch.version.cuda is None` at build time,
so a CUDA wheel can never reach a compute node silently.

PRoot rather than `--fakeroot` because LUMI login nodes have user namespaces
disabled — verified: `singularity exec --fakeroot` fails with "maximum number
of user namespaces exceeded". S5.7 already anticipated this ("for a `.def`-file
build use `module load CrayEnv PRoot`").

**Consequence for the rule as CLAUDE.md states it:** "missing package → edit
`env/litbench-rocm.yml`" now reads `env/litbench-rocm.txt`. The conda YAML was
deleted rather than kept as a fallback, because S5.7's own warning is that the
failure mode is "drifting between them and not knowing which produced a given
number".

## Recorded facts (M0-A)

| | |
|---|---|
| Base image | `/appl/local/laifs/containers/lumi-multitorch-u24r70f21m50t210-20260807_115122/lumi-multitorch-torch-u24r70f21m50t210-20260807_115122.sif` |
| Base contents | Python 3.12.3, `torch 2.10.0+rocm7.0` (HIP 7.0.51831), venv at `/opt/venv` |
| Build tool | `singularity build` + PRoot 5.4.0 (`module load CrayEnv PRoot`) |
| Image size | 12.98 GB |
| Lock file | `env/litbench-rocm.lock.txt`, from `pip freeze` inside the built image |

The identifier is `<base tag>+<first 16 hex of sha256(env/litbench-rocm.txt)>`,
per S5.7. It is recorded in `site/lumi.yaml` as `image_identifier` and reaches
every provenance record via `LITBENCH_IMAGE_IDENTIFIER`.

### Image identifier log

| identifier | built | change | gate re-run |
|---|---|---|---|
| `…20260807_115122+652f8e448af68d2e` | 2026-08-20 | initial M0-A build | yes — see `NOTES/rocm-compat.md` |
| `…20260807_115122+5117956050b97387` | 2026-08-21 | added `pytest` so the image can run `tests/` itself (S4.5, S5.8) | yes |

**A rebuild changes the identifier**, which is the point: S5.8 makes
`make check-site` a regression test on "every image rebuild", so a new
identifier means the gate is re-run before that image produces a reportable
number. Both rows above were gated; a row without a gate re-run would mean the
image is not usable for reportable work.

## The `/project` file-count check (M0-A step 4)

S5.6's 100k-file limit is the constraint that dictated container-first
packaging. After installing:

```
/project/project_462001520: block quota  24.2% used (12.09 GiB of 50 GiB)
                            file quota    0.0% used (4 of 100k)
```

**Four files.** Not thousands, not hundreds of thousands. A plain conda tree
for this stack would have been tens of thousands at least. The check passes
with a margin that makes the argument concrete rather than theoretical.

Two operational consequences:

- The control-plane dev venv goes on **`/scratch`**, not `/project`. `uv sync`
  with pymatgen is ~3k files; putting it beside the image would spend 3% of the
  file quota on something that produces no reportable number — the wrong side
  of `NOTES/venv-vs-container.md`'s dividing line.
- `bootstrap/lumi.sh` points `SINGULARITY_TMPDIR` at scratch too. PRoot unpacks
  the base image into a ~40 GB sandbox of many small files; on `/project` that
  alone would blow the quota mid-build.

## Gotchas worth knowing before repeating this

- **LUMI's system `python3.11` has no `sqlite3`**, so `uv sync` against it
  yields a venv where `import pymatgen` dies inside `maggroups.py`. Use a
  uv-managed interpreter: `uv sync --managed-python --python 3.12`.
  `litbench doctor` checks this first, because it is the first thing that
  breaks on a fresh account.
- **`/users/$USER` is a symlink into `/pfs/lustrepN/users/$USER`**, and the two
  spellings are not interchangeable inside a container: singularity resolves a
  bind's source but creates its destination literally. `execute/jobgen.py` binds
  both; without that, a manifest recording one spelling while the job binds the
  other fails with a confusing "structure_path does not exist on the compute
  plane".
- **`singularity build` refuses to overwrite an existing target.** `lumi.sh`
  builds to `<image>.sif.new` and moves it into place, so a failed rebuild never
  destroys the image that already-queued jobs are about to `exec`.
- A build takes roughly 90 minutes, most of it PRoot unpacking and repacking
  ~13 GB. Budget for that before deciding a package is worth adding.

## What depends on this note

`site/lumi.yaml`'s `container_path`, `container_python`
(`/opt/venv/bin/python` — a LAIF-specific path that S5.6 forbids in `src/`, so
it lives in the site YAML) and `image_identifier`;
`NOTES/venv-vs-container.md`; and every provenance record.
