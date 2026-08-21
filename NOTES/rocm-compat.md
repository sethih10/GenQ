# ROCm compatibility matrix

**Status: MACE passed. M0-B is cleared.** PLAN.md S5.8 / S7 M0-B, run on LUMI
`dev-g` (one MI250X GCD) from `litbench-rocm.sif`, 2026-08-20.

PLAN.md called this "the step the project is staked on". It is now answered:
MACE on ROCm agrees with the CPU reference **to machine precision** — eleven
orders of magnitude inside the tolerance we set. The single point of failure
S5.8 knowingly accepted did not materialise.

## The required potential

| potential | rocm_status | max ΔE (eV/atom) | max ΔF (eV/Å) | verdict |
|---|---|---|---|---|
| **MACE `mace-mp-0` medium-2023-12-03** | **passed** | **8.9e-16** | **1.9e-15** | required (S5.8); M0-B cleared |

Tolerances required by S5.8: 1e-4 eV/atom, 1e-3 eV/Å. Per structure:

| structure | atoms | ΔE (eV/atom) | max ΔF (eV/Å) |
|---|---:|---:|---:|
| Si-diamond | 8 | 0.0 | 1.94e-15 |
| Cu-fcc | 4 | 8.88e-16 | 4.44e-16 |
| NaCl-rocksalt | 8 | 0.0 | 1.38e-15 |

Conditions, all of which matter:

- **float64 on both legs**, per S5.8 — "otherwise fp32 non-associativity
  produces disagreements at roughly the tolerance we care about, and we will
  spend a day chasing a rounding artifact instead of a ROCm bug."
- **Both legs in one process, in the same container**: CPU reference vs. one
  MI250X GCD, same weights file, same code path. S5.8 permits this ("the CPU
  side of a `dev-g` node") and it is the cleanest form of the experiment — the
  only variable left is the kernel.
- `enable_cueq=False`. cuEquivariance is CUDA-only; `execute/calculator.py`
  refuses the combination outright rather than letting it fail at runtime.
- Weights sha256
  `01bfe22100139f424713cf921144e5509cbe353d67aa9fa1be9c6e1e0ed35845`, verified
  before the calculator is built, not merely recorded.

**Structures are deliberately rattled** (seeded, 0.05 Å) before evaluation. A
perfect cubic crystal has zero forces on every atom by symmetry, so the force
half of the gate would have compared zero against zero and passed vacuously.
Rattling produces forces of 0.19–0.90 eV/Å, so the 1e-3 eV/Å tolerance is
actually exercised. The lattice constants are conventional textbook values used
only as gate inputs — nothing here is ever compared against a published number,
so no claim rests on them.

Raw output: `NOTES/data/check-site.json`. Reproduce with `make check-site`.

## Opportunistic potentials (S5.8: attempted, recorded, never blocking)

| potential | status | finding |
|---|---|---|
| matgl 4.0.3 | installed, ungated | Resolves cleanly alongside `mace-torch` and pulls `torch-geometric 2.8` — the pure-Python PyG core, **no compiled `torch-scatter`/`torch-sparse`** — so the `pyg-rocm-build` wheels S2 flagged as possibly needed are not needed. In the image; not yet put through the gate. |
| **fairchem-core** | **not attemptable in this image** | Two independent blockers, both verified. (1) It **conflicts with `mace-torch` at the resolver level** — pip reports `ResolutionImpossible` for every fairchem-core from 1.0.0 to 2.22.0 against `mace-torch` — so it cannot share this image at all. (2) Installed *alone* it pins **`torch==2.13.0` from PyPI** and drags in the entire `nvidia-cu13` stack (`nvidia-cublas`, `nvidia-cudnn-cu13`, `nvidia-nccl-cu13`, `cuda-toolkit`, …) — the exact CUDA-wheel failure S5.7 warns about. |
| SevenNet / ORB / MatterSim | not attempted | Timeboxed out. None blocks anything (S5.8). |

**This changes S5.8's fallback list in a way worth flagging.** That list names
"try the next potential in the table (**fairchem v2 first, being the cleanest
pure-torch install**)" as fallback #2. The premise is wrong: on a ROCm base
fairchem v2 is the *least* clean install of the set, because it pins a CUDA
torch. Had MACE failed, matgl — not fairchem — would have been the right second
candidate. Nothing turns on this now, but the fallback list should be corrected
before anyone leans on it, which is exactly the situation S5.8 wrote it down in
advance to avoid.

Attempting fairchem at all would need its own image built against the ROCm
torch index, plus `--no-deps` or an index override to stop the CUDA pull. That
is real work, not a `pip install`, and it is opportunistic — so it is recorded
here and not done.

## What this note is for

S5.8: "That note is a genuine secondary contribution — the ROCm status of the
MLIP ecosystem is not written down anywhere public." The two findings that
earn that description are the fairchem CUDA pin and the matgl PyG-core result.
The MACE row is the one the project needed.

## What the gate cannot catch

S5.8 again: "a bug in a dependency shared by both legs." CPU and GCD agreeing
to 1e-15 says the ROCm kernels are right. It says nothing about whether MACE
itself is right. That is what the S4.5 positive controls are for, and they
compare against externally known values rather than against ourselves.

They are **not yet filled in**: `sensitivity/controls.py` still has
`reference_value=None`, deliberately, until a citable Matbench Discovery entry
is recorded. Until then no model-error claim is supportable, and the gate
passing must not be read as one.


---

## matgl / TensorNet — gate attempted 2026-08-21, **did not run**

`tensornet-matpes-pbe` (`materialyze/TensorNet-PES-MatPES-PBE-2025.2`, commit
`7ac2b904`, PBE/MatPES) was fetched, registered and put through
`make check-site` on an MI250X. The gate reported:

```
tensornet-matpes-pbe: the gate could NOT RUN: Invalid device identifier: cuda:0
  leaving rocm_status=untested unchanged -- an infrastructure failure is not a
  physics verdict (PLAN.md S5.8)
```

**Cause: matgl 4.0.3 depends on NVIDIA Warp (`warp-lang` 1.16.0), which is
CUDA-only.** Ten of matgl's own modules import it — the whole `matgl/kernels/`
tree, including `tensornet_mp.py` and `tensornet_radial_mp.py`, i.e. the fused
kernels TensorNet's message passing runs through. On a ROCm node Warp reports
`Could not find or load the NVIDIA CUDA driver` at import and the device
identifier never resolves.

So the S5.8 fallback list has now lost its second and third candidates for
different reasons, both measured:

| candidate | verdict | why |
|---|---|---|
| MACE | **passed** | ΔE ≤ 8.9e-16 eV/atom, ΔF ≤ 2.1e-15 eV/Å |
| fairchem-core | not attemptable | resolver conflict with `mace-torch`; alone pins `torch==2.13.0` + the `nvidia-cu13` stack |
| matgl / TensorNet | **untested** — GPU path unavailable | matgl 4.0.3 → `warp-lang`, CUDA-only |

### What this does and does not mean

- **matgl's CPU path works.** The container's matgl tests pass, and the gate's
  CPU reference leg loaded the model and ran it before the GPU leg failed. So
  matgl is usable on LUMI-C, and PLAN.md S9's open question about whether the
  CPU path is competitive for small cells is now the *only* way matgl runs here.
- **`untested` is the correct status, and the machinery got it right.** This is
  the first real instance of the M0 fix that separates "the gate could not run"
  from "the potential disagrees with the CPU". Under the old code this would
  have been stamped `UNSUPPORTED_ON_ROCM`, which would have been both wrong and
  permanent: nothing is known about whether matgl's *physics* is right on
  ROCm, because no physics ran.
- **It is not obviously fixable from here.** Options, none free: pin matgl to a
  pre-Warp release and check whether TensorNet's kernels have a pure-torch
  fallback; run matgl CPU-only as a deliberate second leg; or drop it. Warp
  does have a ROCm branch upstream, but nothing in this image can use it.

### The consequence for §4.6

litbench still has **one** gated potential. Every model-error statement is
therefore a statement about MACE specifically, not about MLIPs, and the
cross-model comparison S4.3 and M5 both assume is not available yet. That is
now a measured constraint on the project rather than a to-do item.
