# ROCm compatibility matrix

**Status: not yet started.** PLAN.md S5.8/S7 M0-B. This session has no SSH
access to LUMI and no ROCm device, so `bootstrap/check_site.py`'s `main()`
has not run against a real MACE calculator -- it correctly refuses to
pretend otherwise (see that file's `main()` docstring). The comparison
logic it depends on (`compare`/`run_gate`) is implemented and unit-tested
(`tests/test_check_site.py`) against synthetic energies/forces, independent
of whether a real calculator exists yet.

This note is where each potential's outcome gets recorded once M0-B
actually runs the gate on LUMI. Per PLAN.md S5.8, only MACE blocks M0's
acceptance; every other row is opportunistic and its outcome -- pass or
fail -- does not block anything.

| potential | rocm_status | energy diff (eV/atom) | max force diff (eV/A) | notes |
|---|---|---|---|---|
| MACE (mace-mp-0) | untested | -- | -- | **required** (PLAN.md S5.8); M0-B blocks on this row |
| fairchem v2 | untested | -- | -- | opportunistic; likely cleanest install (no PyG deps) |
| matgl >=2 | untested | -- | -- | opportunistic; PyG-only now, may need pyg-rocm-build |
| SevenNet/ORB/MatterSim | untested | -- | -- | opportunistic; not yet attempted |

Fill in real numbers from `make check-site` runs on LUMI `dev-g`, per
PLAN.md S5.8's float64, 3-structure, CPU-vs-GCD protocol. Do not fill in
placeholder or guessed numbers here -- an empty row is honest, a fabricated
one defeats the entire purpose of this table (PLAN.md S8: "never default
silently").
