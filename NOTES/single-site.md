# Decision: LUMI only, no Triton compute site

**Decided:** PLAN.md S5.6, in conversation on 2026-08-20. Triton (Aalto) is
where the repository is developed and where CPU-only unit tests run; it is
not a second compute site, and `site/` deliberately has no `triton.yaml`.

**Why:** avoids maintaining two environments (CUDA + ROCm) in lockstep for
a project whose actual deliverable only needs to run on LUMI. The cost is
losing a CUDA "ground truth" for the PLAN.md S5.8 ROCm compatibility gate --
absorbed by comparing LUMI CPU vs. LUMI GCD *inside the same container*
instead (same versions, same weights, different kernels), which S5.6 argues
is actually a cleaner experiment: it isolates the kernel from every other
variable, which a cross-site CUDA comparison would not have done.

**What this ruled out:** Aalto Triton's `gpu-amd` partition (a single MI100
node, confirmed present via `sinfo` on 2026-08-20) as a "cheap ROCm gate"
before spending LUMI queue time. Considered and rejected in favor of
simplicity -- see PLAN.md S5.6's full reasoning.

**Revisit trigger:** if LUMI's `dev-g` turnaround becomes the bottleneck on
real ROCm debugging work (PLAN.md S9's open question), reconsider using
Triton's MI100 as an additional cheap debugging leg. This has not happened
yet -- no ROCm debugging has occurred in this repo (see
NOTES/rocm-compat.md).
