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
Triton's MI100 as an additional cheap debugging leg.

**Status of that trigger after M0-B (2026-08-20): not fired, and the decision
looks better than it did when it was made.**

- There was no ROCm debugging to do. MACE cleared the S5.8 gate on the first
  attempt, agreeing with the CPU reference to ~1e-15 -- eleven orders of
  magnitude inside tolerance (NOTES/rocm-compat.md).
- `dev-g` turnaround was **minutes**, not hours, across every job M0-B and
  M0-C needed. The queue was never the bottleneck.
- The CPU reference leg S5.6 substituted for the CUDA one did its job, and did
  it better than a cross-site comparison would have: both legs ran in the same
  process, in the same container, on the same weights file, so the only
  variable left was the kernel. A Triton MI100 leg would have reintroduced
  exactly the package-version and weight-file confounds S5.6 argued it removes.

So the cost of single-site turned out to be close to zero, and the mitigation
S5.6 promised was not merely adequate -- on this specific question it was the
better experiment, as S5.6 claimed it would be.
