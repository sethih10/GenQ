# Slurm: what worked, what failed, and why

**Why this file exists:** it was asked for, and the answer was "not
systematically". Successes were landing in `provenance.json` and failures were
landing in whatever note happened to be open, so there was no single place that
answered "has this ever worked, and what breaks it". Every job litbench submits
on LUMI goes here, newest last.

Provenance records the runs that *succeeded*. This records the ones that did
not, which is the half that carries the operational knowledge — and the half
that decides whether a green result means the system works or means we got
lucky.

## What works, reliably

| thing | evidence |
|---|---|
| `small-g` 4-task array + `afterok` collect | 21419552 (4/4 COMPLETED) + 21419557 |
| `dev-g` single batched EOS task | 21424110, 21424227, 21424552, all COMPLETED in 44–54 s |
| `small-g` batched EOS task + collect | 21426781 (42 s) + 21426782 |
| Queue latency on `dev-g`/`small-g` | seconds to a couple of minutes, every time, across two days |
| The `standard-g` guardrail | litbench refuses to emit the script; `sbatch --test-only` confirms Slurm would have allocated 112 processors |

**Queue time has never been the binding constraint.** Every job in this log
started within ~2 minutes. That is a real input to PLAN.md §9's "is the CPU
path competitive once queue time is counted?" — on the evidence so far, GPU
queue time costs nothing, so the CPU path has no queueing advantage to trade
against its slower compute.

## Every failure so far

| job | partition | elapsed | cause | class |
|---|---|---:|---|---|
| 21423438 | dev-g | 5 s | `check_site` could not find the weights through the bind mount — `/users` symlink vs `/pfs/lustrep4` realpath | **ours: bind mount** |
| 21424805 | dev-g | 43 s | matgl gate: `Invalid device identifier: cuda:0`. matgl 4.0.3 → `warp-lang`, CUDA-only | **upstream: ROCm incompatibility** |
| 21426592_0 | small-g | 5 s | offline self-test tripped: node reached `1.1.1.1:443`, and `submit` had not passed `--allow-reachable-network` | **ours: config drift** |
| 21426702_0 | small-g | 3 s | same, after a partial fix — the CLI's own `False` default still beat the site YAML | **ours: config drift** |

**Zero failures have been Slurm's fault.** Not one node failure, preemption,
OOM, timeout or scheduler error in the whole log. Every failure is either our
own configuration or an upstream package that cannot run on ROCm. That is
worth stating plainly because it changes where effort should go: the cluster is
not the flaky part.

### The one that is worth learning from: 21426592 / 21426702

The same run directory **succeeded through `bench-quick` and failed through
`submit`**, on the same cluster, on the same day. `bench-quick` passed
`allow_reachable_network=True`; `submit` defaulted it to `False`.

Whether a site's compute nodes can reach the internet is a **measured property
of the site**, not a per-command preference — PLAN.md §5.6, "nothing
cluster-specific goes in `src/`". It is now
`site.compute_plane_network_reachable`, recorded in `site/lumi.yaml` with the
measurement that established it (`NOTES/compute-plane-network.md`), and both
commands read it. The CLI flag survives as an explicit
`--allow-reachable-network` / `--require-unreachable-network` override, but
nobody has to remember it and two commands can no longer disagree about one
cluster.

The second failure is the more instructive one: the site config was already
correct, and the CLI option's own `False` default silently beat it. A flag with
a non-`None` default is not an override — it is a second source of truth.

## Reading this log

- **`FAILED` at 3–5 s** is almost always the offline self-test or a bind
  mount: the task refused before it did any physics. That is the design
  working, not a crash.
- **`FAILED` at ~40 s** means it loaded a model first, so the problem is in
  the potential or the device, not the environment.
- **`COMPLETED` at 00:00:00**, as on the collect jobs, is normal — collect
  reads a handful of JSON files.

## Not yet observed, and therefore not yet handled

No job in this log has hit a walltime limit, been preempted, been requeued, or
failed on a bad node. So litbench's behaviour under any of those is **untested**
— `execute/state.py` classifies them and nothing has ever exercised that path.
At M6 scale some of them will happen. This is a known gap, not a claim of
robustness.
