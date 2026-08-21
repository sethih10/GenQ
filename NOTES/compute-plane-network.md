# Measured: LUMI compute nodes really can reach the internet

**Status: measured, 2026-08-20.** PLAN.md S5.1's central claim, now evidence
rather than assertion.

## The measurement

The M0-C offline self-test (`python -m litbench.execute.offline`) ran as a
4-task `small-g` array with the job script's discipline in force — all proxy
variables unset, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`. From compute
node `nid005036`:

```json
{
  "proxy_vars_set": [],
  "offline_flag_violations": [],
  "network_reachable": true,
  "probe": "tcp://1.1.1.1:443 (timeout 5.0s)",
  "env_discipline_ok": true
}
```

A raw TCP connection to `1.1.1.1:443` **succeeded**, with no proxy configured.
The probe is an IP rather than a hostname on purpose, so a DNS failure and a
routing failure would be distinguishable; neither occurred.

## Why this matters

S5.1 already said so —

> "LUMI compute nodes *do* reach the internet, through NAT gateways in the same
> address block as the login nodes. The offline rule is therefore
> **self-imposed**, and it stays."

— and the point of measuring is that a rule nobody has tested is a rule nobody
knows they are breaking. The result confirms the plan and sharpens what it
means in practice:

**Nothing about the site stops a job from downloading a checkpoint mid-run.**
Not the network, not the scheduler, not the container. The only things standing
between us and an unreproducible number are:

1. the environment discipline the job script sets up (proxies unset, offline
   flags on) — which the self-test *does* verify, and which passed;
2. `Task.require_runnable()`, which refuses to start a task whose weights or
   structure are not already local files;
3. `HF_HUB_OFFLINE=1`, which makes a cache miss fail loudly at startup rather
   than hang on a network timeout for the whole walltime.

Treat it, per S5.1, "the way you would treat an unlocked door in a clean room."

## Consequence for the self-test's default

`execute/offline.py` fails by default when the network is reachable, because a
check that only inspects our own environment variables cannot tell us whether
the door is actually shut. On LUMI that default fails every task — correctly,
the first time, which is how we learned this. Production runs therefore pass
`--allow-reachable-network`, which **records** the reachability in provenance
instead of failing on it.

That flag is not a way of weakening the check. The env-discipline half stays a
hard failure, and the reachability observation lands in every provenance record
under `offline_self_test`, so any number we ever publish carries the fact that
it was produced on a node that *could* have reached the network and did not.

## Revisit trigger

If CSC ever firewalls the compute nodes, `network_reachable` flips to `false`
and `--allow-reachable-network` becomes unnecessary. Nothing breaks — the flag
only downgrades a failure — but the day that shows up in a provenance record is
the day this note is out of date.
