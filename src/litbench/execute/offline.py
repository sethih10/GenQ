"""The compute-plane offline self-test. PLAN.md S5.1:

    "On LUMI, additionally unset/blank the proxy variables in the job script
    and set HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1. Then add a
    compute-plane self-test that asserts a network call *fails*, and run it
    in the M0 smoke job. We are enforcing our own rule, so we have to test
    that it is enforced."

Two things get checked, and the distinction matters:

1. **Environment discipline** -- proxies unset, the offline flags set. This
   is the part we control and it is a hard failure if it is wrong, because
   it is what makes a missing weight cache fail loudly at startup instead of
   hanging on a network timeout for the whole walltime.
2. **Actual reachability** -- whether a socket to a public host connects.
   PLAN.md S5.1 says LUMI compute nodes are NAT'd and *can* reach the
   internet, so this may well succeed; the rule is self-imposed. It is
   still asserted by default, because a check that only inspects our own
   environment variables can't tell us whether the door is actually shut.
   `--allow-reachable-network` downgrades it to a recorded observation for
   the case where the site really does route traffic out.

No dependency on torch or any MLIP package: this must be runnable both
inside the container and from the control plane, and it must not be the
thing that fails when the science stack is broken.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from typing import Any

# PLAN.md S5.1 / S10's generated sbatch header.
PROXY_VARS = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "no_proxy", "NO_PROXY")
REQUIRED_OFFLINE_FLAGS = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}

# Deliberately an IP:port rather than a hostname, so a DNS failure and a
# routing failure are distinguishable: 1.1.1.1:443 needs no name lookup.
_PROBE_HOST = "1.1.1.1"
_PROBE_PORT = 443
_PROBE_TIMEOUT_S = 5.0


def proxy_discipline_violations() -> list[str]:
    """Proxy vars that are set to something non-empty."""
    return [name for name in PROXY_VARS if os.environ.get(name)]


def offline_flag_violations() -> list[str]:
    return [
        f"{name}={os.environ.get(name)!r} (want {want!r})"
        for name, want in REQUIRED_OFFLINE_FLAGS.items()
        if os.environ.get(name) != want
    ]


def network_reachable(
    host: str = _PROBE_HOST, port: int = _PROBE_PORT, timeout: float = _PROBE_TIMEOUT_S
) -> bool:
    """True if a raw TCP connect succeeds. Never raises -- any failure mode
    (no route, refused, DNS, timeout) is the outcome we want, not an error."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def check_offline_discipline() -> dict[str, Any]:
    """Structured report; no exceptions, no exit. `main` decides severity, so
    execute/task.py can embed the same report in provenance without having to
    catch anything."""
    proxies = proxy_discipline_violations()
    flags = offline_flag_violations()
    # Only probe if our own environment is in order. If it is not, the task is
    # going to fail on that anyway, and every array task paying a 5 s timeout
    # to learn something we are not going to act on is pure waste.
    reachable = network_reachable() if not (proxies or flags) else None
    return {
        "proxy_vars_set": proxies,
        "offline_flag_violations": flags,
        "network_reachable": reachable,
        "probe": f"tcp://{_PROBE_HOST}:{_PROBE_PORT} (timeout {_PROBE_TIMEOUT_S}s)",
        "env_discipline_ok": not proxies and not flags,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-reachable-network",
        action="store_true",
        help=(
            "record, rather than fail on, an actually-reachable network. "
            "PLAN.md S5.1: LUMI compute nodes are NAT'd, so this may be the "
            "true state of the site -- but say so explicitly, don't silently "
            "weaken the check."
        ),
    )
    parser.add_argument("--json", action="store_true", help="emit the report as JSON")
    args = parser.parse_args(argv)

    report = check_offline_discipline()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for name, value in report.items():
            print(f"{name}: {value}")

    failed = False
    if report["proxy_vars_set"]:
        print(
            f"FAIL: proxy variables are set: {report['proxy_vars_set']} -- "
            "PLAN.md S5.1 requires the job script to unset them",
            file=sys.stderr,
        )
        failed = True
    if report["offline_flag_violations"]:
        print(
            f"FAIL: offline flags wrong: {report['offline_flag_violations']} -- "
            "without these a missing weight cache hangs on a network timeout "
            "instead of failing loudly (PLAN.md S5.1)",
            file=sys.stderr,
        )
        failed = True
    if report["network_reachable"] is None:
        print(
            "network probe skipped: fix the environment discipline first",
            file=sys.stderr,
        )
    elif report["network_reachable"] and not args.allow_reachable_network:
        print(
            f"FAIL: {report['probe']} connected -- the compute plane can reach "
            "the network. PLAN.md S5.1 treats that 'the way you would treat an "
            "unlocked door in a clean room'. Re-run with "
            "--allow-reachable-network to record this as the site's true state.",
            file=sys.stderr,
        )
        failed = True

    if failed:
        return 1
    print("offline discipline enforced (PLAN.md S5.1)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
