"""Control-plane weight pre-fetch. PLAN.md S5.1: model weights are fetched
here, on the login node, into a shared cache -- never on a compute node.
This is `make fetch-weights`.

Not runnable against real weights from this Triton session (no LUMI
model-cache path configured yet); the checksum-and-register mechanics below
are what M0-A wires up against a real HF_HOME once one exists.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from litbench.potentials.registry import Potential, PotentialRegistry


def sha256_file(path: Path | str, chunk_size: int = 1 << 20) -> str:
    """PLAN.md S5.5/S5.7: every weight file is checksummed at fetch time --
    'the only moment we can get it honestly.'"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_and_register(
    registry: PotentialRegistry,
    name: str,
    version: str,
    training_functional: str,
    weights_path: Path | str,
) -> Potential:
    """Register an already-downloaded weights file, checksummed now.

    Deliberately does not download anything itself -- PLAN.md S5.1 keeps
    "query a database, download a checkpoint, call an API" as control-plane
    actions with an explicit, auditable step, not something buried inside a
    generic fetch function. The actual download (e.g. via huggingface_hub
    with HF_HUB_OFFLINE unset, control-plane only) is the caller's job;
    this function is the checksum-and-register step every path funnels
    through, so a potential can never enter the registry unchecksummed.
    """
    path = Path(weights_path)
    if not path.exists():
        raise FileNotFoundError(f"weights not found at {path}")
    potential = Potential(
        name=name,
        version=version,
        training_functional=training_functional,
        weights_path=str(path),
        weights_sha256=sha256_file(path),
    )
    registry.register(potential)
    return potential
