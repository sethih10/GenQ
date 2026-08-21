"""Control-plane weight pre-fetch. PLAN.md S5.1: model weights are fetched
here, on the login node, into a shared cache -- never on a compute node.
This is `make fetch-weights`.

The download URL of every potential is written down in `WEIGHT_SOURCES`
below rather than left to a library's own downloader. That is deliberate:
`mace.calculators.mace_mp("medium")` would fetch the same file, but it would
do so from inside whatever process first asks for it -- which on a compute
node is precisely the S5.1 violation this module exists to prevent, and
which even on the login node leaves us unable to say *which* artefact a
number came from. A URL plus a checksum recorded at fetch time is what makes
S5.5's provenance claim checkable.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import urllib.request
from pathlib import Path
from typing import NamedTuple

from litbench.potentials.registry import Potential, PotentialRegistry


def sha256_file(path: Path | str, chunk_size: int = 1 << 20) -> str:
    """PLAN.md S5.5/S5.7: every weight file is checksummed at fetch time --
    'the only moment we can get it honestly.'

    Delegates to execute/calculator.py so that the hash written at fetch time
    and the hash verified at run time are computed by the same code. Two
    implementations that agree today would silently stop agreeing the first
    time one of them learned about directories.
    """
    from litbench.execute.calculator import sha256_weights

    return sha256_weights(path)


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
    existing = registry.potentials.get(name)
    potential = Potential(
        name=name,
        version=version,
        training_functional=training_functional,
        weights_path=str(path),
        weights_sha256=sha256_file(path),
        # Re-fetching must not silently resurrect a potential that failed the
        # S5.8 gate, nor claim a pass for weights that just changed under us.
        rocm_status=(
            existing.rocm_status
            if existing is not None and existing.weights_sha256 == sha256_file(path)
            else Potential.model_fields["rocm_status"].default
        ),
        notes=existing.notes if existing is not None else None,
    )
    registry.register(potential)
    return potential


class WeightSource(NamedTuple):
    """One downloadable potential. `training_functional` is first-class here
    because PLAN.md S4.3 makes it a stratification variable: "A uMLIP trained
    on MPtrj / OMat24 / MatPES learned one specific flavour of PBE ... Split
    every reported number by functional family. Never average across them."

    Two shapes, because the ecosystem has two. A single-file checkpoint has a
    `url`; a matgl model is a *directory* of `model.json` + `model.pt` +
    `state.pt` published on the Hugging Face Hub, and has `hf_repo_id` plus a
    pinned `hf_revision`. The revision is a commit sha rather than `main` for
    the same reason the MACE URL is pinned: an upstream change must show up as
    a diff in this repo, not as a silently different set of weights under an
    unchanged provenance record (S5.5).
    """

    name: str
    version: str
    training_functional: str
    filename: str
    url: str | None = None
    hf_repo_id: str | None = None
    hf_revision: str | None = None


# PLAN.md S5.8: "MACE is the one *required* potential." The URL is the
# canonical mace-mp-0 medium checkpoint, as published in
# `mace.calculators.foundations_models.mace_mp_urls["medium"]` -- pinned here
# rather than resolved through that dict at runtime so a change upstream is a
# visible diff in this repo, not a silently different set of weights.
WEIGHT_SOURCES: tuple[WeightSource, ...] = (
    WeightSource(
        name="mace-mp-0",
        version="medium-2023-12-03",
        training_functional="PBE/PBE+U (MPtrj, Materials Project settings)",
        url=(
            "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0/"
            "2023-12-03-mace-128-L1_epoch-199.model"
        ),
        filename="mace-mp-0-medium-2023-12-03.model",
    ),
    # PLAN.md S5.8's second potential. NOT fairchem: measured, fairchem-core
    # conflicts with mace-torch at the resolver level and alone pins
    # torch==2.13.0 plus the whole nvidia-cu13 stack on a ROCm base
    # (NOTES/rocm-compat.md). matgl installs cleanly beside MACE and is
    # already in the image.
    #
    # MatPES-PBE rather than MP-2021: S4.3 makes the training functional a
    # stratification variable, and the papers we score against are PBE, so a
    # PBE-trained potential is the one whose disagreement is interpretable.
    # The r2SCAN sibling exists and is deliberately not fetched -- it would
    # have to be reported as a separate functional family, never averaged in.
    WeightSource(
        name="tensornet-matpes-pbe",
        version="2025.2",
        training_functional="PBE (MatPES)",
        filename="tensornet-matpes-pbe-2025.2",
        hf_repo_id="materialyze/TensorNet-PES-MatPES-PBE-2025.2",
        hf_revision="7ac2b90400a87eca7f44c1e7956dca6b1c85e418",
    ),
)


def download_model_directory(
    repo_id: str, revision: str, destination: Path | str, force: bool = False
) -> Path:
    """Fetch a matgl-shaped model *directory* — `model.json` + `model.pt` +
    `state.pt` — from the Hugging Face Hub by URL.

    Deliberately by URL and not through `huggingface_hub`, for the reason this
    module's docstring gives about MACE: a library's own downloader decides for
    itself what to fetch and from where, and leaves us unable to say which
    artefact a number came from. A commit-pinned resolve URL is public, stable,
    needs no extra dependency on the control plane, and is a visible diff here
    when it changes.

    Only the three files matgl loads are pulled. A repo's README and
    `.gitattributes` would otherwise land in the tree that gets hashed, so the
    weights checksum would change when the documentation did.
    """
    path = Path(destination)
    if path.exists() and not force:
        print(f"already present: {path}")
        return path
    path.mkdir(parents=True, exist_ok=True)
    for filename in ("model.json", "model.pt", "state.pt"):
        url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{filename}"
        download(url, path / filename, force=force)
    return path


def download(url: str, destination: Path | str, force: bool = False) -> Path:
    """Control-plane only. Streams to a `.part` file and renames on success,
    so an interrupted download can never leave a truncated file that later
    checksums to something plausible-looking."""
    path = Path(destination)
    if path.exists() and not force:
        print(f"already present: {path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    print(f"downloading {url}\n        -> {path}")
    try:
        with urllib.request.urlopen(url, timeout=120) as response, open(tmp, "wb") as out:
            while True:
                block = response.read(1 << 20)
                if not block:
                    break
                out.write(block)
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="pre-fetch MLIP weights into the shared cache (login node only)"
    )
    parser.add_argument(
        "--model-cache",
        type=Path,
        default=None,
        help="defaults to $LITBENCH_MODEL_CACHE, then $HF_HOME",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=None,
        help="potentials registry JSON; defaults to <model-cache>/registry.json",
    )
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    args = parser.parse_args(argv)

    cache = args.model_cache or os.environ.get("LITBENCH_MODEL_CACHE") or os.environ.get("HF_HOME")
    if not cache:
        parser.error(
            "no model cache: pass --model-cache or set LITBENCH_MODEL_CACHE / HF_HOME "
            "(PLAN.md S5.7: HF_HOME=/project/<proj>/litbench/model-cache)"
        )
    cache_dir = Path(cache)
    registry_path = args.registry or cache_dir / "registry.json"

    if os.environ.get("HF_HUB_OFFLINE") == "1":
        parser.error(
            "HF_HUB_OFFLINE=1 is set -- this is the control-plane fetch step and it "
            "needs the network. You are probably running it on a compute node, which "
            "PLAN.md S5.1 forbids."
        )

    registry = PotentialRegistry.load(registry_path)
    for source in WEIGHT_SOURCES:
        if source.hf_repo_id:
            path = download_model_directory(
                source.hf_repo_id,
                source.hf_revision or "main",
                cache_dir / source.filename,
                force=args.force,
            )
        else:
            assert source.url is not None
            path = download(source.url, cache_dir / source.filename, force=args.force)
        potential = fetch_and_register(
            registry,
            name=source.name,
            version=source.version,
            training_functional=source.training_functional,
            weights_path=path,
        )
        print(f"{potential.name} {potential.version}  sha256={potential.weights_sha256}")
        print(f"  rocm_status={potential.rocm_status.value} (set by `make check-site`, S5.8)")

    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry.save(registry_path)
    print(f"\nregistry written to {registry_path}")
    print("run `make check-site` before any of these produces a reportable number")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
