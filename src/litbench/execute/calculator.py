"""Instantiate an ASE calculator from a `CalculatorConfig`, on the compute
plane, from local weights only.

Not in PLAN.md S3's module list, deliberately added: `compile/to_ase.py`
says in its own docstring that it "does NOT instantiate a calculator (no
torch import here)", and `bootstrap/check_site.py` needs the same
instantiation that `execute/task.py` needs. One module both import beats
either importing the other.

Two rules this file enforces rather than documents:

- **Local weights only.** PLAN.md S5.1: "a local path to pre-downloaded
  model weights. If a job would need to query a database, download a
  checkpoint, or call an API, that is a bug in the control plane." So the
  loaders here are given a file path; none of them is
  `matcalc.load_fp("MACE-MP-0")`, which downloads.
- **The checksum is verified before the weights are used**, not merely
  recorded. S5.5 wants the checksum in provenance; verifying it here is what
  makes that record mean something.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

from litbench.compile.to_ase import CalculatorConfig

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ase.calculators.calculator import Calculator


class WeightsChecksumError(RuntimeError):
    """The weights on disk are not the weights the manifest was built from."""


class UnsupportedPotentialError(RuntimeError):
    pass


def sha256_file(path: Path | str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tree(root: Path | str, chunk_size: int = 1 << 20) -> str:
    """Deterministic hash of a directory of weights.

    Some potentials (matgl) ship a model *directory* rather than one file. The
    checksum has to cover it anyway: PLAN.md S5.5 puts the weights checksum in
    every provenance record, and a record that attests a hash nobody computed
    is worse than one that admits it has none. Hashes relative paths as well
    as contents, so a renamed or added file changes the digest.
    """
    root = Path(root)
    h = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        h.update(str(path.relative_to(root)).encode("utf-8"))
        h.update(b"\0")
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(chunk_size), b""):
                h.update(chunk)
    return h.hexdigest()


def sha256_weights(path: Path | str) -> str:
    """Checksum a weights artefact, file or directory."""
    path = Path(path)
    return sha256_tree(path) if path.is_dir() else sha256_file(path)


def verify_weights(path: Path | str, expected_sha256: str) -> None:
    actual = sha256_weights(path)
    if actual != expected_sha256:
        raise WeightsChecksumError(
            f"weights at {path} hash {actual}, manifest expects {expected_sha256}. "
            "PLAN.md S5.5: a number whose weights we cannot identify is not "
            "reportable -- refusing to run rather than producing one."
        )


def potential_family(potential_name: str) -> str:
    """Which loader a potential name needs. Kept here rather than as free
    text in the registry so that adding a potential is a code change with a
    test, not a string someone hopes is spelled right."""
    name = potential_name.lower()
    if name.startswith("mace"):
        return "mace"
    if name.startswith(("tensornet", "m3gnet", "chgnet", "so3net", "matgl")):
        return "matgl"
    raise UnsupportedPotentialError(
        f"no loader for potential '{potential_name}'. Add one here and record "
        "its ROCm status in NOTES/rocm-compat.md before it runs (PLAN.md S5.8)."
    )


def _load_mace(config: CalculatorConfig) -> "Calculator":
    from mace.calculators import MACECalculator

    return MACECalculator(
        model_paths=config.weights_path,
        device=config.device,
        default_dtype=config.default_dtype,
        enable_cueq=False,
    )


def _load_matgl(config: CalculatorConfig) -> "Calculator":
    import matgl
    from matgl.ext.ase import PESCalculator

    # matgl models are directories, not single files -- `weights_path` points
    # at the local, pre-fetched model directory (PLAN.md S5.1).
    model = matgl.load_model(config.weights_path)
    return PESCalculator(model)


_LOADERS = {"mace": _load_mace, "matgl": _load_matgl}


def build_calculator(config: CalculatorConfig, verify_checksum: bool = True) -> "Calculator":
    # PLAN.md S5.8: "cuEquivariance is CUDA-only, so enable_cueq=False and we
    # forfeit that speedup." Checked here rather than inside the MACE loader so
    # that it is a refusal the control plane can make -- it needs no torch, and
    # a config that could never run should be rejected before a job is
    # submitted, not after MACE has been imported on an allocated GCD.
    if config.cueq_enabled:
        raise UnsupportedPotentialError(
            f"cueq_enabled=True for '{config.potential_name}' on a ROCm site -- "
            "cuEquivariance is CUDA-only (PLAN.md S5.8). Losing it is a "
            "throughput fact, not a correctness one; enabling it here would be "
            "a runtime failure at best."
        )
    path = Path(config.weights_path)
    if not path.exists():
        raise FileNotFoundError(
            f"weights not found at {path} -- run `make fetch-weights` on the "
            "login node (PLAN.md S5.1); a job never downloads its own weights."
        )
    # Files and directories both. This used to read `and path.is_file()`,
    # which silently skipped the check for directory-shaped potentials while
    # provenance went on attesting the hash -- an unverified number carrying a
    # verified-looking record, which is the failure S5.5 exists to prevent.
    if verify_checksum:
        verify_weights(path, config.weights_sha256)

    family = potential_family(config.potential_name)
    return _LOADERS[family](config)
