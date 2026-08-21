"""execute/calculator.py -- weights identity, before anything is computed.

PLAN.md S5.5 puts the weights checksum in every provenance record. That record
only means something if the checksum was actually verified against the bytes
on disk, so these tests are about the verification, not the loading (which
needs torch and belongs in the container).
"""

from __future__ import annotations

import pytest

from litbench.compile.to_ase import CalculatorConfig
from litbench.execute.calculator import (
    UnsupportedPotentialError,
    WeightsChecksumError,
    build_calculator,
    potential_family,
    sha256_tree,
    sha256_weights,
    verify_weights,
)


def _config(path, sha="0" * 64, name="mace-mp-0", **kw):
    return CalculatorConfig(
        potential_name=name,
        potential_version="1.0",
        weights_path=str(path),
        weights_sha256=sha,
        device="cpu",
        **kw,
    )


def test_matching_checksum_passes(tmp_path):
    f = tmp_path / "w.model"
    f.write_bytes(b"weights")
    verify_weights(f, sha256_weights(f))


def test_mismatched_checksum_refuses_to_run(tmp_path):
    f = tmp_path / "w.model"
    f.write_bytes(b"weights")
    with pytest.raises(WeightsChecksumError, match="not reportable"):
        verify_weights(f, "0" * 64)


def test_missing_weights_names_the_fix(tmp_path):
    with pytest.raises(FileNotFoundError, match="fetch-weights"):
        build_calculator(_config(tmp_path / "gone.model"))


def test_directory_weights_are_checksummed_not_skipped(tmp_path):
    """The regression for a silent skip: this used to be guarded by
    `path.is_file()`, so matgl's directory-shaped weights were never verified
    while provenance went on attesting the hash."""
    d = tmp_path / "model"
    (d / "sub").mkdir(parents=True)
    (d / "a.pt").write_bytes(b"a")
    (d / "sub" / "b.pt").write_bytes(b"b")

    digest = sha256_weights(d)
    assert digest == sha256_tree(d)
    verify_weights(d, digest)

    with pytest.raises(WeightsChecksumError):
        build_calculator(_config(d, sha="0" * 64, name="matgl-tensornet"))


def test_directory_hash_notices_a_renamed_file(tmp_path):
    """Content-only hashing would call these two identical."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "one.pt").write_bytes(b"x")
    (b / "two.pt").write_bytes(b"x")
    assert sha256_tree(a) != sha256_tree(b)


def test_fetch_and_run_time_hashes_are_the_same_function(tmp_path):
    """If these two ever diverge, every potential fails verification on its
    first run -- or worse, passes when it should not."""
    from litbench.potentials.fetch import sha256_file as fetch_hash

    f = tmp_path / "w.model"
    f.write_bytes(b"weights")
    assert fetch_hash(f) == sha256_weights(f)


def test_potential_family_dispatch():
    assert potential_family("mace-mp-0") == "mace"
    assert potential_family("MACE-MPA-0-medium") == "mace"
    assert potential_family("tensornet-matpes-pbe") == "matgl"
    with pytest.raises(UnsupportedPotentialError, match="rocm-compat"):
        potential_family("some-new-potential")


def test_cueq_is_refused_on_this_site(tmp_path):
    """PLAN.md S5.8: cuEquivariance is CUDA-only. Enabling it on ROCm is a
    runtime failure at best, and a silently unaccelerated comparison at worst."""
    f = tmp_path / "w.model"
    f.write_bytes(b"weights")
    config = _config(f, sha=sha256_weights(f), cueq_enabled=True)
    with pytest.raises(UnsupportedPotentialError, match="CUDA-only"):
        build_calculator(config)


def test_default_dtype_is_float64():
    """S5.8 requires float64 on both legs of the gate; fp32 non-associativity
    produces disagreements at roughly the tolerance we care about."""
    assert CalculatorConfig(
        potential_name="mace-mp-0",
        potential_version="1.0",
        weights_path="/w",
        weights_sha256="x",
        device="cpu",
    ).default_dtype == "float64"
