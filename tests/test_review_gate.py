"""The S6.2 / S10-step-3 review gate.

The gate existed as a display before this: it showed the inferred and missing
fields and said whether the spec *could* be approved, but recorded nothing
when a human said yes. `BenchmarkSpec.provenance` has carried `reviewed_by`
and `reviewed_at` all along; nothing wrote them, so the approval was never
part of the provenance chain S5.5 is supposed to close.
"""

from __future__ import annotations

import yaml
from typer.testing import CliRunner

from litbench.cli import app

runner = CliRunner()

_SPEC = {
    "spec_id": "review-gate-test",
    "paper": {"doi": "10.0/test"},
    "system": {
        "formula": "Si",
        "prototype": "diamond",
        "spacegroup": {"value": 227, "source": "stated", "evidence": "methods"},
        "structure_source": {"kind": "prototype_generated", "n_atoms": 8},
        "lattice": {
            "a": {"value": 5.43, "unit": "angstrom", "source": "stated", "evidence": "methods"}
        },
    },
    "method": {
        "functional": {"value": "PBE", "source": "stated", "evidence": "methods"},
    },
    "protocol": {"workflow": "equation_of_state"},
    "observables": [],
}


def _write(tmp_path, **overrides):
    data = {**_SPEC, **overrides}
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def test_review_without_approve_changes_nothing(tmp_path):
    path = _write(tmp_path)
    before = path.read_text()
    result = runner.invoke(app, ["review", str(path)])
    assert result.exit_code == 0
    assert path.read_text() == before
    assert "not yet approved" in result.stdout


def test_approve_records_who_and_when(tmp_path):
    path = _write(tmp_path)
    result = runner.invoke(app, ["review", str(path), "--approve", "--reviewed-by", "ada"])
    assert result.exit_code == 0, result.stdout

    data = yaml.safe_load(path.read_text())
    assert data["provenance"]["reviewed_by"] == "ada"
    # ISO 8601 UTC, so it sorts and compares without a timezone argument.
    assert data["provenance"]["reviewed_at"].endswith("Z")


def test_approval_survives_a_reload_and_is_reported(tmp_path):
    path = _write(tmp_path)
    runner.invoke(app, ["review", str(path), "--approve", "--reviewed-by", "ada"])
    result = runner.invoke(app, ["review", str(path)])
    assert "already approved by ada" in result.stdout


def test_approval_preserves_the_rest_of_the_spec(tmp_path):
    """The spec file is where the evidence for each field lives. An approval
    that rewrote it from the model would drop anything the model does not
    round-trip."""
    path = _write(tmp_path)
    runner.invoke(app, ["review", str(path), "--approve", "--reviewed-by", "ada"])
    data = yaml.safe_load(path.read_text())
    assert data["system"]["spacegroup"]["evidence"] == "methods"
    assert data["system"]["lattice"]["a"]["value"] == 5.43
    assert data["protocol"]["workflow"] == "equation_of_state"


def test_a_spec_with_missing_required_fields_cannot_be_approved(tmp_path):
    path = _write(tmp_path, method={})  # no functional
    result = runner.invoke(app, ["review", str(path), "--approve", "--reviewed-by", "ada"])
    assert result.exit_code == 1
    assert "cannot be approved" in result.stdout
    assert "provenance" not in yaml.safe_load(path.read_text())


def test_a_physics_validator_error_blocks_approval(tmp_path):
    """A human may well be right to overrule a validator, but the way to do
    that is to fix the spec or the validator -- not to stamp over the check.
    S0: there is no 'looks about right' state."""
    path = _write(
        tmp_path,
        system={
            **_SPEC["system"],
            # Fd-3m with a non-cubic cell: the spacegroup-vs-lattice validator
            # added for M2 fires on exactly this.
            "lattice": {
                "a": {"value": 5.43, "unit": "angstrom", "source": "stated", "evidence": "m"},
                "b": {"value": 7.10, "unit": "angstrom", "source": "stated", "evidence": "m"},
                "c": {"value": 5.43, "unit": "angstrom", "source": "stated", "evidence": "m"},
            },
        },
    )
    result = runner.invoke(app, ["review", str(path), "--approve", "--reviewed-by", "ada"])
    assert result.exit_code == 1
    assert "refusing to approve" in result.stdout
    assert "provenance" not in yaml.safe_load(path.read_text())
