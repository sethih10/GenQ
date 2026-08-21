"""`litbench assist` -- the one-command judgement about a paper.

What is pinned here is the behaviour that makes it safe to run on anything:
it never blocks on a *finding*, only on something that genuinely stops a run,
and it never reports a blocker without a fix.
"""

from __future__ import annotations

import pytest

from litbench.assist import assess
from litbench.schema.spec import BenchmarkSpec


def _spec(functional="PBE", workflow="equation_of_state", observables=None, kind="prototype_generated"):
    return BenchmarkSpec.model_validate({
        "spec_id": "t",
        "paper": {"doi": "10.0/x"},
        "system": {
            "formula": "Si",
            "prototype": "diamond",
            "spacegroup": {"value": 227, "source": "stated", "evidence": "methods"},
            "structure_source": {"kind": kind},
            "lattice": {"a": {"value": 5.43, "unit": "angstrom",
                              "source": "stated", "evidence": "m"}},
        },
        "method": {"functional": {"value": functional, "source": "stated", "evidence": "m"}},
        "protocol": {"workflow": workflow},
        "observables": observables or [],
    })


class _Potential:
    def __init__(self, name, training_functional, runnable=True, status="passed"):
        self.name = name
        self.training_functional = training_functional
        self.notes = None
        self._runnable = runnable
        self.rocm_status = type("S", (), {"value": status})()

    def is_runnable(self):
        return self._runnable


class _Registry:
    def __init__(self, *potentials):
        self.potentials = {p.name: p for p in potentials}


MACE = "PBE/PBE+U (MPtrj, Materials Project settings)"


def test_a_clean_pbe_spec_is_runnable():
    a = assess(_spec("PBE"), registry=_Registry(_Potential("mace-mp-0", MACE)))
    assert a.runnable
    assert not a.blockers


def test_a_pw91_spec_is_blocked_and_says_what_would_fix_it():
    a = assess(_spec("PW91"), registry=_Registry(_Potential("mace-mp-0", MACE)))
    assert not a.runnable
    blocker = a.blockers[0]
    assert "functional_out_of_distribution" in blocker.title
    # A blocker without a fix has moved the work rather than done it.
    assert blocker.fix


def test_every_blocker_carries_a_fix():
    for functional in ("PW91", "LDA", "SCAN"):
        for blocker in assess(_spec(functional), registry=_Registry(_Potential("m", MACE))).blockers:
            assert blocker.fix, blocker.title


def test_missing_fields_are_a_note_not_a_blocker():
    """S0: an underspecified paper is the primary output, not a failure. If
    `missing` fields blocked, litbench would refuse to measure the thing it
    exists to measure."""
    a = assess(_spec("PBE"), registry=_Registry(_Potential("m", MACE)))
    assert a.runnable
    assert any(f.level == "note" and "missing" in f.title for f in a.findings)


def test_an_ungated_potential_does_not_block_a_gated_one():
    """S5.8 makes MACE required and everything else opportunistic."""
    a = assess(
        _spec("PBE"),
        registry=_Registry(
            _Potential("mace-mp-0", MACE),
            _Potential("matgl", "PBE (MatPES)", runnable=False, status="untested"),
        ),
    )
    assert a.runnable


def test_an_unresolvable_structure_blocks():
    a = assess(_spec("PBE", kind="unresolvable"))
    assert not a.runnable


def test_a_spec_with_no_reference_values_warns():
    a = assess(_spec("PBE"))
    assert any(f.level == "warn" and "nothing to score" in f.title for f in a.findings)


def test_cost_uses_the_measured_batching_not_a_flat_rate():
    """S5.2's whole argument: the first point in a batch pays for loading the
    model and the rest are ~35x cheaper. A flat per-point rate would overstate
    a 9-point sweep by an order of magnitude."""
    a = assess(_spec("PBE"))
    a.grid_points = 9
    flat = 9 * 18.4
    assert a.gcd_seconds() < flat / 2
    assert a.gcd_seconds() == pytest.approx(18.4 + 8 * 0.4)


def test_assess_spends_nothing(monkeypatch):
    """Read-only by construction. If this ever submits or calls out, it stops
    being the safe first thing to run."""
    import subprocess

    def explode(*args, **kwargs):
        raise AssertionError("assess must not shell out")

    monkeypatch.setattr(subprocess, "run", explode)
    monkeypatch.setattr("litbench.agents.llm.chat", explode, raising=False)
    assert assess(_spec("PBE"), registry=_Registry(_Potential("m", MACE))) is not None
