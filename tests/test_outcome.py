"""The four-way spec classification, PLAN.md S7 M5 / S4.3.

`Outcome` sat in `schema/spec.py` from M2 with nothing setting it. What found
that was running M0.5's ordinary-paper trace: the paper used PW91, litbench
would have scored it against a PBE-trained MACE, and S4.6 would have received
a functional difference labelled as model error.
"""

from __future__ import annotations

import pytest

from litbench.schema.spec import BenchmarkSpec, Outcome
from litbench.score.outcome import (
    UNKNOWN,
    classify_outcome,
    functional_families,
    functional_family,
)

MACE_MP_0 = "PBE/PBE+U (MPtrj, Materials Project settings)"


def _spec(functional="PBE", workflow="equation_of_state", spacegroup=227):
    method = {} if functional is None else {
        "functional": {"value": functional, "source": "stated", "evidence": "methods"}
    }
    system = {"formula": "Si", "structure_source": {"kind": "prototype_generated"}}
    if spacegroup is not None:
        system["spacegroup"] = {"value": spacegroup, "source": "stated", "evidence": "m"}
    return BenchmarkSpec.model_validate({
        "spec_id": "t", "paper": {"doi": "10.0/x"}, "system": system,
        "method": method, "protocol": {"workflow": workflow}, "observables": [],
    })


# --- functional normalisation ---------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("PBE", "PBE"),
        ("Perdew-Burke-Ernzerhof", "PBE"),
        ("Perdew, Burke and Ernzerhof", "PBE"),
        ("PBE+U", "PBE+U"),
        ("GGA+U", "PBE+U"),
        ("PBEsol", "PBEsol"),
        ("PW91", "PW91"),
        # How the ordinary paper in gold/ actually names it: a prose citation
        # in section II, with the abstract saying only "GGA".
        ("the GGA potential given by Perdew and Wang 1992", "PW91"),
        ("r2SCAN", "r2SCAN"),
        ("SCAN", "SCAN"),
        ("LDA", "LDA"),
        ("HSE06", "HSE"),
    ],
)
def test_functional_families_are_recognised(text, expected):
    assert functional_family(text) == expected


@pytest.mark.parametrize("text", ["GGA", "generalized gradient approximation", "", None])
def test_a_bare_gga_does_not_resolve(text):
    """PW91, PBEsol, revPBE and BLYP are all GGAs with different equilibrium
    volumes. "GGA" names a rung of the ladder, not a functional, and guessing
    PBE from it is the silent default S8 forbids."""
    assert functional_family(text) == UNKNOWN


def test_a_potentials_training_set_is_plural():
    """MPtrj is plain PBE for most compounds and PBE+U for the transition-metal
    oxides MP applies a U to. Collapsing that to one family disqualified a PBE
    paper litbench had already scored successfully on hardware."""
    assert functional_families(MACE_MP_0) == frozenset({"PBE", "PBE+U"})


def test_specific_families_do_not_leak_into_general_ones():
    # "PBE+U" contains "PBE" as a substring; a naive scan returns both.
    assert functional_families("PBE+U") == frozenset({"PBE+U"})
    assert functional_families("r2SCAN") == frozenset({"r2SCAN"})


# --- the classification ----------------------------------------------------


def test_a_pbe_paper_against_mace_resolves():
    assessment = classify_outcome(_spec("PBE"), MACE_MP_0)
    assert assessment.outcome == Outcome.RESOLVED
    assert assessment.is_scorable


def test_a_pw91_paper_against_mace_is_out_of_distribution():
    """The M0.5 ordinary-paper regression. PW91 and PBE give *similar* lattice
    constants, which is what makes quietly equating them dangerous."""
    assessment = classify_outcome(_spec("PW91"), MACE_MP_0)
    assert assessment.outcome == Outcome.FUNCTIONAL_OUT_OF_DISTRIBUTION
    assert not assessment.is_scorable
    assert "PW91" in assessment.reason


def test_an_lda_paper_is_out_of_distribution():
    assert (
        classify_outcome(_spec("LDA"), MACE_MP_0).outcome
        == Outcome.FUNCTIONAL_OUT_OF_DISTRIBUTION
    )


def test_a_pbe_paper_against_a_pbe_only_potential_resolves():
    assert classify_outcome(_spec("PBE"), "PBE (MatPES)").outcome == Outcome.RESOLVED


def test_a_pbe_plus_u_paper_against_a_pbe_only_potential_is_out_of_distribution():
    """S4.3 names this case explicitly: the U is a free parameter the paper
    chose, so PBE+U is a different family, not a variant of PBE."""
    assert (
        classify_outcome(_spec("PBE+U"), "PBE (MatPES)").outcome
        == Outcome.FUNCTIONAL_OUT_OF_DISTRIBUTION
    )


def test_an_unresolvable_paper_functional_is_underspecified_not_a_guess():
    assessment = classify_outcome(_spec("GGA"), MACE_MP_0)
    assert assessment.outcome == Outcome.UNDERSPECIFIED


def test_an_unresolvable_potential_functional_refuses_rather_than_matching():
    assessment = classify_outcome(_spec("PBE"), "trained on some DFT data")
    assert assessment.outcome == Outcome.FUNCTIONAL_OUT_OF_DISTRIBUTION


def test_a_missing_required_field_is_underspecified():
    assessment = classify_outcome(_spec("PBE", spacegroup=None), MACE_MP_0)
    assert assessment.outcome == Outcome.UNDERSPECIFIED
    assert "spacegroup" in assessment.reason


def test_an_out_of_scope_workflow_is_classified_before_anything_else():
    """Scope first: an out-of-scope observable cannot be underspecified,
    because there is nothing to specify. Note the spec with no functional at
    all still lands here rather than in `underspecified` -- order matters.

    `ProtocolBlock.workflow` is a Literal, so a genuinely unknown string like
    "molecular_dynamics" cannot be constructed at all; the schema rejects it
    first, and `out_of_scope` is the representable version of the same state."""
    assessment = classify_outcome(_spec(None, workflow="out_of_scope"), MACE_MP_0)
    assert assessment.outcome == Outcome.OUT_OF_SCOPE


def test_no_potential_named_makes_no_functional_claim():
    assessment = classify_outcome(_spec("PBE"))
    assert assessment.outcome == Outcome.RESOLVED
    assert assessment.potential_functional_family == UNKNOWN
