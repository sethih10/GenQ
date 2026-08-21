"""AGENT 1: the document loader, the evidence check, and the eval.

Every test here runs offline against a fake model response. That is
deliberate and it is what makes them useful: the behaviour worth pinning down
is what the agent does with a *dishonest* answer, and the only way to test
that reliably is to hand it one.
"""

from __future__ import annotations

import pytest

from litbench.agents.text_extractor.agent import TextExtractorAgent
from litbench.agents.text_extractor.eval import score_extraction, spec_to_fields
from litbench.extract.document import DocumentError, Document, normalise

PAPER = (
    "We performed calculations using VASP with the PBE functional and a "
    "plane-wave cutoff of 520 eV. The Brillouin zone was sampled with an "
    "8x8x8 Monkhorst-Pack mesh. The equilibrium lattice constant is 5.47 A."
)


def _fake_llm(monkeypatch, payload: dict):
    """Patch the one network call, returning `payload` as the model's answer."""
    import json

    from litbench.agents import llm

    def fake_chat(prompt, model=llm.DEFAULT_MODEL, system=None, **kwargs):
        return llm.LLMResponse(
            text=json.dumps(payload), model=model, usage={}, wall_seconds=0.0, attempts=1
        )

    monkeypatch.setattr("litbench.agents.llm.chat", fake_chat)


# --- the evidence check, which is the load-bearing part --------------------


def test_a_stated_field_with_real_evidence_is_kept(monkeypatch):
    _fake_llm(monkeypatch, {"method": {"functional": {
        "value": "PBE", "source": "stated", "evidence": "using VASP with the PBE functional"}}})
    result = TextExtractorAgent().extract_full(PAPER)
    assert result.method.functional.value == "PBE"
    assert not result.hallucinated


def test_a_stated_field_with_invented_evidence_is_discarded(monkeypatch):
    """The one defence that does not depend on the model being honest. A model
    can invent a plausible field, a plausible unit and a plausible sentence --
    it cannot make that sentence appear in the PDF."""
    _fake_llm(monkeypatch, {"method": {"cutoff": {
        "value": 400.0, "source": "stated",
        "evidence": "an energy cutoff of 400 eV was employed throughout"}}})
    result = TextExtractorAgent().extract_full(PAPER)
    assert result.method.cutoff.is_missing()
    assert result.method.cutoff.value is None
    assert len(result.hallucinated) == 1
    assert result.hallucinated[0].value == 400.0


def test_a_stated_field_with_no_evidence_at_all_is_discarded(monkeypatch):
    # S7 M4: "a field without one is rejected by the validator, not accepted
    # with low confidence."
    _fake_llm(monkeypatch, {"method": {"cutoff": {
        "value": 400.0, "source": "stated", "evidence": None}}})
    result = TextExtractorAgent().extract_full(PAPER)
    assert result.method.cutoff.is_missing()


def test_evidence_matching_survives_whitespace_and_case(monkeypatch):
    """PDF text layers reflow. Rejecting a correct extraction because the model
    normalised a space would make the check useless."""
    _fake_llm(monkeypatch, {"method": {"functional": {
        "value": "PBE", "source": "stated",
        "evidence": "USING   VASP\nwith the PBE functional"}}})
    result = TextExtractorAgent().extract_full(PAPER)
    assert result.method.functional.value == "PBE"


def test_not_applicable_is_not_reported_as_missing(monkeypatch):
    """`not_applicable` asserts the field cannot apply; `missing` says the
    paper is silent. S7 M6 counts the second, so conflating them corrupts the
    headline number."""
    _fake_llm(monkeypatch, {"method": {"cutoff": {
        "value": None, "source": "not_applicable", "evidence": "LCAO formalism"}}})
    result = TextExtractorAgent().extract_full(PAPER)
    assert result.method.cutoff.source.value == "not_applicable"
    assert [r.source for r in result.reports] == ["not_applicable"]


def test_an_unknown_source_tag_becomes_missing_not_an_exception(monkeypatch):
    _fake_llm(monkeypatch, {"method": {"functional": {
        "value": "PBE", "source": "probably", "evidence": "using VASP"}}})
    result = TextExtractorAgent().extract_full(PAPER)
    assert result.method.functional.is_missing()


def test_observables_carry_their_evidence(monkeypatch):
    _fake_llm(monkeypatch, {"observables": {"lattice_a": {
        "value": 5.47, "unit": "angstrom", "source": "stated",
        "evidence": "The equilibrium lattice constant is 5.47 A"}}})
    result = TextExtractorAgent().extract_full(PAPER)
    assert result.observables[0]["name"] == "lattice_a"
    assert result.observables[0]["value"] == 5.47
    assert result.observables[0]["evidence"]


# --- the loader ------------------------------------------------------------


def test_a_scanned_pdf_is_refused_not_returned_empty():
    """Near-empty text handed to an extractor produces a full set of
    fabricated `missing` fields, silently. S7 M6 counts `missing`."""
    document = Document(
        text="a" * 50, n_pages=10, source_path="x.pdf", sha256="d", loader="pypdf"
    )
    assert document.looks_scanned()


def test_hyphenated_line_breaks_are_rejoined():
    # "exchange-\ncorrelation" would otherwise never match a quoted span.
    assert "exchangecorrelation" in normalise("exchange-\ncorrelation").replace("-", "")


def test_missing_pdf_raises_document_error():
    from litbench.extract.document import load_pdf

    with pytest.raises(DocumentError):
        load_pdf("definitely-not-here.pdf")


# --- the eval --------------------------------------------------------------


def _gold():
    return {
        "functional": {"source": "stated", "value": "PBE"},
        "cutoff": {"source": "stated", "value": 520.0},
        "smearing": {"source": "missing", "value": None},
        "hubbard_u": {"source": "not_applicable", "value": None},
    }


def test_eval_separates_a_miss_from_a_fabrication():
    """S7 M4 forbids averaging these into one number, and this is why: a miss
    understates the literature, a fabrication corrupts a benchmark."""
    report = score_extraction(_gold(), {
        "functional": {"source": "stated", "value": "PBE"},
        "cutoff": {"source": "missing", "value": None},           # missed
        "smearing": {"source": "stated", "value": 0.05},          # fabricated
        "hubbard_u": {"source": "not_applicable", "value": None},
    })
    verdicts = {s.field: s.verdict for s in report.scores}
    assert verdicts["cutoff"] == "missed"
    assert verdicts["smearing"] == "fabricated"
    assert report.fabrication_rate() == pytest.approx(0.5)
    assert report.recall_on_stated() == pytest.approx(0.5)


def test_eval_scores_a_disagreeing_value_as_wrong_not_missed():
    report = score_extraction(_gold(), {"functional": {"source": "stated", "value": "LDA"}})
    assert [s.verdict for s in report.scores if s.field == "functional"] == ["wrong_value"]


def test_eval_tolerates_a_partial_string_answer():
    """The gold quotes the paper's full phrase; the agent returns the salient
    part. Scoring that wrong would measure verbosity, not extraction."""
    gold = {"code": {"source": "stated",
                     "value": "electronic structure package from the Ames Laboratory"}}
    report = score_extraction(gold, {"code": {"source": "stated", "value": "Ames Laboratory package"}})
    assert report.scores[0].verdict == "correct"


def test_eval_tolerates_float_formatting():
    report = score_extraction({"B0": {"source": "stated", "value": 183.0}},
                      {"B0": {"source": "stated", "value": 183}})
    assert report.scores[0].verdict == "correct"


def test_fields_from_spec_flattens_every_block():
    spec = {
        "method": {"functional": {"source": "stated", "value": "PBE"}},
        "system": {"formula": "Si", "spacegroup": {"source": "stated", "value": 227}},
        "protocol": {"params": {"eos_fit_form": {"source": "stated", "value": "vinet"}}},
        "observables": [{"name": "B0", "source": "stated", "value": 88.5}],
    }
    flat = spec_to_fields(spec)
    assert set(flat) == {"functional", "formula", "spacegroup", "eos_fit_form", "B0"}
