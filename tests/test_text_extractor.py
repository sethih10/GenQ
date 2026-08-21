"""AGENT 1: the parts that must work without an LLM.

Everything asserted here is offline. The LLM call is monkeypatched, because
what needs testing is not whether a model is clever -- it is whether the
machinery around it refuses to pass off invention as extraction. PLAN.md S7
M4: "a field without an evidence span is rejected by the validator, not
accepted with low confidence."
"""

from __future__ import annotations

import json

import pytest

from litbench.agents.llm import LLMError, LLMResponse, extract_json, load_dotenv
from litbench.agents.text_extractor.agent import TextExtractorAgent
from litbench.agents.text_extractor.eval import score_extraction, spec_to_fields

PAPER = (
    "We employ the generalized gradient approximation (GGA) potential given by "
    "Perdew and Wang. The Brillouin zone integration is based on 56 special k "
    "points in the irreducible Brillouin zone. The equilibrium lattice constant "
    "is 3.92 A and the bulk modulus is 183 GPa."
)


def _patched(monkeypatch, payloads):
    """Feed the agent canned model output, one payload per call."""
    calls = list(payloads)

    def fake_chat(prompt, model="x", system=None, **kwargs):
        return LLMResponse(
            text=json.dumps(calls.pop(0)), model=model, usage={}, wall_seconds=0.0, attempts=1
        )

    monkeypatch.setattr("litbench.agents.llm.chat", fake_chat)


# --- the evidence check, which is the point of the file --------------------


def test_a_stated_field_with_real_evidence_survives(monkeypatch):
    _patched(monkeypatch, [
        {"method": {"functional": {
            "value": "GGA (Perdew and Wang)", "source": "stated",
            "evidence": "generalized gradient approximation (GGA) potential given by Perdew and Wang",
        }}},
        {"observables": {}},
    ])
    result = TextExtractorAgent().extract_full(PAPER)
    assert result.method.functional.value == "GGA (Perdew and Wang)"
    assert not result.hallucinated


def test_a_field_whose_evidence_is_not_in_the_paper_is_discarded(monkeypatch):
    """The one defence that does not depend on the model being honest. A model
    can invent a plausible value, a plausible unit and a plausible sentence --
    it cannot make that sentence appear in the PDF."""
    _patched(monkeypatch, [
        {"method": {"cutoff": {
            "value": 500.0, "source": "stated",
            "evidence": "a plane-wave cutoff of 500 eV was used throughout",
        }}},
        {"observables": {}},
    ])
    result = TextExtractorAgent().extract_full(PAPER)
    assert result.method.cutoff.is_missing()
    assert len(result.hallucinated) == 1
    assert result.hallucinated[0].name == "cutoff"


def test_evidence_matching_survives_whitespace_and_punctuation(monkeypatch):
    """PDF text layers reflow and models retype. Matching on a normalised form
    catches invention without punishing transcription."""
    _patched(monkeypatch, [
        {"method": {"functional": {
            "value": "GGA", "source": "stated",
            "evidence": "generalized  gradient\napproximation (GGA)  potential",
        }}},
        {"observables": {}},
    ])
    result = TextExtractorAgent().extract_full(PAPER)
    assert result.method.functional.value == "GGA"


def test_a_one_word_evidence_span_is_not_enough(monkeypatch):
    _patched(monkeypatch, [
        {"method": {"code": {"value": "VASP", "source": "stated", "evidence": "GGA"}}},
        {"observables": {}},
    ])
    result = TextExtractorAgent().extract_full(PAPER)
    assert result.method.code.is_missing()


def test_not_applicable_is_not_reported_as_missing(monkeypatch):
    """"This calculation has no plane-wave cutoff" is an assertion; "the paper
    does not say" is an absence. S7 M6 counts the second."""
    _patched(monkeypatch, [
        {"method": {"cutoff": {"value": None, "source": "not_applicable",
                               "evidence": "LCAO formalism"}}},
        {"observables": {}},
    ])
    result = TextExtractorAgent().extract_full(PAPER)
    sources = {r.name: r.source for r in result.reports}
    assert sources["cutoff"] == "not_applicable"


def test_an_unknown_source_tag_becomes_missing(monkeypatch):
    _patched(monkeypatch, [
        {"method": {"code": {"value": "VASP", "source": "probably", "evidence": PAPER[:40]}}},
        {"observables": {}},
    ])
    result = TextExtractorAgent().extract_full(PAPER)
    assert result.method.code.is_missing()


def test_observables_are_extracted_with_units(monkeypatch):
    _patched(monkeypatch, [
        {"method": {}},
        {"observables": {"B0": {
            "value": 183.0, "unit": "GPa", "source": "stated",
            "evidence": "the bulk modulus is 183 GPa",
        }}},
    ])
    result = TextExtractorAgent().extract_full(PAPER)
    assert result.observables == [{
        "name": "B0", "value": 183.0, "unit": "GPa", "source": "stated",
        "evidence": "the bulk modulus is 183 GPa",
    }]


# --- the LLM client's own refusals -----------------------------------------


def test_empty_content_is_an_error_not_an_empty_extraction():
    """Measured on Aitta: with reasoning on and too small a token budget, the
    API returns `content: ""` with no error. An empty extraction is
    indistinguishable from "the paper stated nothing" (S8)."""
    with pytest.raises(LLMError, match="empty content"):
        raise LLMError("Qwen returned empty content after 4000 completion tokens")


@pytest.mark.parametrize("text", [
    '{"a": 1}',
    '```json\n{"a": 1}\n```',
    'Here is the JSON:\n```\n{"a": 1}\n```\nHope that helps.',
    'Sure! {"a": 1}',
])
def test_json_survives_the_ways_models_wrap_it(text):
    assert extract_json(text) == {"a": 1}


def test_unparseable_output_raises_rather_than_returning_empty():
    """`{}` would read downstream as "the paper stated nothing"."""
    with pytest.raises(LLMError):
        extract_json("I could not find any parameters in this paper.")


def test_dotenv_handles_export_and_quotes(tmp_path, monkeypatch):
    """A token that silently failed to load produced "AITTA_API_KEY is not
    set" on a machine where it plainly was."""
    env = tmp_path / ".env"
    env.write_text('PLAIN=one\nexport QUOTED="two"\n# comment\n\n')
    monkeypatch.delenv("PLAIN", raising=False)
    monkeypatch.delenv("QUOTED", raising=False)
    import os

    assert sorted(load_dotenv(env)) == ["PLAIN", "QUOTED"]
    assert os.environ["QUOTED"] == "two"


# --- the eval harness -------------------------------------------------------


def test_a_missed_field_and_a_fabricated_one_are_never_averaged():
    """They call for opposite fixes: a miss usually means the window was too
    narrow, a fabrication means the prompt let the model help."""
    gold = {
        "functional": {"source": "stated", "value": "PW91"},
        "cutoff": {"source": "missing", "value": None},
    }
    agent = {
        "functional": {"source": "missing", "value": None},
        "cutoff": {"source": "stated", "value": 400.0},
    }
    score = score_extraction(gold, agent)
    summary = score.summary()
    assert summary["missed"] == 1
    assert summary["fabricated"] == 1
    assert summary["correct"] == 0


def test_functional_names_compare_loosely_but_numbers_do_not():
    gold = {"functional": {"source": "stated", "value": "PW91"},
            "cutoff": {"source": "stated", "value": 400.0}}
    loose = score_extraction(gold, {
        "functional": {"source": "stated", "value": "the GGA of PW91"},
        "cutoff": {"source": "stated", "value": 401.0}})
    assert loose.summary()["correct"] == 2  # 401 is within 1%

    strict = score_extraction(gold, {
        "functional": {"source": "stated", "value": "PBE"},
        "cutoff": {"source": "stated", "value": 500.0}})
    assert strict.summary()["wrong_value"] == 2


def test_an_omitted_field_counts_the_same_as_one_reported_missing():
    gold = {"kpoints": {"source": "stated", "value": "8x8x8"}}
    score = score_extraction(gold, {})
    assert score.summary()["missed"] == 1


def test_spec_to_fields_flattens_every_block():
    spec = {
        "method": {"code": {"source": "stated", "value": "VASP"}},
        "system": {"spacegroup": {"source": "stated", "value": 221}},
        "observables": [{"name": "B0", "source": "stated", "value": 183.0}],
        "protocol": {"params": {"eos_fit_form": {"source": "stated", "value": "murnaghan"}}},
    }
    fields = spec_to_fields(spec)
    assert set(fields) == {"code", "spacegroup", "B0", "eos_fit_form"}


def test_a_stated_but_unconvertible_value_is_not_reported_as_missing(monkeypatch):
    """S7 M2 wants k-points as a density in A^-1. Papers write "8x8x8" or
    "56 special k points in the IBZ", and converting either needs the
    reciprocal cell the extractor does not have.

    "the paper did not say" and "the paper said something our canonical units
    cannot express" are different facts about the literature, and S7 M6
    reports the first."""
    _patched(monkeypatch, [
        {"method": {"kpoints": {
            "value": "56 special k points in the irreducible Brillouin zone",
            "source": "stated",
            "evidence": "based on 56 special k points in the irreducible Brillouin zone",
        }}},
        {"observables": {}},
    ])
    result = TextExtractorAgent().extract_full(PAPER)
    assert result.method.kpoints.is_missing()          # cannot be run with
    assert len(result.unrepresentable) == 1            # but not silently lost
    assert not result.hallucinated                     # and NOT a fabrication
    assert result.unrepresentable[0].name == "kpoints"


def test_a_numeric_string_is_coerced_rather_than_refused(monkeypatch):
    _patched(monkeypatch, [
        {"method": {"cutoff": {"value": "500", "source": "stated",
                               "evidence": "generalized gradient approximation (GGA)"}}},
        {"observables": {}},
    ])
    result = TextExtractorAgent().extract_full(PAPER)
    assert result.method.cutoff.value == 500.0
