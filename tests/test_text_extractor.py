"""AGENT 1: the evidence-span check, and the failure modes around it.

PLAN.md S7 M4: "Every field must carry an evidence span; a field without one
is rejected by the validator, not accepted with low confidence."

No LLM is called here. The agent's job is split so that the part that decides
what to *believe* is pure and testable without a network: `_to_field` takes
the model's parsed JSON and the source text, and everything interesting
happens there. That is deliberate -- a check that can only be exercised by
spending money on an API call is a check that stops being exercised.
"""

from __future__ import annotations

import pytest

from litbench.agents.llm import LLMError, extract_json, load_dotenv
from litbench.agents.text_extractor.agent import TextExtractorAgent, ExtractionResult
from litbench.schema.spec import MethodBlock, SourceTag

SOURCE = (
    "II. METHODS AND COMPUTATIONAL DETAILS We employ the generalized gradient "
    "approximation (GGA) potential given by Perdew and Wang 1992. The Brillouin "
    "zone integration is based on 56 special k points in the irreducible "
    "Brillouin zone."
)


def _agent():
    return TextExtractorAgent(model="qwen3.6-27b")


def _field(agent, name, raw, source_text=SOURCE):
    from litbench.agents.text_extractor.agent import _normalise_for_match

    result = ExtractionResult(method=MethodBlock())
    parsed = agent._to_field(name, raw, _normalise_for_match(source_text), result)
    return parsed, result


# --- the check that stops invention ---------------------------------------


def test_a_quoted_span_that_is_in_the_paper_is_kept():
    agent = _agent()
    parsed, result = _field(agent, "functional", {
        "value": "PW91", "source": "stated",
        "evidence": "generalized gradient approximation (GGA) potential given by Perdew and Wang",
    })
    assert parsed.value == "PW91"
    assert parsed.source == SourceTag.STATED
    assert result.reports[0].evidence_verified is True


def test_a_fabricated_span_discards_the_value():
    """The one defence that does not depend on the model being honest. A model
    inventing "a cutoff of 500 eV was used" produces a plausible field, a
    plausible unit and a plausible sentence -- but it cannot make that sentence
    appear in the PDF."""
    agent = _agent()
    parsed, result = _field(agent, "cutoff", {
        "value": 500.0, "source": "stated",
        "evidence": "a plane-wave cutoff of 500 eV was used throughout",
    })
    assert parsed.value is None
    assert parsed.source == SourceTag.MISSING
    assert result.hallucinated and result.hallucinated[0].name == "cutoff"
    assert "500" in result.hallucinated[0].note


def test_whitespace_and_case_differences_do_not_count_as_invention():
    """PDF text layers reflow and models retype. Matching on a normalised form
    catches invention without punishing transcription."""
    agent = _agent()
    parsed, _ = _field(agent, "kpoints", {
        "value": "56 special k points", "source": "stated",
        "evidence": "56  SPECIAL   k\npoints in the irreducible Brillouin zone",
    })
    assert parsed.value == "56 special k points"


def test_a_stated_field_with_no_evidence_is_rejected():
    agent = _agent()
    parsed, result = _field(agent, "code", {"value": "VASP", "source": "stated", "evidence": None})
    assert parsed.source == SourceTag.MISSING
    assert result.hallucinated


def test_a_stated_field_with_a_uselessly_short_span_is_rejected():
    # "GGA" appears in the source, but three characters is not evidence.
    agent = _agent()
    parsed, _ = _field(agent, "functional", {
        "value": "PBE", "source": "stated", "evidence": "GGA"
    })
    assert parsed.source == SourceTag.MISSING


# --- the states that are not `stated` --------------------------------------


def test_missing_survives_untouched():
    agent = _agent()
    parsed, result = _field(agent, "smearing", {"value": None, "source": "missing", "evidence": None})
    assert parsed.source == SourceTag.MISSING
    assert result.reports[0].evidence_verified is None  # nothing to verify


def test_not_applicable_is_not_verified_against_the_text():
    """`not_applicable` is an assertion about the *kind* of calculation, not a
    quotation. An LCAO paper has no plane-wave cutoff to quote."""
    agent = _agent()
    parsed, _ = _field(agent, "cutoff", {
        "value": None, "source": "not_applicable", "evidence": "LCAO formalism"
    })
    assert parsed.source == SourceTag.NOT_APPLICABLE


def test_an_unknown_source_tag_becomes_missing():
    agent = _agent()
    parsed, result = _field(agent, "cutoff", {"value": 400, "source": "probably", "evidence": "x"})
    assert parsed.source == SourceTag.MISSING
    assert "probably" in result.reports[0].note


def test_a_malformed_field_object_becomes_missing():
    agent = _agent()
    parsed, _ = _field(agent, "cutoff", "400 eV")
    assert parsed.source == SourceTag.MISSING


# --- transport ------------------------------------------------------------


def test_json_survives_fencing_and_preamble():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Here you go:\n{"a": 1}\nHope that helps!') == {"a": 1}


def test_unparseable_output_raises_rather_than_returning_empty():
    """`{}` reads downstream as "the paper stated nothing", which is a
    fabricated measurement of S7 M6's headline number."""
    with pytest.raises(LLMError):
        extract_json("I could not find any method parameters in this paper.")


def test_dotenv_handles_export_and_quotes(tmp_path, monkeypatch):
    """The first version handled bare KEY=value only, so a real token failed
    to load and reported itself as "not set" on a machine where it plainly was."""
    env = tmp_path / ".env"
    env.write_text('PLAIN=one\n\nexport QUOTED="two"\n# comment=ignored\n')
    monkeypatch.delenv("PLAIN", raising=False)
    monkeypatch.delenv("QUOTED", raising=False)
    import os

    assert set(load_dotenv(env)) == {"PLAIN", "QUOTED"}
    assert os.environ["PLAIN"] == "one"
    assert os.environ["QUOTED"] == "two"


def test_dotenv_does_not_override_the_real_environment(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("KEY=from_file\n")
    monkeypatch.setenv("KEY", "from_shell")
    load_dotenv(env)
    import os

    assert os.environ["KEY"] == "from_shell"
