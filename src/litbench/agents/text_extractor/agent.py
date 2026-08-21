"""AGENT 1 implementation (PLAN.md S4.7): satisfies the
`litbench.extract.method_extractor.MethodExtractor` Protocol.

Reads paper *text* and returns method fields. Figures belong to agent 2, and
cross-model voting to agent 3; keeping those apart is what makes M4's
acceptance criterion -- per-agent, per-field precision/recall -- mean anything.

**The evidence-span check is the load-bearing part of this file.** S7 M4:
"Every field must carry an evidence span; a field without one is rejected by
the validator, not accepted with low confidence." So every `stated` field the
model returns is verified to be a real, verbatim substring of the text we
actually sent. A field whose quote is not in the source is downgraded to
`missing` and recorded as a hallucination, not silently kept.

That check is cheap and it is the only defence that does not itself depend on
the model being honest. A model that invents "a cutoff of 500 eV was used"
produces a plausible field, a plausible unit and a plausible sentence; the one
thing it cannot do is make that sentence appear in the PDF.

One scope note, and it is a deliberate departure from a literal reading of
S4.7. That section assigns "observables" to agent 2, which reads *figures*.
But papers state observables in prose and tables at least as often -- SrTiO3's
lattice constant and bulk modulus are both in its abstract -- and those belong
to no agent under a literal split. They are extracted here, in a separate
output field, so the two paths stay separately measurable: a text-stated
observable and a figure-read observable have different failure modes and must
not be scored as one number.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field as dc_field
from typing import Any, Optional

from litbench.schema.spec import Field, MethodBlock, SourceTag

# How much of a quoted span must match the source for us to believe it. Not
# 1.0: PDF text layers reflow, ligatures and en-dashes survive extraction
# inconsistently, and a model retyping a sentence will normalise whitespace.
# Matching on a normalised form with a generous window catches invention
# without punishing transcription.
_MIN_EVIDENCE_CHARS = 12


def _normalise_for_match(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


@dataclass
class FieldReport:
    """What happened to one field, for the per-agent eval S7 M4 asks for."""

    name: str
    source: str
    value: Any = None
    evidence_verified: Optional[bool] = None
    note: str = ""


@dataclass
class ExtractionResult:
    method: MethodBlock
    system: dict[str, Any] = dc_field(default_factory=dict)
    observables: list[dict[str, Any]] = dc_field(default_factory=list)
    reports: list[FieldReport] = dc_field(default_factory=list)
    model: str = ""
    usage: dict[str, Any] = dc_field(default_factory=dict)
    wall_seconds: float = 0.0

    @property
    def hallucinated(self) -> list[FieldReport]:
        return [r for r in self.reports if r.evidence_verified is False]


class TextExtractorAgent:
    """Implements `MethodExtractor` (extract/method_extractor.py)."""

    def __init__(self, model: str = "qwen3.6-27b", verify_evidence: bool = True):
        self.model = model
        self.verify_evidence = verify_evidence

    # --- the Protocol ------------------------------------------------------

    def extract(self, paper_text: str, target: str | None = None) -> MethodBlock:
        return self.extract_full(paper_text, target=target).method

    # --- the full result, which the CLI wants ------------------------------

    def extract_full(
        self,
        paper_text: str,
        target: str | None = None,
        observable_text: str | None = None,
    ) -> ExtractionResult:
        """Two calls, not one: method fields, then observables.

        Split because Aitta's gateway times out (HTTP 504) around ~300 s and a
        single combined call over a 14k-character window exceeded it, while
        two ~6k calls each finish in ~4 minutes. It is also the better shape:
        the two have different failure modes, and S7 M4 wants them reported
        separately rather than pooled into one accuracy number.

        `observable_text` defaults to `paper_text` but is usually a *different*
        slice -- results are previewed in the abstract, methods are in section
        II, and sending one where the other belongs is how a stated value gets
        reported as `missing`.
        """
        from litbench.agents.llm import chat, extract_json
        from litbench.agents.text_extractor.prompts import (
            SYSTEM,
            method_prompt,
            observable_prompt,
        )

        # `target` is S6.1's L0/L1 human-supplied scope. Honouring it here
        # keeps localization failure out of field-extraction accuracy, which
        # is exactly why S4.7 makes the localizer a separate agent.
        text = paper_text
        if target:
            index = paper_text.lower().find(target.lower())
            if index != -1:
                text = paper_text[index : index + 12000]

        result = ExtractionResult(method=MethodBlock())

        method_response = chat(method_prompt(text), model=self.model, system=SYSTEM)
        method_payload = extract_json(method_response.text)
        haystack = _normalise_for_match(text)

        method_fields: dict[str, Any] = {}
        for name, raw in (method_payload.get("method") or {}).items():
            parsed = self._to_field(name, raw, haystack, result)
            if parsed is not None:
                method_fields[name] = parsed
        allowed = set(MethodBlock.model_fields)
        result.method = MethodBlock(
            **{k: v for k, v in method_fields.items() if k in allowed}
        )

        for name, raw in (method_payload.get("system") or {}).items():
            parsed = self._to_field(name, raw, haystack, result)
            if parsed is not None:
                result.system[name] = parsed

        obs_text = observable_text or paper_text
        obs_response = chat(observable_prompt(obs_text), model=self.model, system=SYSTEM)
        obs_payload = extract_json(obs_response.text)
        obs_haystack = _normalise_for_match(obs_text)

        for name, raw in (obs_payload.get("observables") or {}).items():
            parsed = self._to_field(name, raw, obs_haystack, result)
            if parsed is not None and parsed.value is not None:
                result.observables.append(
                    {
                        "name": name,
                        "value": parsed.value,
                        "unit": (raw or {}).get("unit"),
                        "source": parsed.source.value,
                        "evidence": parsed.evidence,
                    }
                )

        result.model = method_response.model
        result.usage = {
            k: method_response.usage.get(k, 0) + obs_response.usage.get(k, 0)
            for k in ("prompt_tokens", "completion_tokens", "total_tokens")
        }
        result.wall_seconds = method_response.wall_seconds + obs_response.wall_seconds
        return result

    # --- the part that stops invention -------------------------------------

    def _to_field(
        self, name: str, raw: Any, haystack: str, result: ExtractionResult
    ) -> Optional[Field]:
        if not isinstance(raw, dict):
            result.reports.append(
                FieldReport(name=name, source="missing", note="malformed field object")
            )
            return Field.missing()

        source = str(raw.get("source") or "missing").lower()
        value = raw.get("value")
        evidence = raw.get("evidence")

        if source not in {t.value for t in SourceTag}:
            result.reports.append(
                FieldReport(name=name, source="missing", note=f"unknown source {source!r}")
            )
            return Field.missing()

        if source == "missing" or value is None:
            # `not_applicable` and `inferred_from_ref` both legitimately carry
            # a null value, and they are NOT the same claim as `missing`:
            # "this calculation has no plane-wave cutoff" is an assertion,
            # "the paper does not say" is an absence. Collapsing them here
            # made the report say `missing` while the spec said
            # `not_applicable` -- and S7 M6 counts `missing`.
            result.reports.append(
                FieldReport(name=name, source=source, evidence_verified=None)
            )
            return (
                Field.missing()
                if source == "missing"
                else Field(value=None, source=SourceTag(source), evidence=evidence)
            )

        verified: Optional[bool] = None
        if self.verify_evidence and source == SourceTag.STATED.value:
            verified = self._evidence_in_source(evidence, haystack)
            if not verified:
                # Downgraded, not dropped and not kept. S7 M4 rejects a field
                # without a usable evidence span; recording *why* is what makes
                # the hallucination rate a number the eval can report.
                result.reports.append(
                    FieldReport(
                        name=name,
                        source="missing",
                        value=value,
                        evidence_verified=False,
                        note=(
                            "evidence span not found verbatim in the text sent to the "
                            f"model; claimed value {value!r} discarded"
                        ),
                    )
                )
                return Field.missing()

        result.reports.append(
            FieldReport(name=name, source=source, value=value, evidence_verified=verified)
        )
        return Field(value=value, source=SourceTag(source), evidence=evidence)

    @staticmethod
    def _evidence_in_source(evidence: Any, haystack: str) -> bool:
        if not isinstance(evidence, str) or len(evidence.strip()) < _MIN_EVIDENCE_CHARS:
            return False
        return _normalise_for_match(evidence) in haystack
