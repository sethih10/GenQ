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
    # The paper stated this, verifiably, and the schema cannot hold the value.
    # A distinct outcome from both "stated" and "missing" -- see
    # TextExtractorAgent._coerce.
    unrepresentable: bool = False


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

    @property
    def unrepresentable(self) -> list[FieldReport]:
        return [r for r in self.reports if r.unrepresentable]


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
        self, paper_text: str, target: str | None = None
    ) -> ExtractionResult:
        """Two calls: method fields from the methods section, reported values
        from the front of the paper.

        Split because Aitta's gateway caps request duration -- one 24k-char
        prompt 504s from the proxy while the model is still working -- and
        because the two field classes live in different parts of a paper.
        """
        from litbench.agents.llm import chat, extract_json
        from litbench.agents.text_extractor.prompts import (
            SYSTEM,
            method_prompt,
            observable_prompt,
        )
        from litbench.extract.document import method_window, observable_window

        # `target` is S6.1's L0/L1 human-supplied scope. Honouring it keeps
        # localization failure out of field-extraction accuracy, which is why
        # S4.7 makes the localizer a separate agent.
        if target:
            index = paper_text.lower().find(target.lower())
            if index != -1:
                method_text = observable_text = paper_text[index : index + 14000]
            else:
                method_text = observable_text = paper_text[:14000]
        else:
            method_text, _ = method_window(paper_text)
            observable_text = observable_window(paper_text)

        # Verify evidence against the union of BOTH windows -- "the text we
        # showed the model" is what the check is really asking about, and a
        # model answering the methods call may legitimately quote a sentence
        # it saw in the front matter. Verifying against one window at a time
        # discarded a correct `formula` and `spacegroup`.
        result = ExtractionResult(method=MethodBlock())

        method_payload, method_response = self._call(
            chat, extract_json, method_prompt(method_text), SYSTEM
        )
        result.model = method_response.model
        result.usage = dict(method_response.usage)
        result.wall_seconds = method_response.wall_seconds

        haystack = _normalise_for_match(method_text + "\n" + observable_text)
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

        observable_payload, observable_response = self._call(
            chat, extract_json, observable_prompt(observable_text), SYSTEM
        )
        result.wall_seconds += observable_response.wall_seconds
        for key, value in (observable_response.usage or {}).items():
            if isinstance(value, (int, float)):
                result.usage[key] = result.usage.get(key, 0) + value

        for name, raw in (observable_payload.get("observables") or {}).items():
            parsed = self._to_field(name, raw, haystack, result)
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
        return result

    def _call(self, chat, extract_json, prompt: str, system: str):
        response = chat(prompt, model=self.model, system=system)
        return extract_json(response.text), response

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

        coerced, problem = self._coerce(name, value)
        if problem:
            # The paper DOES state this and the quote checks out -- the schema
            # simply cannot hold the value. Recorded as its own outcome, not
            # folded into `missing`: "the paper did not say" and "the paper
            # said something our canonical units cannot express" are different
            # facts about the literature, and S7 M6 reports the first.
            result.reports.append(
                FieldReport(
                    name=name,
                    source="missing",
                    value=value,
                    evidence_verified=verified,
                    unrepresentable=True,
                    note=problem,
                )
            )
            return Field.missing()

        result.reports.append(
            FieldReport(name=name, source=source, value=coerced, evidence_verified=verified)
        )
        return Field(value=coerced, source=SourceTag(source), evidence=evidence)

    @staticmethod
    def _coerce(name: str, value: Any) -> tuple[Any, str]:
        """Fit an extracted value to the schema's type, or say why it will not.

        `MethodBlock.kpoints` is a `Field[float]` carrying a **density in
        A^-1** -- S7 M2 is explicit: "in A^-1 not raw grid counts". Papers do
        not write densities. They write "8x8x8 Monkhorst-Pack" or "56 special
        k points in the IBZ", and converting either needs the reciprocal cell,
        which the extractor does not have and must not guess.

        So a stated-but-unconvertible k-point sampling is reported as such
        rather than crashing the run or being coerced to a plausible number.
        The schema is right and the paper is unconvertible; both are true, and
        the gold annotation for the M0.5 ordinary paper predicted exactly this
        collision before the extractor hit it.
        """
        from litbench.schema.spec import MethodBlock

        annotation = MethodBlock.model_fields.get(name)
        if annotation is None or value is None:
            return value, ""
        wants_number = name in {"cutoff", "kpoints", "smearing", "hubbard_u"}
        if wants_number and not isinstance(value, (int, float)):
            try:
                return float(str(value).strip()), ""
            except (TypeError, ValueError):
                return None, (
                    f"stated as {str(value)[:60]!r}, which is not a value the schema can "
                    f"hold: {name} is canonically numeric (S7 M2 wants k-points as a "
                    "density in A^-1, not a grid or a count) and converting it needs the "
                    "cell. Recorded here, not guessed."
                )
        if name == "all_electron" and not isinstance(value, bool):
            text = str(value).strip().lower()
            if text in {"true", "yes"}:
                return True, ""
            if text in {"false", "no"}:
                return False, ""
            return None, f"stated as {str(value)[:40]!r}, not a boolean"
        return value, ""

    @staticmethod
    def _evidence_in_source(evidence: Any, haystack: str) -> bool:
        if not isinstance(evidence, str) or len(evidence.strip()) < _MIN_EVIDENCE_CHARS:
            return False
        return _normalise_for_match(evidence) in haystack
