"""Per-agent evaluation for AGENT 1. PLAN.md S7 M4's acceptance criterion:

> "each agent's `eval.py` reports field-level precision/recall against the M1
> gold set, broken down by field -- a text-extractor miss and a VLM-extractor
> miss are different bugs, live in different `agents/<name>/eval.py` runs, and
> must not be reported as one number. Report precision separately for `stated`
> vs `inferred` fields -- they will differ a lot and the aggregate number hides
> it."

Lives here, beside the agent, not in `extract/` -- NOTES/agent-layout.md.

**The scoring rule is not accuracy.** Four outcomes matter and they are not
interchangeable:

- `correct`      : agent and gold agree on the tag, and on the value if there is one.
- `missed`       : the paper states it, the agent said `missing`. A **fabricated
                   `missing`** -- the error that corrupts S7 M6's headline number,
                   which is a count of missing fields.
- `fabricated`   : the agent claims `stated` where the gold says `missing`. The
                   error that silently poisons a benchmark.
- `wrong_value`  : both say `stated`, values disagree.

`missed` and `fabricated` are counted separately and never averaged into one
"accuracy", because they call for opposite fixes: a `missed` field usually
means the extraction window was too narrow, and a `fabricated` one means the
prompt let the model help.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Any, Optional

Verdict = str  # "correct" | "missed" | "fabricated" | "wrong_value" | "tag_differs"


@dataclass
class FieldScore:
    field: str
    gold_source: str
    agent_source: str
    gold_value: Any = None
    agent_value: Any = None
    verdict: Verdict = "correct"
    note: str = ""


@dataclass
class AgentScore:
    scores: list[FieldScore] = dc_field(default_factory=list)

    def by_verdict(self, verdict: Verdict) -> list[FieldScore]:
        return [s for s in self.scores if s.verdict == verdict]

    @property
    def n(self) -> int:
        return len(self.scores)

    def precision_on_stated(self) -> Optional[float]:
        """Of the fields the agent claimed the paper states, how many did?

        The denominator is the agent's claims, so this is the number that says
        whether an extraction can be trusted where it speaks.
        """
        claimed = [s for s in self.scores if s.agent_source == "stated"]
        if not claimed:
            return None
        good = [s for s in claimed if s.verdict == "correct"]
        return len(good) / len(claimed)

    def recall_on_stated(self) -> Optional[float]:
        """Of the fields the paper actually states, how many did the agent find?

        The denominator is the gold, so this is the number that says whether a
        `missing` in the output means anything -- which is S7 M6's deliverable.
        """
        available = [s for s in self.scores if s.gold_source == "stated"]
        if not available:
            return None
        found = [s for s in available if s.agent_source == "stated" and s.verdict == "correct"]
        return len(found) / len(available)

    def fabrication_rate(self) -> Optional[float]:
        """Of everything the agent claimed the paper states, how much was not
        there at all.

        Reported separately from precision, and named loudly, because it is
        not the same kind of error as the rest. A `missed` field understates
        what the literature contains and is recoverable -- usually it means
        the text window was wrong, not the model. A **fabricated** field puts
        a value into a spec that the paper never gave, survives the review
        gate if nobody checks the span, and reaches a benchmark. S8 is written
        against exactly this, so it gets its own number rather than being
        averaged into an accuracy figure that hides it.
        """
        claimed = [s for s in self.scores if s.agent_source == "stated"]
        if not claimed:
            return None
        return len(self.by_verdict("fabricated")) / len(claimed)

    def summary(self) -> dict[str, Any]:
        return {
            "n_fields": self.n,
            "correct": len(self.by_verdict("correct")),
            "missed": len(self.by_verdict("missed")),
            "fabricated": len(self.by_verdict("fabricated")),
            "wrong_value": len(self.by_verdict("wrong_value")),
            "tag_differs": len(self.by_verdict("tag_differs")),
            "precision_on_stated": self.precision_on_stated(),
            "recall_on_stated": self.recall_on_stated(),
            "fabrication_rate": self.fabrication_rate(),
        }


# Words that carry no identifying information, so their presence or absence
# must not decide whether two answers agree.
_STOPWORDS = frozenset(
    "a an the of from for with using in on at and or is was were to by".split()
)


def _tokens(value: Any) -> set[str]:
    words = "".join(ch if ch.isalnum() else " " for ch in str(value).lower()).split()
    return {w for w in words if w not in _STOPWORDS}


def _values_agree(gold: Any, agent: Any, rel_tol: float = 0.005, field: str = "") -> bool:
    """Whether two answers are the same answer.

    Numbers compare to `rel_tol`, which absorbs rounding and unit formatting
    without letting a genuinely different value through.

    Strings compare by **token overlap**, not substring or equality. The gold
    annotation quotes the paper's full phrase and the agent returns the
    salient part of it -- measured, on the first real run: gold "electronic
    structure package from the Ames Laboratory" against agent "Ames Laboratory
    package". Those are the same answer; a substring test scores them wrong
    because the word order differs, and that would be measuring verbosity
    rather than extraction.

    Not lenient enough to merge two real answers: "PBE" and "LDA" share no
    tokens.

    **The functional is the exception, and it needs the canonical normaliser
    rather than token overlap.** Gold "PW91 (Perdew and Wang 1992)" against
    agent "GGA potential given by Perdew and Wang" is one answer written two
    ways, and they overlap in only two tokens. Grading that as a disagreement
    would penalise the extractor for being less terse than the annotator --
    while the pipeline itself, in `score/outcome.py`, already treats both as
    PW91 when deciding whether the paper is scorable at all. Using a stricter
    test here than the pipeline applies would report a working extractor as
    broken.
    """
    if gold is None or agent is None:
        return gold is None and agent is None

    if field == "functional":
        from litbench.score.outcome import UNKNOWN, functional_family

        gold_family = functional_family(str(gold))
        agent_family = functional_family(str(agent))
        if gold_family != UNKNOWN or agent_family != UNKNOWN:
            # "GGA" resolving to UNKNOWN on one side and PW91 on the other is
            # a REAL disagreement -- it is exactly the abstract-vs-section-II
            # trap this paper contains -- so it is reported, not merged.
            return gold_family == agent_family
    if isinstance(gold, (int, float)) and isinstance(agent, (int, float)):
        if not isinstance(gold, bool) and not isinstance(agent, bool):
            scale = max(abs(float(gold)), 1e-9)
            return abs(float(gold) - float(agent)) / scale < rel_tol

    gold_tokens, agent_tokens = _tokens(gold), _tokens(agent)
    if not gold_tokens or not agent_tokens:
        return str(gold).strip().lower() == str(agent).strip().lower()
    smaller, larger = (
        (gold_tokens, agent_tokens)
        if len(gold_tokens) <= len(agent_tokens)
        else (agent_tokens, gold_tokens)
    )
    return len(smaller & larger) / len(smaller) >= 0.6


def score_extraction(
    gold: dict[str, dict[str, Any]], agent: dict[str, dict[str, Any]]
) -> AgentScore:
    """Compare one agent extraction against one hand annotation.

    Both are `{field_name: {"source": ..., "value": ...}}`. Fields present in
    the gold but absent from the agent's output count as `missing` -- an
    omitted field and a field reported `missing` are the same claim.
    """
    out = AgentScore()
    for name in sorted(set(gold) | set(agent)):
        g = gold.get(name) or {"source": "missing", "value": None}
        a = agent.get(name) or {"source": "missing", "value": None}
        gs, as_ = str(g.get("source", "missing")), str(a.get("source", "missing"))
        gv, av = g.get("value"), a.get("value")

        if gs == "stated" and as_ != "stated":
            verdict, note = "missed", "the paper states this; the agent did not report it"
        elif as_ == "stated" and gs in ("missing", "not_applicable"):
            verdict, note = "fabricated", f"agent claims stated, gold says {gs}"
        elif gs == "stated" and as_ == "stated" and not _values_agree(gv, av, field=name):
            verdict, note = "wrong_value", ""
        elif gs != as_:
            verdict, note = "tag_differs", f"gold {gs}, agent {as_}"
        else:
            verdict, note = "correct", ""

        out.scores.append(
            FieldScore(
                field=name,
                gold_source=gs,
                agent_source=as_,
                gold_value=gv,
                agent_value=av,
                verdict=verdict,
                note=note,
            )
        )
    return out


def spec_to_fields(spec_dict: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Flatten a spec-shaped dict into `{field: {source, value}}` for scoring."""
    out: dict[str, dict[str, Any]] = {}
    for block in ("method", "system"):
        for name, raw in (spec_dict.get(block) or {}).items():
            if isinstance(raw, dict) and "source" in raw:
                out[name] = {"source": raw.get("source"), "value": raw.get("value")}
    formula = (spec_dict.get("system") or {}).get("formula")
    if isinstance(formula, str) and formula and formula != "<VERIFY>":
        # Carried as a bare string in the spec (System.formula is not a Field),
        # but it IS extracted and the gold annotation scores it.
        out["formula"] = {"source": "stated", "value": formula}
    for observable in spec_dict.get("observables") or []:
        out[observable["name"]] = {
            "source": observable.get("source"),
            "value": observable.get("value"),
        }
    for name, raw in ((spec_dict.get("protocol") or {}).get("params") or {}).items():
        if isinstance(raw, dict) and "source" in raw:
            out[name] = {"source": raw.get("source"), "value": raw.get("value")}
    return out


def load_fields(path: Path) -> dict[str, dict[str, Any]]:
    """Read either shape of annotation into `{field: {source, value}}`.

    Two shapes exist on purpose:

    - **Spec-shaped** -- a hand-written `specs/*.yaml`. The gold is then the
      same artefact type as the agent's output, which means it can be run
      through the rest of the pipeline and is not a parallel format to
      maintain.
    - **`fields:`-shaped** -- `gold/papers/*.yaml`. A gold annotation carries
      things a spec cannot: `corrected_from` when the answer key itself was
      wrong, and notes on why a field is unconvertible. Losing that would make
      the answer key unauditable, and an unauditable answer key is worse than
      none -- it looks authoritative.
    """
    import yaml

    data = yaml.safe_load(path.read_text())
    if isinstance(data, dict) and "fields" in data:
        return {
            name: {"source": raw.get("source"), "value": raw.get("value")}
            for name, raw in (data["fields"] or {}).items()
            if isinstance(raw, dict)
        }
    return spec_to_fields(data)


def main(argv: list[str] | None = None) -> int:
    import argparse

    import yaml

    parser = argparse.ArgumentParser(description="agent 1 field-level eval (PLAN.md S7 M4)")
    parser.add_argument("--gold", type=Path, required=True, help="hand-annotated spec YAML")
    parser.add_argument("--agent", type=Path, required=True, help="agent-proposed spec YAML")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    gold = load_fields(args.gold)
    agent = load_fields(args.agent)
    score = score_extraction(gold, agent)

    width = max(len(s.field) for s in score.scores) + 1
    for s in score.scores:
        mark = {"correct": "ok  ", "missed": "MISS", "fabricated": "FAB ",
                "wrong_value": "VAL ", "tag_differs": "tag "}[s.verdict]
        print(
            f"{mark} {s.field:<{width}} gold={s.gold_source:<16} agent={s.agent_source:<16}"
            + (f"  {s.note}" if s.note else "")
        )
    summary = score.summary()
    print("\n" + json.dumps(summary, indent=2))
    print(
        "\nprecision_on_stated: of what the agent claimed the paper states, how much it did."
        "\nrecall_on_stated:    of what the paper states, how much the agent found."
        "\n`missed` and `fabricated` are NOT averaged: a miss usually means the extraction"
        "\nwindow was too narrow, a fabrication means the prompt let the model help."
    )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {"summary": summary, "fields": [s.__dict__ for s in score.scores]}, indent=2
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
