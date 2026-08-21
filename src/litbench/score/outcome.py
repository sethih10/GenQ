"""The four-way classification every spec gets before it is scored.

PLAN.md S7 M5's headline table is "for each paper, `resolved` /
`underspecified` / `out_of_scope` / `functional_out_of_distribution`", and
S4.3 is what makes the fourth one load-bearing:

> "A uMLIP trained on MPtrj / OMat24 / MatPES learned one specific flavour of
> PBE. Comparing it against an LDA paper, or a PBE+U paper with a different U,
> measures the functional difference, not the model. **Split every reported
> number by functional family. Never average across them.**"

`Outcome` has been in `schema/spec.py` since M2 and **nothing set it** -- found
by running the M0.5 trace on an ordinary paper and discovering that litbench
would happily have scored a PW91 calculation against a PBE-trained potential
and handed the difference to S4.6 as model error. That is the same class of
bug as the elastic-constant unit error: a plausible number with nothing to
stop it.

The rule here is conservative in one specific direction. An unrecognised
functional string is **never** treated as a match. `functional_unknown` is a
refusal to score, not a shrug: S8's "never default silently" applies most
sharply to the field that decides whether a comparison means anything at all.
"""

from __future__ import annotations

import re
from typing import Optional

from pydantic import BaseModel

from litbench.schema.spec import BenchmarkSpec, Outcome

# Canonical functional families. The key is what we compare on; the patterns
# are matched against the paper's own words, which are not standardised.
#
# Deliberately NOT a fuzzy match. "GGA" alone does not resolve to PBE -- PW91,
# PBEsol, revPBE, AM05 and BLYP are all GGAs with different lattice constants,
# and a paper that says only "GGA" has not said which. That is a real and
# common state (measured: the first ordinary paper sampled for M0.5 said
# exactly that in its abstract, and named PW91 only in section II).
_FUNCTIONAL_FAMILIES: dict[str, tuple[str, ...]] = {
    # "and" appears in prose citations -- "the GGA potential given by Perdew
    # and Wang 1992" is how the ordinary paper in gold/ actually names PW91,
    # and without it the paper reads as having no functional at all.
    "PBE": (r"\bPBE\b", r"perdew[\s,\-]*(and\s+)?burke[\s,\-]*(and\s+)?ernzerhof"),
    "PBE+U": (r"\bPBE\s*\+\s*U\b", r"\bGGA\s*\+\s*U\b", r"\bDFT\s*\+\s*U\b"),
    "PBEsol": (r"\bPBEsol\b", r"\bPBE[\s\-]*sol\b"),
    "PW91": (r"\bPW91\b", r"perdew[\s\-]*(and\s+)?wang"),
    "revPBE": (r"\brevPBE\b",),
    "LDA": (r"\bLDA\b", r"local\s+density\s+approximation", r"\bCA\-PZ\b", r"\bPZ81\b"),
    "SCAN": (r"\bSCAN\b",),
    "r2SCAN": (r"\br2SCAN\b", r"\brtwoSCAN\b"),
    "HSE": (r"\bHSE(06|03)?\b",),
    "PBE0": (r"\bPBE0\b", r"\bPBEh\b"),
    "BLYP": (r"\bB3LYP\b", r"\bBLYP\b"),
    "vdW": (r"\bvdW\-DF2?\b", r"\boptB\d*b?\-vdW\b", r"\bDFT\-D[23]\b"),
}

# Order matters: the most specific pattern must win. "PBE+U" contains "PBE",
# and "r2SCAN" contains "SCAN", so a naive first-match returns the wrong
# family and the whole check becomes decoration.
_MATCH_ORDER: tuple[str, ...] = (
    "PBE+U", "r2SCAN", "PBEsol", "revPBE", "PBE0", "HSE", "PBE",
    "PW91", "SCAN", "LDA", "BLYP", "vdW",
)

UNKNOWN = "functional_unknown"


def functional_families(text: Optional[str]) -> frozenset[str]:
    """Every functional family named in a string.

    A *potential's* training set is genuinely plural: `mace-mp-0` is trained on
    MPtrj at "PBE/PBE+U (Materials Project settings)" -- plain PBE for most
    compounds, PBE+U for the transition-metal oxides and fluorides MP applies a
    U to. Collapsing that to one family is not a simplification, it is wrong:
    the first version of this returned `PBE+U` (most specific match wins) and
    promptly disqualified the Bosoni PBE paper that litbench had already scored
    successfully on real hardware. Caught because that regression was visible;
    a potential whose training set we had never scored against would not have
    been.

    Matches are masked as they are found, most specific first, so that "PBE+U"
    on its own yields `{PBE+U}` and not `{PBE, PBE+U}` -- the substring problem
    that makes a naive scan useless here. Same masking idiom as
    `resolve/references.py::split_sentences`, and for the same reason.
    """
    if not text:
        return frozenset()
    found: set[str] = set()
    remaining = text
    for family in _MATCH_ORDER:
        for pattern in _FUNCTIONAL_FAMILIES[family]:
            if re.search(pattern, remaining, re.IGNORECASE):
                found.add(family)
                remaining = re.sub(pattern, " ", remaining, flags=re.IGNORECASE)
    return frozenset(found)


def functional_family(text: Optional[str]) -> str:
    """The single family a *paper* used.

    Papers use one functional; potentials train on several. Returns
    `functional_unknown` rather than guessing -- a bare "GGA" lands here on
    purpose, see the module docstring. When a string names more than one
    family, the most specific wins, which is what `_MATCH_ORDER` encodes.
    """
    families = functional_families(text)
    if not families:
        return UNKNOWN
    for family in _MATCH_ORDER:
        if family in families:
            return family
    return UNKNOWN


class OutcomeAssessment(BaseModel):
    outcome: Outcome
    reason: str
    paper_functional_family: str = UNKNOWN
    potential_functional_family: str = UNKNOWN

    @property
    def is_scorable(self) -> bool:
        return self.outcome == Outcome.RESOLVED


def classify_outcome(
    spec: BenchmarkSpec,
    potential_training_functional: Optional[str] = None,
    known_workflows: Optional[frozenset[str]] = None,
) -> OutcomeAssessment:
    """PLAN.md S7 M5's four-way call, made before anything is scored.

    Order is not arbitrary. Scope is checked first because an out-of-scope
    observable cannot be underspecified -- there is nothing to specify. The
    functional check comes last among the disqualifiers because it is the only
    one that depends on *which potential* the spec is about to be run with.
    """
    workflows = known_workflows or frozenset({"equation_of_state", "elastic", "phonon"})

    if spec.protocol.workflow not in workflows:
        return OutcomeAssessment(
            outcome=Outcome.OUT_OF_SCOPE,
            reason=(
                f"workflow '{spec.protocol.workflow}' is not one of {sorted(workflows)}; "
                "PLAN.md S1 scopes v0 to static/ground-state observables"
            ),
        )

    if not spec.can_be_approved():
        missing = []
        if spec.system.spacegroup.is_missing():
            missing.append("system.spacegroup")
        if spec.method.functional.is_missing():
            missing.append("method.functional")
        return OutcomeAssessment(
            outcome=Outcome.UNDERSPECIFIED,
            reason=f"required field(s) missing: {', '.join(missing) or 'unknown'}",
        )

    paper_family = functional_family(
        str(spec.method.functional.value) if spec.method.functional.value else None
    )
    potential_families = functional_families(potential_training_functional)

    if paper_family == UNKNOWN:
        return OutcomeAssessment(
            outcome=Outcome.UNDERSPECIFIED,
            reason=(
                f"the paper's functional {spec.method.functional.value!r} does not resolve "
                "to a known family. S4.3 stratifies every number by functional family, so "
                "a number that cannot be stratified cannot be reported"
            ),
            paper_functional_family=paper_family,
            potential_functional_family="+".join(sorted(potential_families)) or UNKNOWN,
        )

    if potential_training_functional is None:
        # Nothing to compare against yet -- classification without a potential
        # is still useful (it is what `litbench review` shows), and claiming a
        # match here would be inventing one.
        return OutcomeAssessment(
            outcome=Outcome.RESOLVED,
            reason="spec resolves; no potential named, so no functional comparison was made",
            paper_functional_family=paper_family,
        )

    potential_label = "+".join(sorted(potential_families)) or UNKNOWN

    if not potential_families:
        return OutcomeAssessment(
            outcome=Outcome.FUNCTIONAL_OUT_OF_DISTRIBUTION,
            reason=(
                f"the potential's training functional {potential_training_functional!r} does "
                "not resolve to a known family, so no comparison can be justified. S4.3 makes "
                "the training functional first-class precisely so this is checkable"
            ),
            paper_functional_family=paper_family,
            potential_functional_family=potential_label,
        )

    if paper_family not in potential_families:
        return OutcomeAssessment(
            outcome=Outcome.FUNCTIONAL_OUT_OF_DISTRIBUTION,
            reason=(
                f"the paper used {paper_family} and the potential was trained on "
                f"{potential_label}. S4.3: comparing them 'measures the functional "
                "difference, not the model'"
            ),
            paper_functional_family=paper_family,
            potential_functional_family=potential_label,
        )

    return OutcomeAssessment(
        outcome=Outcome.RESOLVED,
        reason=f"{paper_family} paper against a {potential_label}-trained potential",
        paper_functional_family=paper_family,
        potential_functional_family=potential_label,
    )
