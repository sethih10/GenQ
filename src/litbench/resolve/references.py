"""Chasing "same settings as ref [17]".

PLAN.md S3 lists this module; S7 M1 makes `inferred_from_ref` one of the four
`SourceTag` values a gold-set annotator must choose between. It is the reason
that tag exists: a paper that says "computational details follow Ref. 17" has
not stated its cutoff, but it has not *withheld* it either, and collapsing
those two into `missing` would overstate how underspecified the literature is —
which is the headline number M6 reports.

**What lives here is the deterministic half only**, and the split is
deliberate:

- *Detection* — finding the sentence that defers, and working out which
  bibliography entry it defers to — is string matching over text the extractor
  already has. No LLM, no network, testable, and it belongs here.
- *Resolution* — obtaining the referenced paper and extracting the fields it
  states — is another extraction, on another PDF, and it is M4 work that needs
  the agents in `agents/` plus a way to fetch the reference. `ReferenceChase`
  is the record that says "this field is deferred, here is where to", and
  `resolve_chased_fields` is where that lands when M4 exists.

The failure this guards against: silently treating a deferred field as
`missing` and letting it become a sweep axis (S4.4), inflating the protocol
bound with uncertainty the paper did not actually have.
"""

from __future__ import annotations

import re
from typing import Optional

from pydantic import BaseModel

# A deferral is two things in one sentence: a cue that says "the method is
# elsewhere", and a citation saying where. Splitting the two keeps each half
# readable and independently testable -- one regex trying to span both ends up
# matching nothing, which is how the first version of this failed.
#
# The cues are deliberately narrow. A false positive tags a genuinely `missing`
# field as `inferred_from_ref` and understates how underspecified a paper is --
# and that fraction is S7 M6's headline deliverable, so an error in that
# direction corrupts the result this project exists to produce.

_SETTINGS = (
    r"(?:computational\s+|simulation\s+)?"
    r"(?:settings?|parameters?|details?|protocols?|procedures?|methodolog(?:y|ies)|setup)"
)

_DEFERRAL_CUES: tuple[re.Pattern, ...] = (
    # "the same computational settings as ...", "identical parameters to ..."
    re.compile(rf"(?:same|identical)\s+{_SETTINGS}", re.IGNORECASE),
    # "computational details can be found in ...", "parameters are given in ..."
    re.compile(
        rf"{_SETTINGS}\s+(?:can\s+be\s+found|are\s+(?:given|described|reported|listed)"
        r"|follow(?:s|ed)?)",
        re.IGNORECASE,
    ),
    # "... were performed according to Ref. 5", "following Ref. [8]"
    re.compile(r"(?:following|follows|followed|according\s+to)\s+refs?\.?\s*\[?\d", re.IGNORECASE),
)

# "[17]", "[17, 19]", "[17-19]", "Ref. 23", "Refs. 17, 19".
_CITATION_PATTERNS: tuple[re.Pattern, ...] = (
    re.compile(r"\[\s*(?P<key>\d{1,3}(?:\s*[,-]\s*\d{1,3})*)\s*\]"),
    re.compile(r"refs?\.?\s*(?P<key>\d{1,3}(?:\s*[,-]\s*\d{1,3})*)", re.IGNORECASE),
)


# Abbreviations whose trailing period is not a sentence end. "Ref." is the
# critical one and the reason this function exists at all: a naive split on
# `[.!?]\s+` cuts "settings as in Ref. [17]" in half, leaving the deferral cue
# in one fragment and the citation in the next, so nothing is ever detected.
_ABBREVIATIONS = (
    "Ref", "Refs", "Eq", "Eqs", "Fig", "Figs", "Tab", "Tabs", "Sec", "Secs",
    "Chap", "Vol", "No", "Nos", "approx", "ca", "cf", "vs", "pp", "al",
)
_ABBREV_RE = re.compile(
    r"\b(" + "|".join(_ABBREVIATIONS) + r")\.(?=\s)", re.IGNORECASE
)
_DOTTED_RE = re.compile(r"\b(e\.g|i\.e|et\s+al)\.(?=\s)", re.IGNORECASE)
_SENTINEL = "\x00"


def split_sentences(text: str) -> list[str]:
    """Sentence split that survives scientific abbreviations."""
    masked = _ABBREV_RE.sub(lambda m: m.group(1) + _SENTINEL, text)
    masked = _DOTTED_RE.sub(lambda m: m.group(1).replace(".", _SENTINEL) + _SENTINEL, masked)
    return [
        part.replace(_SENTINEL, ".")
        for part in re.split(r"(?<=[.!?])\s+", masked)
        if part.strip()
    ]


class ReferenceChase(BaseModel):
    """One "we did what Ref. N did" statement, located but not yet resolved."""

    field: Optional[str] = None  # which spec field it governs, if known
    citation_keys: list[str]  # e.g. ["17"] or ["17", "18"]
    evidence: str  # the sentence, kept verbatim for the review gate (S6.2)
    resolved_doi: Optional[str] = None  # filled by `attach_bibliography`

    def is_resolvable(self) -> bool:
        """Whether we know *which paper* to chase. Knowing that is not the
        same as having chased it -- that is M4."""
        return self.resolved_doi is not None


def find_deferrals(text: str) -> list[ReferenceChase]:
    """Locate deferral statements in a methods section.

    Returns one `ReferenceChase` per match, with the matched sentence as
    evidence. S7 M4 requires every field to carry an evidence span, and a
    field tagged `inferred_from_ref` needs the deferring sentence as its span
    -- not the referenced paper's text, which we may never have.
    """
    chases: list[ReferenceChase] = []
    for sentence in split_sentences(text):
        sentence = sentence.strip()
        if not any(cue.search(sentence) for cue in _DEFERRAL_CUES):
            continue
        keys = _citation_keys(sentence)
        if not keys:
            # A deferral with nothing to defer *to*. Recording it with no key
            # would be worse than skipping it: the field is genuinely missing.
            continue
        chases.append(ReferenceChase(citation_keys=keys, evidence=sentence))
    return chases


def _citation_keys(sentence: str) -> list[str]:
    """Every citation key in a sentence, deduplicated, in order of appearance."""
    keys: list[str] = []
    for pattern in _CITATION_PATTERNS:
        for match in pattern.finditer(sentence):
            for key in _split_keys(match.group("key")):
                if key not in keys:
                    keys.append(key)
    return keys


def _split_keys(raw: str) -> list[str]:
    """"17, 18" -> ["17", "18"]; "17-19" -> ["17", "18", "19"]."""
    keys: list[str] = []
    for part in re.split(r"\s*,\s*", raw.strip()):
        span = re.fullmatch(r"(\d{1,3})\s*-\s*(\d{1,3})", part)
        if span:
            low, high = int(span.group(1)), int(span.group(2))
            if low <= high and high - low < 50:  # a sane citation range
                keys.extend(str(n) for n in range(low, high + 1))
                continue
        if part.isdigit():
            keys.append(part)
    return keys


def attach_bibliography(
    chases: list[ReferenceChase], bibliography: dict[str, str]
) -> list[ReferenceChase]:
    """Map citation keys to DOIs using the paper's own bibliography.

    `bibliography` is `{citation_key: doi}`, which the extractor produces from
    the reference list. A key with no entry stays `resolved_doi=None` -- the
    deferral is still recorded, because "this paper defers to something we
    could not identify" is a real and reportable state, and quietly dropping it
    would count the field as `missing` (S8).
    """
    out: list[ReferenceChase] = []
    for chase in chases:
        doi = next((bibliography[k] for k in chase.citation_keys if k in bibliography), None)
        out.append(chase.model_copy(update={"resolved_doi": doi}))
    return out


def resolve_chased_fields(chase: ReferenceChase) -> dict:
    """Extract the deferred settings from the referenced paper.

    Not implemented, and not stubbed with a plausible return value. This needs
    the referenced PDF (a control-plane fetch) and a second run of the M4 text
    extractor over it. PLAN.md S4.7: "a stub that makes a real call is worse
    than no stub", and a stub that returns invented settings would be worse
    still -- it would manufacture exactly the `stated`-looking fields this
    whole project exists to distinguish from real ones.
    """
    raise NotImplementedError(
        "chasing a reference means extracting from another paper: it needs the "
        f"referenced work (doi={chase.resolved_doi!r}) fetched on the control "
        "plane and run through the M4 text extractor. Until M4 exists, a "
        "deferred field is tagged inferred_from_ref with this chase as its "
        "evidence, and stays unresolved."
    )
