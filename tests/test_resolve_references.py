"""resolve/references.py -- detecting "same settings as ref [17]".

The bias under test is asymmetric on purpose. A false positive tags a genuinely
`missing` field as `inferred_from_ref`, which understates how underspecified a
paper is -- and "what fraction of published DFT results contain enough
information to be re-run" is PLAN.md S7 M6's headline deliverable. So the
patterns are conservative, and these tests pin both directions.
"""

from __future__ import annotations

import pytest

from litbench.resolve.references import (
    ReferenceChase,
    attach_bibliography,
    find_deferrals,
    resolve_chased_fields,
)


@pytest.mark.parametrize(
    "sentence,expected",
    [
        ("The same computational settings as in Ref. [17] were used.", ["17"]),
        ("Computational details can be found in Ref. 23.", ["23"]),
        ("All parameters follow Ref. [8].", ["8"]),
        ("We used identical settings to those of our previous work [12].", ["12"]),
        ("Calculations were performed according to Ref. 5.", ["5"]),
    ],
)
def test_common_deferral_phrasings_are_detected(sentence, expected):
    chases = find_deferrals(sentence)
    assert len(chases) == 1
    assert chases[0].citation_keys == expected
    assert sentence.strip() in chases[0].evidence


def test_citation_ranges_and_lists_expand():
    assert find_deferrals("Same settings as Refs. [17, 19].")[0].citation_keys == ["17", "19"]
    assert find_deferrals("Same settings as Refs. [17-19].")[0].citation_keys == [
        "17",
        "18",
        "19",
    ]


def test_an_absurd_range_is_not_expanded():
    """A malformed match must not produce a hundred citation keys."""
    chases = find_deferrals("Same settings as Refs. [1-999].")
    assert all(len(c.citation_keys) < 50 for c in chases)


@pytest.mark.parametrize(
    "sentence",
    [
        "We used a plane-wave cutoff of 520 eV.",
        "The structure was taken from Ref. [17].",  # a structure, not settings
        "Results are compared with Ref. [17].",  # a comparison, not a deferral
        "",
    ],
)
def test_non_deferrals_are_not_flagged(sentence):
    """A false positive would mislabel a `missing` field as
    `inferred_from_ref` and understate the very thing M6 measures."""
    assert find_deferrals(sentence) == []


def test_one_chase_per_sentence_even_when_patterns_overlap():
    text = "The same computational settings as in Ref. [17] were used."
    assert len(find_deferrals(text)) == 1


def test_multiple_sentences_yield_multiple_chases():
    text = (
        "The same computational settings as in Ref. [17] were used. "
        "A plane-wave cutoff of 520 eV was applied. "
        "Phonon parameters follow Ref. 23."
    )
    chases = find_deferrals(text)
    assert [c.citation_keys for c in chases] == [["17"], ["23"]]


def test_bibliography_resolves_a_key_to_a_doi():
    chases = find_deferrals("Same settings as Ref. [17].")
    resolved = attach_bibliography(chases, {"17": "10.1234/example"})
    assert resolved[0].resolved_doi == "10.1234/example"
    assert resolved[0].is_resolvable()


def test_an_unmatched_key_stays_recorded_but_unresolvable():
    """"defers to something we could not identify" is a real state; dropping
    it would silently count the field as `missing` (PLAN.md S8)."""
    chases = find_deferrals("Same settings as Ref. [17].")
    resolved = attach_bibliography(chases, {"3": "10.1234/other"})
    assert resolved[0].resolved_doi is None
    assert not resolved[0].is_resolvable()
    assert resolved[0].citation_keys == ["17"]


def test_resolving_the_referenced_paper_is_m4_and_says_so():
    """PLAN.md S4.7: "a stub that makes a real call is worse than no stub" --
    and one returning invented settings would be worse still."""
    chase = ReferenceChase(citation_keys=["17"], evidence="x", resolved_doi="10.1234/x")
    with pytest.raises(NotImplementedError, match="M4 text extractor"):
        resolve_chased_fields(chase)
