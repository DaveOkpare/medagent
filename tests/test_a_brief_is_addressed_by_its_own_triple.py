"""A segment's brief is addressed by the triple that names it, and the address round-trips."""

import sys
from pathlib import Path
from typing import Any, Dict

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data.corpus_files import read
from data.segment_details import (
    A_LINK_TO_THE_BRIEF,
    BETWEEN_THE_PARTS_OF_AN_ADDRESS,
    THE_BRIEF_ITSELF,
    as_a_details_id,
    every_brief_of,
    every_segment_of,
    the_briefs_relinked,
    the_briefs_unlinked,
    the_segments_by_address,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
# What the corpus holds today, so a drop or a duplicate in the addressing is caught as a number
# rather than as a later merge landing a brief on the wrong segment.
EVERY_BRIEF_IN_THE_CORPUS = 16672
BRIEFS_OF_THE_MAIN_COHORT = 14222
# Each cohort's conversations, read through the one reader, so the briefs are joined back in
# whether they are stored here or in the file of their own beside this one.
COHORT_SEEDS = {"main": "session_seeds.json", "eval": "session_seeds_eval.json"}


def _read(filename: str) -> Any:
    """One corpus file, brief included."""
    return read(DATA_DIR / filename)


THE_CONVERSATIONS = {cohort: _read(seeds) for cohort, seeds in COHORT_SEEDS.items()}


def _as_conversations(**briefs: str) -> Dict[str, Any]:
    """One record's conversations, a segment per brief, named `SEG-01`, `SEG-02`, ..."""
    return {"PT000001": {"sessions": [{"session_id": "S-001", "segments": [
        {"segment_id": segment_id, THE_BRIEF_ITSELF: written}
        for segment_id, written in briefs.items()]}]}}


def test_a_segment_is_found_by_its_own_address() -> None:
    seeds = _as_conversations(**{"SEG-01": "the first brief", "SEG-02": "the second"})
    found = the_segments_by_address(seeds)
    assert sorted(found) == ["PT000001|S-001|SEG-01", "PT000001|S-001|SEG-02"]
    assert found["PT000001|S-001|SEG-02"] is seeds["PT000001"]["sessions"][0]["segments"][1]


def test_conversations_holding_no_segment_find_nothing() -> None:
    assert the_segments_by_address({}) == {}
    assert the_segments_by_address({"PT000001": {"sessions": []}}) == {}


def test_an_address_is_the_three_parts_joined() -> None:
    assert as_a_details_id("PT000017", "S-019", "SEG-01") == "PT000017|S-019|SEG-01"


@pytest.mark.parametrize("part", ["PT00|01", "S|001", "SEG|01"])
def test_a_part_carrying_the_separator_is_refused_rather_than_made_ambiguous(part: str) -> None:
    with pytest.raises(ValueError):
        as_a_details_id(part, part, part)


def test_taking_the_briefs_out_leaves_a_link_in_their_place() -> None:
    seeds = _as_conversations(**{"SEG-01": "the first brief", "SEG-02": "the second"})
    taken = the_briefs_unlinked(seeds)
    assert taken == {"PT000001|S-001|SEG-01": "the first brief",
                     "PT000001|S-001|SEG-02": "the second"}
    for segment in seeds["PT000001"]["sessions"][0]["segments"]:
        assert THE_BRIEF_ITSELF not in segment
        assert segment[A_LINK_TO_THE_BRIEF] in taken


def test_the_briefs_go_back_where_their_own_address_names() -> None:
    seeds = _as_conversations(**{"SEG-01": "the first brief", "SEG-02": "the second"})
    taken = the_briefs_unlinked(seeds)
    assert the_briefs_relinked(seeds, taken) == 2
    assert seeds == _as_conversations(**{"SEG-01": "the first brief", "SEG-02": "the second"})


def test_the_briefs_go_back_whatever_order_they_come_in() -> None:
    """A batch's results arrive in no particular order, so the address has to carry the merge."""
    seeds = _as_conversations(**{"SEG-01": "the first brief", "SEG-02": "the second"})
    taken = the_briefs_unlinked(seeds)
    the_briefs_relinked(seeds, dict(reversed(list(taken.items()))))
    held = seeds["PT000001"]["sessions"][0]["segments"]
    assert [segment[THE_BRIEF_ITSELF] for segment in held] == ["the first brief", "the second"]


def test_only_some_of_the_briefs_may_go_back() -> None:
    """A half-finished batch stores what it has, and the rest keep the brief they carry."""
    seeds = _as_conversations(**{"SEG-01": "the first brief", "SEG-02": "the second"})
    assert the_briefs_relinked(seeds, {"PT000001|S-001|SEG-02": "rewritten"}) == 1
    held = seeds["PT000001"]["sessions"][0]["segments"]
    assert [segment[THE_BRIEF_ITSELF] for segment in held] == ["the first brief", "rewritten"]


def test_a_brief_naming_no_segment_raises_rather_than_being_dropped() -> None:
    seeds = _as_conversations(**{"SEG-01": "the first brief"})
    with pytest.raises(ValueError):
        the_briefs_relinked(seeds, {"PT000999|S-001|SEG-01": "for nobody"})


def test_no_briefs_at_all_is_not_an_error() -> None:
    seeds = _as_conversations(**{"SEG-01": "the first brief"})
    assert the_briefs_relinked(seeds, {}) == 0
    assert seeds == _as_conversations(**{"SEG-01": "the first brief"})


def test_conversations_with_no_sessions_hold_no_briefs() -> None:
    assert every_segment_of({}) == []
    assert every_segment_of({"PT000001": {}}) == []
    assert every_segment_of({"PT000001": {"sessions": []}}) == []
    assert the_briefs_unlinked({"PT000001": {"sessions": [{"session_id": "S-001",
                                                           "segments": []}]}}) == {}


def test_a_segment_holding_no_brief_is_left_alone() -> None:
    """Taking out what is not there must not leave a link to a brief nothing holds."""
    seeds = {"PT000001": {"sessions": [{"session_id": "S-001",
                                        "segments": [{"segment_id": "SEG-01"}]}]}}
    assert the_briefs_unlinked(seeds) == {}
    segment = seeds["PT000001"]["sessions"][0]["segments"][0]
    assert A_LINK_TO_THE_BRIEF not in segment


def test_a_brief_already_taken_out_is_not_taken_twice() -> None:
    seeds = _as_conversations(**{"SEG-01": "the first brief"})
    assert the_briefs_unlinked(seeds) == {"PT000001|S-001|SEG-01": "the first brief"}
    assert the_briefs_unlinked(seeds) == {}


@pytest.mark.parametrize("cohort", sorted(COHORT_SEEDS))
def test_every_segment_in_the_corpus_has_its_own_address(cohort: str) -> None:
    """`segment_id` is one of four values and `session_id` one of forty-five; the triple is not."""
    addressed = [held[A_LINK_TO_THE_BRIEF] for held in every_segment_of(THE_CONVERSATIONS[cohort])]
    assert len(addressed) == len(set(addressed))


@pytest.mark.parametrize("cohort", sorted(COHORT_SEEDS))
def test_no_part_of_an_address_carries_the_separator(cohort: str) -> None:
    for held in every_segment_of(THE_CONVERSATIONS[cohort]):
        assert held[A_LINK_TO_THE_BRIEF].count(BETWEEN_THE_PARTS_OF_AN_ADDRESS) == 2


def test_every_segment_in_the_corpus_holds_a_brief() -> None:
    counted = sum(len(every_brief_of(seeds)) for seeds in THE_CONVERSATIONS.values())
    assert counted == EVERY_BRIEF_IN_THE_CORPUS
    assert len(every_brief_of(THE_CONVERSATIONS["main"])) == BRIEFS_OF_THE_MAIN_COHORT


@pytest.mark.parametrize("cohort", sorted(COHORT_SEEDS))
def test_taking_the_corpus_briefs_out_and_putting_them_back_changes_nothing(cohort: str) -> None:
    """The round trip is what lets a rewrite be stored apart from the conversations.

    The file is read again rather than reusing the shared copy, because this is the one test that
    takes the briefs out of it.
    """
    seeds = _read(COHORT_SEEDS[cohort])
    before = every_brief_of(seeds)
    taken = the_briefs_unlinked(seeds)
    assert taken == before
    assert the_briefs_relinked(seeds, taken) == len(taken)
    assert every_brief_of(seeds) == before
    assert not [held for held in every_segment_of(seeds)
                if A_LINK_TO_THE_BRIEF in held["segment"]]
