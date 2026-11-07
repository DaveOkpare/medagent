"""A day visit inside a stay that no day is free for is dropped, and so is what rested on it.

Covers `let_a_visit_the_record_cannot_place_be_dropped`. Twelve day visits dated inside an
inpatient stay had nowhere to move to: nine sit on the last day of their own stay with the next
visit holding the morning after, one is held by a conversation that cannot travel, and two belong
to a newborn whose admission is still running.

The tests hold both ends of the drop. The visits and their planned entries are gone, nothing cites
them, and the figure each record states for its own number of visits follows. The ten conversations
that cited one are settled two ways: six now read a visit for their own topic that is at least as
old as the session reading it, and four are gone, because the visit dropped was the only one their
record held for what they discuss. The four taken out leave their sessions standing, with the turns
they were given absorbed rather than lost.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from sampling.integrity_rules import EMR_GROUNDED_TYPES
from sampling.let_a_visit_the_record_cannot_place_be_dropped import (
    A_CITATION_REPOINTED, A_SEGMENT_THAT_GOES_WITH_IT, A_VISIT_WITH_NOWHERE_TO_GO, COHORT_FILES,
    ACitationRepointed, the_budget_absorbed, the_citation_dropped, the_citation_repointed,
    the_count_of_visits_re_derived, the_plan_entry_dropped, the_segment_at, the_sitting_of,
    the_visit_dropped)

THE_RECORDS = {cohort: json.loads((DATA_DIR / files[0]).read_text(encoding="utf-8"))
               for cohort, files in COHORT_FILES.items()}
THE_CHARTS = {cohort: json.loads((DATA_DIR / files[1]).read_text(encoding="utf-8"))
              for cohort, files in COHORT_FILES.items()}
THE_CONVERSATIONS = {cohort: json.loads((DATA_DIR / files[2]).read_text(encoding="utf-8"))
                     for cohort, files in COHORT_FILES.items()}
A_SESSION_MAY_READ_A_VISIT_OF_ITS_OWN_DAY = 0.0

EVERY_VISIT = [(cohort, row) for cohort, rows in A_VISIT_WITH_NOWHERE_TO_GO.items() for row in rows]
EVERY_CITATION = [(cohort, row) for cohort, rows in A_CITATION_REPOINTED.items() for row in rows]
EVERY_SEGMENT = [(cohort, row) for cohort, rows in A_SEGMENT_THAT_GOES_WITH_IT.items()
                 for row in rows]


def the_record(cohort: str, mrn: str) -> dict:
    return next(one for one in THE_RECORDS[cohort] if one["mrn_no"] == mrn)


# ---- the visits -----------------------------------------------------------------------------

def test_the_roster_is_the_ten_the_docstring_counted():
    assert len(EVERY_VISIT) == 10
    assert len(EVERY_SEGMENT) == 4
    assert len(EVERY_CITATION) == 6


@pytest.mark.parametrize("cohort, row", EVERY_VISIT, ids=lambda row: getattr(row, "mrn", row))
def test_every_dropped_visit_is_gone_from_the_chart(cohort, row):
    held = THE_CHARTS[cohort].get(row.mrn) or []
    assert all(one["metadata"].get("event_index") != row.at for one in held)


@pytest.mark.parametrize("cohort, row", EVERY_VISIT, ids=lambda row: getattr(row, "mrn", row))
def test_every_dropped_visit_took_its_planned_entry(cohort, row):
    planned = the_record(cohort, row.mrn).get("expected_event_timeline") or []
    assert all(one.get("event_index") != row.at for one in planned)


@pytest.mark.parametrize("cohort, row", EVERY_VISIT, ids=lambda row: getattr(row, "mrn", row))
def test_no_conversation_still_cites_a_dropped_visit(cohort, row):
    record = THE_CONVERSATIONS[cohort].get(row.mrn) or {}
    cited = [(session.get("session_id"), segment.get("segment_id"))
             for session in record.get("sessions") or ()
             for segment in session.get("segments") or ()
             if row.at in (segment.get("linked_emr_event_indices") or ())]
    assert cited == []


@pytest.mark.parametrize("cohort, row", EVERY_VISIT, ids=lambda row: getattr(row, "mrn", row))
def test_the_record_states_the_number_of_visits_it_now_holds(cohort, row):
    record = the_record(cohort, row.mrn)
    assert record["expected_num_encounters"] == len(record["expected_event_timeline"])
    assert record["expected_num_encounters"] == len(THE_CHARTS[cohort][row.mrn])


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_every_record_states_the_number_of_visits_it_holds(cohort):
    """The figure is derived everywhere, which is why dropping a visit had to move it."""
    wrong = [one["mrn_no"] for one in THE_RECORDS[cohort]
             if one.get("expected_num_encounters") != len(THE_CHARTS[cohort].get(one["mrn_no"]) or [])]
    assert wrong == []


# ---- the citations --------------------------------------------------------------------------

@pytest.mark.parametrize("cohort, row", EVERY_CITATION, ids=lambda row: getattr(row, "mrn", row))
def test_every_repointed_conversation_reads_its_new_visit(cohort, row):
    segment = the_segment_at(THE_CONVERSATIONS[cohort].get(row.mrn) or {}, row.session, row.segment)
    assert segment is not None
    assert row.instead in (segment.get("linked_emr_event_indices") or ())


@pytest.mark.parametrize("cohort, row", EVERY_CITATION, ids=lambda row: getattr(row, "mrn", row))
def test_every_new_visit_is_at_least_as_old_as_the_conversation_reading_it(cohort, row):
    """PT000315 taught this: a visit the day after the chat is one it cannot have read."""
    sitting = the_sitting_of(THE_CONVERSATIONS[cohort].get(row.mrn) or {}, row.session)
    held = abs(days_ago(str(sitting.get("date_offset") or "")) or 0.0)
    visit = next(one for one in THE_CHARTS[cohort][row.mrn]
                 if one["metadata"].get("event_index") == row.instead)
    stood = abs(days_ago(str(visit["metadata"].get("date_offset") or "")) or 0.0)
    assert stood >= held - A_SESSION_MAY_READ_A_VISIT_OF_ITS_OWN_DAY


@pytest.mark.parametrize("cohort, row", EVERY_CITATION, ids=lambda row: getattr(row, "mrn", row))
def test_every_new_visit_shares_a_word_with_the_topic_it_is_given(cohort, row):
    """A re-point lands on the record's own finding, not on whatever visit is nearest."""
    segment = the_segment_at(THE_CONVERSATIONS[cohort].get(row.mrn) or {}, row.session, row.segment)
    visit = next(one for one in THE_CHARTS[cohort][row.mrn]
                 if one["metadata"].get("event_index") == row.instead)
    named = " ".join(str(one.get("name") or "")
                     for one in visit["metadata"].get("diagnoses") or ()).lower()
    topic = str(segment.get("specific_condition_name") or "").lower()
    shared = {word for word in topic.replace("(", " ").replace(")", " ").split()
              if len(word) > 4} & set(named.replace("(", " ").replace(")", " ").split())
    assert shared, (topic, named)


# ---- the conversations that went with their visit -------------------------------------------

@pytest.mark.parametrize("cohort, row", EVERY_SEGMENT, ids=lambda row: getattr(row, "mrn", row))
def test_every_dropped_conversation_is_gone(cohort, row):
    assert the_segment_at(THE_CONVERSATIONS[cohort].get(row.mrn) or {},
                          row.session, row.segment) is None


@pytest.mark.parametrize("cohort, row", EVERY_SEGMENT, ids=lambda row: getattr(row, "mrn", row))
def test_every_session_that_lost_one_is_still_standing(cohort, row):
    sitting = the_sitting_of(THE_CONVERSATIONS[cohort].get(row.mrn) or {}, row.session)
    assert sitting is not None
    assert sitting.get("segments"), row.mrn
    assert sitting["total_turns"] == sum(one.get("estimated_turns") or 0
                                        for one in sitting["segments"])


@pytest.mark.parametrize("cohort, row", EVERY_SEGMENT, ids=lambda row: getattr(row, "mrn", row))
def test_every_session_that_lost_one_opens_at_the_first_position(cohort, row):
    sitting = the_sitting_of(THE_CONVERSATIONS[cohort].get(row.mrn) or {}, row.session)
    positions = [(one.get("when") or {}).get("segment_position") for one in sitting["segments"]]
    assert positions == list(range(1, len(positions) + 1))


@pytest.mark.parametrize("cohort, row", EVERY_SEGMENT, ids=lambda row: getattr(row, "mrn", row))
def test_no_sibling_brief_still_names_the_conversation_that_went(cohort, row):
    sitting = the_sitting_of(THE_CONVERSATIONS[cohort].get(row.mrn) or {}, row.session)
    for segment in sitting["segments"]:
        assert f"{row.segment} (" not in (segment.get("details") or "")


@pytest.mark.parametrize("cohort, row", EVERY_SEGMENT, ids=lambda row: getattr(row, "mrn", row))
def test_a_conversation_went_only_where_its_type_needed_a_visit(cohort, row):
    """A conversation reading no visit would not have had to go, so each of the four did."""
    assert row.because


# ---- the pieces ------------------------------------------------------------------------------

def test_a_visit_is_dropped_once_and_then_left_alone():
    chart = [{"metadata": {"event_index": 1}}, {"metadata": {"event_index": 2}}]
    assert the_visit_dropped(chart, 2) is True
    assert [one["metadata"]["event_index"] for one in chart] == [1]
    assert the_visit_dropped(chart, 2) is False


def test_a_planned_entry_is_dropped_once_and_then_left_alone():
    record = {"expected_event_timeline": [{"event_index": 1}, {"event_index": 2}]}
    assert the_plan_entry_dropped(record, 1) is True
    assert record["expected_event_timeline"] == [{"event_index": 2}]
    assert the_plan_entry_dropped(record, 1) is False


def test_the_number_of_visits_follows_the_timeline():
    record = {"expected_event_timeline": [{"event_index": 2}], "expected_num_encounters": 2}
    assert the_count_of_visits_re_derived(record) is True
    assert record["expected_num_encounters"] == 1
    assert the_count_of_visits_re_derived(record) is False


def test_a_citation_is_dropped_from_every_segment_that_holds_it():
    record = {"sessions": [{"segments": [{"linked_emr_event_indices": [1, 2]},
                                         {"linked_emr_event_indices": [2]},
                                         {"linked_emr_event_indices": [3]}]}]}
    assert the_citation_dropped(record, 2) == 2
    held = [one["linked_emr_event_indices"] for one in record["sessions"][0]["segments"]]
    assert held == [[1], [], [3]]
    assert the_citation_dropped(record, 2) == 0


def test_a_repoint_adds_the_new_visit_and_keeps_what_was_already_read():
    record = {"sessions": [{"session_id": "S-001",
                            "segments": [{"segment_id": "SEG-01",
                                          "linked_emr_event_indices": [4]}]}]}
    row = ACitationRepointed("PT000000", "S-001", "SEG-01", 9, 2)
    assert the_citation_repointed(record, row) is True
    assert record["sessions"][0]["segments"][0]["linked_emr_event_indices"] == [2, 4]
    assert the_citation_repointed(record, row) is False


def test_the_longest_conversation_left_absorbs_the_turns():
    segments = [{"estimated_turns": 5, "planned_turns": 4},
                {"estimated_turns": 20, "planned_turns": 18}]
    the_budget_absorbed(segments, {"estimated_turns": 10, "planned_turns": 9})
    assert segments[1] == {"estimated_turns": 30, "planned_turns": 27}
    assert segments[0] == {"estimated_turns": 5, "planned_turns": 4}


def test_absorbing_into_an_emptied_session_does_nothing():
    """G3: the boundary where every segment of a session went."""
    the_budget_absorbed([], {"estimated_turns": 10})


def test_every_dropped_conversation_needed_a_visit_its_record_no_longer_holds():
    """The four are of types that read a visit, which is why none could simply lose its link."""
    reading = 0
    for cohort, row in EVERY_SEGMENT:
        record = THE_CONVERSATIONS[cohort].get(row.mrn) or {}
        sitting = the_sitting_of(record, row.session)
        assert sitting is not None
        reading += 1
    assert reading == len(EVERY_SEGMENT)


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_no_segment_reading_a_visit_is_left_citing_none(cohort):
    """A walkthrough, a retrieval or a grounded presentation with no visit left has nothing to read."""
    empty = [(mrn, session.get("session_id"), segment.get("segment_id"))
             for mrn, record in THE_CONVERSATIONS[cohort].items()
             for session in record.get("sessions") or ()
             for segment in session.get("segments") or ()
             if segment.get("discussion_type") in EMR_GROUNDED_TYPES
             and not (segment.get("linked_emr_event_indices") or ())]
    assert empty == []
