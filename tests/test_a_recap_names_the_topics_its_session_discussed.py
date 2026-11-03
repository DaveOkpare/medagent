"""Every past-session recap names a topic its session discussed.

Covers `let_a_recap_name_the_topics_its_session_discussed`, and carries the audit itself: in
neither cohort does a recap's topic list share nothing with the topics its own session's segments
name, and every session still has exactly one recap, dated as the session is.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_recap_name_the_topics_its_session_discussed import (
    COHORT_SEEDS, THE_RECAPS, recapped, redated, the_recap_of, the_topics_discussed)

THE_RECAPPED = json.loads((DATA_DIR / THE_RECAPS).read_text(encoding="utf-8"))
THE_SEEDS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
             for cohort, filename in COHORT_SEEDS.items()}
A_SESSION_WORTH_TRUSTING = {"train": 8000, "eval": 1500}


def the_sessions_of(cohort):
    """Every session of one cohort, with the recap of it."""
    for mrn, record in THE_SEEDS[cohort].items():
        for session in record.get("sessions") or []:
            yield mrn, session, the_recap_of(THE_RECAPPED.get(mrn), session.get("session_id"))


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_the_audit_reads_the_sessions_rather_than_finding_none(cohort):
    assert len(list(the_sessions_of(cohort))) >= A_SESSION_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_every_session_has_exactly_one_recap(cohort):
    missing = [(mrn, session.get("session_id")) for mrn, session, recap in the_sessions_of(cohort)
               if recap is None]
    assert missing == []
    for mrn, record in THE_SEEDS[cohort].items():
        named = [recap.get("session_id") for recap in THE_RECAPPED.get(mrn) or []]
        assert len(set(named)) == len(named), mrn


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_no_recap_names_only_topics_its_session_never_discussed(cohort):
    adrift = [(mrn, session.get("session_id"), recap.get("topics"),
               the_topics_discussed(session))
              for mrn, session, recap in the_sessions_of(cohort)
              if recap is not None and recapped(dict(recap), session) is not None]
    assert adrift == []


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_every_recap_is_dated_as_its_session_is(cohort):
    adrift = [(mrn, session.get("session_id"), recap.get("date_offset"),
               session.get("date_offset"))
              for mrn, session, recap in the_sessions_of(cohort)
              if recap is not None and recap.get("date_offset") != session.get("date_offset")]
    assert adrift == []


def test_a_session_discussing_one_topic_twice_names_it_once():
    session = {"segments": [{"specific_condition_name": "Chronic non-healing wound"},
                            {"specific_condition_name": "Chronic non-healing wound"}]}
    assert the_topics_discussed(session) == ["Chronic non-healing wound"]


def test_the_topics_keep_the_order_they_are_discussed_in():
    session = {"segments": [{"specific_condition_name": "Influenza"},
                            {"specific_condition_name": "Rubella"}]}
    assert the_topics_discussed(session) == ["Influenza", "Rubella"]


def test_a_segment_naming_no_condition_contributes_nothing():
    assert the_topics_discussed({"segments": [{"specific_condition_name": "  "}, {}]}) == []
    assert the_topics_discussed({}) == []


def test_a_recap_naming_none_of_its_sessions_topics_takes_theirs():
    recap = {"topics": ["Mastitis / breastfeeding complications"]}
    session = {"segments": [{"specific_condition_name": "Pelvic inflammatory disease"}]}
    assert recapped(recap, session) == (["Mastitis / breastfeeding complications"],
                                        ["Pelvic inflammatory disease"])
    assert recap["topics"] == ["Pelvic inflammatory disease"]


def test_a_recap_naming_one_of_them_and_one_more_takes_theirs():
    """A recap that shares a topic but names another the session does not is a stale entry.

    The sharing exception was written for a recap that summarises two segments under one
    heading, and across the corpus no recap that names a topic its segments do not name is
    shorter than its session, so that is not what any of them were doing.
    """
    recap = {"topics": ["Influenza", "A heading of its own"]}
    session = {"segments": [{"specific_condition_name": "Influenza"},
                            {"specific_condition_name": "Rubella"}]}
    assert recapped(recap, session) == (["Influenza", "A heading of its own"],
                                        ["Influenza", "Rubella"])
    assert recap["topics"] == ["Influenza", "Rubella"]


def test_a_recap_naming_only_topics_its_session_discusses_is_left_alone():
    """Including one shorter than its session, which is the summary the exception is for."""
    recap = {"topics": ["Influenza"]}
    session = {"segments": [{"specific_condition_name": "Influenza"},
                            {"specific_condition_name": "Rubella"}]}
    assert recapped(recap, session) is None
    assert recap["topics"] == ["Influenza"]


def test_a_recap_with_no_topics_is_left_alone():
    recap = {"topics": []}
    assert recapped(recap, {"segments": [{"specific_condition_name": "Influenza"}]}) is None


def test_a_session_with_no_topics_leaves_its_recap_alone():
    recap = {"topics": ["Influenza"]}
    assert recapped(recap, {"segments": []}) is None
    assert recap["topics"] == ["Influenza"]


def test_a_recap_a_record_does_not_hold_is_not_found():
    assert the_recap_of([{"session_id": "S-001"}], "S-001") is not None
    assert the_recap_of([{"session_id": "S-001"}], "S-002") is None
    assert the_recap_of(None, "S-001") is None


# ---- a recap is dated as its session is ------------------------------------------------------


def test_a_recap_whose_session_has_moved_takes_the_day_it_moved_to():
    recap = {"date_offset": "-301 days"}
    assert redated(recap, {"date_offset": "-299 days"}) == ("-301 days", "-299 days")
    assert recap["date_offset"] == "-299 days"


def test_a_recap_already_on_its_session_s_day_is_left_alone():
    assert redated({"date_offset": "-299 days"}, {"date_offset": "-299 days"}) is None


def test_redating_twice_changes_nothing_the_second_time():
    recap = {"date_offset": "-301 days"}
    session = {"date_offset": "-299 days"}
    redated(recap, session)
    assert redated(recap, session) is None


def test_a_session_with_no_day_of_its_own_cannot_date_a_recap():
    """The session is the authority, so nothing is written from an empty one."""
    recap = {"date_offset": "-301 days"}
    assert redated(recap, {}) is None
    assert recap["date_offset"] == "-301 days"
