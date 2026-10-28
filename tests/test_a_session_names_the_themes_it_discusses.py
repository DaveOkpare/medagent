"""Every session's themes are the kinds of discussion its segments hold.

Covers `let_a_session_name_the_themes_it_discusses`, and carries the audit itself: in neither
cohort does a session list a theme no segment holds, or hold a kind of discussion its themes do
not name.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_session_name_the_themes_it_discusses import (
    COHORT_FILES, named, the_kinds_discussed, the_themes_kept)

THE_SEEDS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
             for cohort, filename in COHORT_FILES.items()}
A_SESSION_WORTH_TRUSTING = {"train": 8000, "eval": 1500}


def the_sessions_of(cohort):
    """Every session of one cohort, with the record it belongs to."""
    for mrn, record in THE_SEEDS[cohort].items():
        for session in record.get("sessions") or []:
            yield mrn, session


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_the_audit_reads_the_sessions_rather_than_finding_none(cohort):
    assert len(list(the_sessions_of(cohort))) >= A_SESSION_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_no_session_lists_a_theme_no_segment_holds(cohort):
    stale = [(mrn, session.get("session_id"), theme)
             for mrn, session in the_sessions_of(cohort)
             for theme in session.get("themes") or []
             if str(theme) not in the_kinds_discussed(session)]
    assert stale == []


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_no_session_holds_a_kind_of_discussion_its_themes_do_not_name(cohort):
    unnamed = [(mrn, session.get("session_id"), kind)
               for mrn, session in the_sessions_of(cohort)
               for kind in the_kinds_discussed(session)
               if kind not in [str(theme) for theme in session.get("themes") or []]]
    assert unnamed == []


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_no_session_lists_a_theme_twice(cohort):
    repeated = [(mrn, session.get("session_id")) for mrn, session in the_sessions_of(cohort)
                if len(set(session.get("themes") or [])) != len(session.get("themes") or [])]
    assert repeated == []


def test_a_session_discussing_one_kind_twice_names_it_once():
    session = {"segments": [{"discussion_type": "Educational Inquiry"},
                            {"discussion_type": "Educational Inquiry"}]}
    assert the_kinds_discussed(session) == ["Educational Inquiry"]


def test_a_segment_naming_no_kind_contributes_nothing():
    assert the_kinds_discussed({"segments": [{"discussion_type": " "}, {}]}) == []
    assert the_kinds_discussed({}) == []


def test_a_theme_no_segment_holds_is_dropped():
    session = {"themes": ["New Case Presentation", "Educational Inquiry"],
               "segments": [{"discussion_type": "Educational Inquiry"}]}
    assert named(session) == (1, 0)
    assert session["themes"] == ["Educational Inquiry"]


def test_a_theme_a_segment_gained_is_added_and_the_list_sorted():
    session = {"themes": ["Educational Inquiry"],
               "segments": [{"discussion_type": "Educational Inquiry"},
                            {"discussion_type": "New Case Presentation"}]}
    assert named(session) == (0, 1)
    assert session["themes"] == ["Educational Inquiry", "New Case Presentation"]


def test_a_session_that_both_lost_and_gained_reports_both():
    session = {"themes": ["Gone"], "segments": [{"discussion_type": "Arrived"}]}
    assert named(session) == (1, 1)
    assert session["themes"] == ["Arrived"]


def test_a_session_already_naming_its_kinds_keeps_its_own_order():
    """Five hundred and thirty-one correct sessions are not sorted, and stay as they are."""
    session = {"themes": ["Second", "First"],
               "segments": [{"discussion_type": "First"}, {"discussion_type": "Second"}]}
    assert named(session) is None
    assert session["themes"] == ["Second", "First"]


def test_a_session_whose_membership_moves_is_written_sorted():
    session = {"themes": ["Second", "Gone"],
               "segments": [{"discussion_type": "Second"}, {"discussion_type": "First"}]}
    assert named(session) == (1, 1)
    assert session["themes"] == ["First", "Second"]


def test_a_session_with_no_segments_keeps_no_themes():
    session = {"themes": ["Gone"], "segments": []}
    assert named(session) == (1, 0)
    assert session["themes"] == []


def test_the_themes_kept_are_the_kinds_discussed_sorted():
    session = {"themes": ["B"], "segments": [{"discussion_type": "B"},
                                             {"discussion_type": "A"}]}
    assert the_themes_kept(session) == ["A", "B"]


def test_a_theme_listed_twice_is_kept_once():
    session = {"themes": ["Educational Inquiry", "Educational Inquiry"],
               "segments": [{"discussion_type": "Educational Inquiry"}]}
    assert named(session) == (0, 0)
    assert session["themes"] == ["Educational Inquiry"]
