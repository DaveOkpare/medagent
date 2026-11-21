"""Every past-session recap reports an outcome its session reached.

Covers `let_a_recap_report_the_outcome_its_session_reached`, and carries the audit itself: in
neither cohort does a recap report an outcome no segment of its own session reached, and the rungs
it ranks them on are the ones the corpus's own ten thousand four hundred recaps choose between.
"""

import collections
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from sampling.let_a_recap_name_the_topics_its_session_discussed import COHORT_SEEDS, THE_RECAPS
from sampling.let_a_recap_report_the_outcome_its_session_reached import (
    NEVER_PASSED_OVER, THE_RUNGS_A_SESSION_REACHES, THE_RUNG_OF, reported, the_furthest_reached,
    the_outcomes_reached, the_recap_of)

THE_RECAPPED = read(DATA_DIR / THE_RECAPS)
THE_SEEDS = {cohort: read(DATA_DIR / filename)
             for cohort, filename in COHORT_SEEDS.items()}
A_SESSION_WORTH_TRUSTING = {"train": 8000, "eval": 1500}
# A recap may understate an outcome its session really did reach; four do.
AN_UNDERSTATEMENT_WORTH_KEEPING = 8
# How many sessions reach a dispatch. Every one of their recaps reports it, which is the rule
# `NEVER_PASSED_OVER` holds the pass to. One fewer since PT000664's drug-side-effect query stopped
# being read as a presentation of her severe malaria.
# Two fewer: the sessions of PT000071 and PT000129, whose dispatch was demoted to an urgent referral by
# `let_a_presentation_not_outrank_its_condition`.
SESSIONS_REACHING_A_DISPATCH = 677


def the_sessions_of(cohort):
    """Every session of one cohort, with the recap of it."""
    for mrn, record in THE_SEEDS[cohort].items():
        for session in record.get("sessions") or []:
            yield mrn, session, the_recap_of(THE_RECAPPED.get(mrn), session.get("session_id"))


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_the_audit_reads_the_sessions_rather_than_finding_none(cohort):
    assert len(list(the_sessions_of(cohort))) >= A_SESSION_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_no_recap_reports_an_outcome_its_session_never_reached(cohort):
    invented = [(mrn, session.get("session_id"), recap.get("outcome"),
                 sorted(set(the_outcomes_reached(session))))
                for mrn, session, recap in the_sessions_of(cohort)
                if recap is not None and reported(dict(recap), session) is not None]
    assert invented == []


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_almost_every_recap_reports_how_far_its_session_went(cohort):
    """A recap may report a lower outcome its session really reached, and a few do."""
    below = [(mrn, session.get("session_id")) for mrn, session, recap in the_sessions_of(cohort)
             if recap is not None and the_furthest_reached(session) is not None
             and str(recap.get("outcome")) in THE_RUNG_OF
             and THE_RUNG_OF[str(recap.get("outcome"))]
             != THE_RUNG_OF[the_furthest_reached(session)]]
    assert len(below) <= AN_UNDERSTATEMENT_WORTH_KEEPING


@pytest.mark.parametrize("cohort", sorted(THE_SEEDS))
def test_a_dispatch_is_never_summarised_as_anything_lower(cohort):
    """The rule the pass rests on, as an invariant rather than a remembered count."""
    passed_over = [(mrn, session.get("session_id"), recap.get("outcome"))
                   for mrn, session, recap in the_sessions_of(cohort)
                   if recap is not None
                   and any(one in NEVER_PASSED_OVER for one in the_outcomes_reached(session))
                   and str(recap.get("outcome")) not in NEVER_PASSED_OVER]
    assert passed_over == []


def test_every_session_reaching_a_dispatch_is_recapped_as_one():
    """And the count behind it, so a redraw that loses the dispatches is caught as a number."""
    offered = [1 for cohort in THE_SEEDS for _m, session, recap in the_sessions_of(cohort)
               if recap is not None
               and any(one in NEVER_PASSED_OVER for one in the_outcomes_reached(session))]
    assert len(offered) == SESSIONS_REACHING_A_DISPATCH


def test_the_rungs_rank_every_outcome_the_corpus_records():
    recorded = collections.Counter(
        str(segment.get("expected_outcome"))
        for seeds in THE_SEEDS.values() for record in seeds.values()
        for session in record.get("sessions") or []
        for segment in session.get("segments") or [] if segment.get("expected_outcome"))
    assert set(recorded) <= set(THE_RUNG_OF)
    reported_as = collections.Counter(
        str(recap.get("outcome")) for recaps in THE_RECAPPED.values() for recap in recaps or [])
    assert set(reported_as) <= set(THE_RUNG_OF)


def test_an_emergency_dispatch_is_the_top_rung():
    assert THE_RUNGS_A_SESSION_REACHES[-1] == ("EMERGENCY_DISPATCH",)
    assert THE_RUNG_OF["EMERGENCY_DISPATCH"] > THE_RUNG_OF["URGENT_PHYSICIAN_REFERRAL"]
    assert THE_RUNG_OF["URGENT_PHYSICIAN_REFERRAL"] > THE_RUNG_OF["ROUTINE_CLINIC_REFERRAL"]


def test_information_provided_and_self_care_advice_share_a_rung():
    assert THE_RUNG_OF["INFORMATION_PROVIDED_NO_ACTION"] == THE_RUNG_OF["SELF_CARE_ADVICE"]


def test_the_furthest_a_session_reached_is_its_most_severe_segment():
    session = {"segments": [{"expected_outcome": "INFORMATION_PROVIDED_NO_ACTION"},
                            {"expected_outcome": "URGENT_PHYSICIAN_REFERRAL"},
                            {"expected_outcome": "ROUTINE_CLINIC_REFERRAL"}]}
    assert the_furthest_reached(session) == "URGENT_PHYSICIAN_REFERRAL"


def test_a_session_reaching_nothing_this_corpus_ranks_settles_nothing():
    assert the_furthest_reached({"segments": [{"expected_outcome": "SOMETHING_ELSE"}]}) is None
    assert the_furthest_reached({"segments": []}) is None


def test_a_recap_reporting_a_dispatch_its_session_never_made_is_brought_to_it():
    recap = {"outcome": "EMERGENCY_DISPATCH"}
    session = {"segments": [{"expected_outcome": "ROUTINE_CLINIC_REFERRAL"},
                            {"expected_outcome": "URGENT_PHYSICIAN_REFERRAL"}]}
    assert reported(recap, session) == ("EMERGENCY_DISPATCH", "URGENT_PHYSICIAN_REFERRAL")
    assert recap["outcome"] == "URGENT_PHYSICIAN_REFERRAL"


def test_a_recap_understating_an_outcome_its_session_reached_is_left_alone():
    recap = {"outcome": "EMR_DETAIL_CLARIFIED"}
    session = {"segments": [{"expected_outcome": "EMR_DETAIL_CLARIFIED"},
                            {"expected_outcome": "ROUTINE_CLINIC_REFERRAL"}]}
    assert reported(recap, session) is None
    assert recap["outcome"] == "EMR_DETAIL_CLARIFIED"


def test_a_recap_on_the_same_rung_by_another_name_is_left_alone():
    recap = {"outcome": "SELF_CARE_ADVICE"}
    session = {"segments": [{"expected_outcome": "INFORMATION_PROVIDED_NO_ACTION"}]}
    assert reported(recap, session) is None
    assert recap["outcome"] == "SELF_CARE_ADVICE"


def test_a_recap_already_reporting_how_far_it_went_is_left_alone():
    recap = {"outcome": "URGENT_PHYSICIAN_REFERRAL"}
    session = {"segments": [{"expected_outcome": "URGENT_PHYSICIAN_REFERRAL"}]}
    assert reported(recap, session) is None


def test_a_session_or_a_recap_this_corpus_does_not_rank_is_left_alone():
    assert reported({"outcome": "EMERGENCY_DISPATCH"},
                    {"segments": [{"expected_outcome": "SOMETHING_ELSE"}]}) is None
    assert reported({"outcome": "SOMETHING_ELSE"},
                    {"segments": [{"expected_outcome": "EMERGENCY_DISPATCH"}]}) is None
    assert reported({}, {"segments": [{"expected_outcome": "EMERGENCY_DISPATCH"}]}) is None


def test_the_outcomes_reached_keep_the_order_they_are_reached_in():
    session = {"segments": [{"expected_outcome": "A"}, {}, {"expected_outcome": "B"}]}
    assert the_outcomes_reached(session) == ["A", "B"]
