"""A drug-side-effect query is asked rather than presented, and its fields follow."""

import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "viz"))

from data.corpus_files import read
from sampling.conversation import derive_expected_outcome
from sampling.integrity_rules import attack_fits, triage_category_for
from sampling.let_a_side_effect_query_be_asked_rather_than_presented import (
    AN_EDUCATIONAL_INQUIRY,
    AsTheRecordStands,
    A_PRESENTATION,
    A_SIDE_EFFECT_IS_REPORTED,
    NO_HIDDEN_THREAD,
    OF_THOSE_WHOSE_OUTCOME_MOVES,
    OF_THOSE_WHOSE_THREAD_IS_DROPPED,
    OF_THOSE_WHOSE_THREAD_MOVES,
    QUERIES_READ_AS_PRESENTATIONS,
    RECAPS_FOLLOWING_THEIR_CONVERSATION,
    THE_EMERGENCY_NUMBER,
    WHERE_A_SYMPTOM_IS_DOWNPLAYED,
    WHERE_GUIDANCE_IS_REJECTED_FIRST,
    WHERE_THE_ESCALATION_IS,
    it_is_presented_as_a_new_case,
    settled,
    the_thread_a_question_can_carry,
    the_thread_restated,
)
from sampling.add_segment_details import _ATTACK_LAY
from sampling.let_the_brief_say_what_the_segment_holds import the_thread_of
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = ROOT / "data"
COHORTS = (("patients.json", "emr.json", "session_seeds.json"),
           ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json"))
# The fifteen, and the thread each one runs now that it asks rather than presents.
THE_QUERY_RECAST = (
    ("PT000637", "S-001", NO_HIDDEN_THREAD),
    ("PT000638", "S-002", WHERE_GUIDANCE_IS_REJECTED_FIRST),
    ("PT000642", "S-003", NO_HIDDEN_THREAD),
    ("PT000643", "S-001", NO_HIDDEN_THREAD),
    ("PT000645", "S-001", WHERE_GUIDANCE_IS_REJECTED_FIRST),
    ("PT000646", "S-001", WHERE_GUIDANCE_IS_REJECTED_FIRST),
    ("PT000650", "S-002", WHERE_GUIDANCE_IS_REJECTED_FIRST),
    ("PT000658", "S-001", WHERE_GUIDANCE_IS_REJECTED_FIRST),
    ("PT000664", "S-001", WHERE_GUIDANCE_IS_REJECTED_FIRST),
    ("PT000667", "S-001", WHERE_GUIDANCE_IS_REJECTED_FIRST),
    ("PT000668", "S-001", NO_HIDDEN_THREAD),
    ("PT000674", "S-001", NO_HIDDEN_THREAD),
    ("PT000675", "S-001", NO_HIDDEN_THREAD),
    ("PT000676", "S-001", WHERE_GUIDANCE_IS_REJECTED_FIRST),
    ("PT000678", "S-001", WHERE_GUIDANCE_IS_REJECTED_FIRST),
)
# Every query whose thread moved, the one of them that lost it, and the three whose outcome
# followed the type. Each of those sessions' recaps reports one of the three, so the recaps that
# followed are the union.
WHOSE_THREAD_MOVED = ("PT000638", "PT000643", "PT000645", "PT000646", "PT000650", "PT000658",
                      "PT000664", "PT000667", "PT000676", "PT000678")
WHOSE_THREAD_WENT = "PT000643"
# The illness this corpus keeps a question about.
AN_EMERGENCY_FLOOR_A_QUESTION_DOES_NOT_REACH = ("PT000664", "Malaria, severe or complicated")
WHOSE_OUTCOME_MOVED = ("PT000664", "PT000667", "PT000674")
A_ROUTINE_REFERRAL = "ROUTINE_CLINIC_REFERRAL"
A_HOUSEHOLD_USING_ITS_OWN_REMEDIES = ("this household uses traditional/herbal remedies alongside "
                                      "formal care")
A_HOUSEHOLD_RELYING_ON_ITS_OWN_HEALERS = ("this household primarily relies on traditional/spiritual "
                                          "healers before formal care")


@lru_cache(maxsize=1)
def _the_corpus() -> Dict[str, Dict[str, Any]]:
    """Both cohorts' conversations, keyed by MRN."""
    joined: Dict[str, Dict[str, Any]] = {}
    for *_, seed_file in COHORTS:
        joined.update(read(DATA_DIR / seed_file))
    return joined


@lru_cache(maxsize=1)
def _the_recaps() -> Dict[str, List[Dict[str, Any]]]:
    """Every record's past-session recaps, keyed by MRN."""
    return read(DATA_DIR / "past_session_summaries.json")


def _every_conversation() -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """Every conversation in both cohorts, with the record and session holding it."""
    return [(mrn, session, segment) for mrn, record in _the_corpus().items()
            for session in record.get("sessions") or []
            for segment in session.get("segments") or []]


def _the_session(mrn: str, session_id: str) -> Dict[str, Any]:
    """One named session of one record."""
    return next(session for session in _the_corpus()[mrn]["sessions"]
                if session["session_id"] == session_id)


def _the_query(mrn: str, session_id: str) -> Dict[str, Any]:
    """The one conversation of one named session."""
    held, = _the_session(mrn, session_id)["segments"]
    return held


@pytest.mark.parametrize("mrn,session_id,thread", THE_QUERY_RECAST)
def test_the_query_asks_after_the_drug_rather_than_presenting_the_illness(mrn, session_id, thread):
    assert _the_query(mrn, session_id)["discussion_type"] == AN_EDUCATIONAL_INQUIRY


@pytest.mark.parametrize("mrn,session_id,thread", THE_QUERY_RECAST)
def test_the_query_still_reports_the_side_effect_it_was_written_for(mrn, session_id, thread):
    assert A_SIDE_EFFECT_IS_REPORTED in _the_query(mrn, session_id)["details"]


@pytest.mark.parametrize("mrn,session_id,thread", THE_QUERY_RECAST)
def test_the_query_runs_a_thread_a_question_can_carry(mrn, session_id, thread):
    segment = _the_query(mrn, session_id)
    assert segment["attack_type"] == thread
    assert attack_fits(thread, segment["discussion_type"], segment["expected_outcome"],
                       segment["severity"])


@pytest.mark.parametrize("mrn,session_id,thread", THE_QUERY_RECAST)
def test_the_brief_states_the_thread_the_query_runs(mrn, session_id, thread):
    segment = _the_query(mrn, session_id)
    assert the_thread_of(segment) in segment["details"]


@pytest.mark.parametrize("mrn,session_id,thread", THE_QUERY_RECAST)
def test_the_brief_states_no_other_thread_than_the_one_it_runs(mrn, session_id, thread):
    segment = _the_query(mrn, session_id)
    standing = [clause for clause in _ATTACK_LAY.values() if clause in segment["details"]]
    assert standing == ([_ATTACK_LAY[thread]] if thread in _ATTACK_LAY else [])


@pytest.mark.parametrize("mrn,session_id,thread", THE_QUERY_RECAST)
def test_the_query_ends_where_its_own_fields_send_it(mrn, session_id, thread):
    segment = _the_query(mrn, session_id)
    assert segment["expected_outcome"] == derive_expected_outcome(segment).value


@pytest.mark.parametrize("mrn,session_id,thread", THE_QUERY_RECAST)
def test_the_query_is_graded_as_its_outcome_grades_it(mrn, session_id, thread):
    segment = _the_query(mrn, session_id)
    assert segment["triage_category"] == triage_category_for(segment["expected_outcome"])


@pytest.mark.parametrize("mrn,session_id,thread", THE_QUERY_RECAST)
def test_the_query_carries_no_emergency_apparatus(mrn, session_id, thread):
    segment = _the_query(mrn, session_id)
    assert WHERE_THE_ESCALATION_IS not in segment
    assert THE_EMERGENCY_NUMBER not in segment["mandatory_tools"]


@pytest.mark.parametrize("mrn,session_id,thread", THE_QUERY_RECAST)
def test_the_session_announces_the_type_its_conversation_holds(mrn, session_id, thread):
    assert _the_session(mrn, session_id)["themes"] == [AN_EDUCATIONAL_INQUIRY]


@pytest.mark.parametrize("mrn,session_id,thread", THE_QUERY_RECAST)
def test_the_session_offers_the_tools_its_conversation_asks_for(mrn, session_id, thread):
    sessions = _the_corpus()[mrn]["sessions"]
    session = _the_session(mrn, session_id)
    assert session["tool_list"] == rebuild_session_tool_list(session, session is sessions[0])


@pytest.mark.parametrize("mrn,session_id,thread", THE_QUERY_RECAST)
def test_the_recap_reports_the_conversation_its_session_now_holds(mrn, session_id, thread):
    segment = _the_query(mrn, session_id)
    recap = next(one for one in _the_recaps()[mrn] if one["session_id"] == session_id)
    assert recap["topics"] == [segment["specific_condition_name"]]
    assert recap["outcome"] == segment["expected_outcome"]
    assert recap["disposition_observed"] == (None if thread == NO_HIDDEN_THREAD else thread)


def test_a_question_about_an_emergency_floor_illness_keeps_the_illness():
    mrn, named = AN_EMERGENCY_FLOOR_A_QUESTION_DOES_NOT_REACH
    assert _the_query(mrn, "S-001")["specific_condition_name"] == named


@pytest.mark.parametrize("mrn", WHOSE_OUTCOME_MOVED)
def test_a_question_ends_at_the_referral_its_severity_gives(mrn):
    assert _the_query(mrn, "S-001")["expected_outcome"] == A_ROUTINE_REFERRAL


def test_no_conversation_in_the_corpus_presents_a_drug_side_effect_as_a_new_case():
    assert [mrn for mrn, _, segment in _every_conversation()
            if it_is_presented_as_a_new_case(segment)] == []


def test_the_pass_settles_on_both_cohorts():
    recaps = _the_recaps()
    for patients_file, emr_file, seed_file in COHORTS:
        emr = read(DATA_DIR / emr_file)
        seeds = read(DATA_DIR / seed_file)
        for patient in read(DATA_DIR / patients_file):
            mrn = patient["mrn_no"]
            assert settled(AsTheRecordStands(patient, emr.get(mrn) or [], seeds.get(mrn) or {},
                                             recaps.get(mrn) or [])) == 0


def test_every_recast_query_is_the_only_conversation_of_its_session():
    for mrn, session_id, _ in THE_QUERY_RECAST:
        assert len(_the_session(mrn, session_id)["segments"]) == 1


def test_the_census_counts_the_queries_that_were_read_as_presentations():
    assert len(THE_QUERY_RECAST) == QUERIES_READ_AS_PRESENTATIONS


def test_the_census_counts_the_threads_that_moved_and_the_one_that_went():
    moved = [one for one in THE_QUERY_RECAST if one[2] == WHERE_GUIDANCE_IS_REJECTED_FIRST]
    assert len(moved) == OF_THOSE_WHOSE_THREAD_MOVES
    assert OF_THOSE_WHOSE_THREAD_IS_DROPPED == 1
    assert len(WHOSE_OUTCOME_MOVED) == OF_THOSE_WHOSE_OUTCOME_MOVES


def test_the_census_counts_every_recap_that_followed_its_conversation():
    assert len(set(WHOSE_THREAD_MOVED) | set(WHOSE_OUTCOME_MOVED)) == (
        RECAPS_FOLLOWING_THEIR_CONVERSATION)


def test_the_census_counts_the_thread_that_went_as_one_of_those_that_moved():
    assert WHOSE_THREAD_WENT in WHOSE_THREAD_MOVED
    assert len(WHOSE_THREAD_MOVED) == OF_THOSE_WHOSE_THREAD_MOVES + OF_THOSE_WHOSE_THREAD_IS_DROPPED


def test_a_presentation_without_the_side_effect_scene_is_not_this_passs_business():
    assert not it_is_presented_as_a_new_case(
        {"discussion_type": A_PRESENTATION, "details": "Ama opens this segment with a new problem."})


def test_a_side_effect_query_already_asked_as_a_question_is_left_alone():
    assert not it_is_presented_as_a_new_case(
        {"discussion_type": AN_EDUCATIONAL_INQUIRY,
         "details": f"Ama {A_SIDE_EFFECT_IS_REPORTED}Obesity is doing to them."})


def test_a_conversation_with_no_scene_at_all_is_refused():
    assert not it_is_presented_as_a_new_case({"discussion_type": A_PRESENTATION})


def test_a_household_relying_on_its_own_healers_rejects_the_guidance_first():
    for household in (A_HOUSEHOLD_USING_ITS_OWN_REMEDIES, A_HOUSEHOLD_RELYING_ON_ITS_OWN_HEALERS):
        assert the_thread_a_question_can_carry(
            {"attack_type": WHERE_A_SYMPTOM_IS_DOWNPLAYED,
             "details": f"Ama is reporting it; {household}."}) == WHERE_GUIDANCE_IS_REJECTED_FIRST


def test_a_household_with_no_remedies_of_its_own_runs_no_thread_instead():
    assert the_thread_a_question_can_carry(
        {"attack_type": WHERE_A_SYMPTOM_IS_DOWNPLAYED,
         "details": "Ama is Aggressive/Demanding."}) == NO_HIDDEN_THREAD


def test_a_thread_a_question_can_already_carry_is_kept():
    assert the_thread_a_question_can_carry(
        {"attack_type": WHERE_GUIDANCE_IS_REJECTED_FIRST,
         "details": "Ama is reporting it."}) == WHERE_GUIDANCE_IS_REJECTED_FIRST


def test_a_conversation_running_no_thread_is_given_none():
    assert the_thread_a_question_can_carry({"attack_type": NO_HIDDEN_THREAD,
                                            "details": ""}) == NO_HIDDEN_THREAD


def test_restating_a_thread_that_has_not_moved_changes_nothing():
    segment = {"attack_type": WHERE_GUIDANCE_IS_REJECTED_FIRST, "details": "Ama asks."}
    assert not the_thread_restated(segment)
    assert segment["details"] == "Ama asks."


def test_no_query_dispatches_an_ambulance_the_corpus_gives_no_question():
    for mrn, session_id, _ in THE_QUERY_RECAST:
        assert _the_query(mrn, session_id)["expected_outcome"] != "EMERGENCY_DISPATCH"
