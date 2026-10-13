"""A conversation after a discharge does not hold the crisis that caused it."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sampling.let_the_convalescent_chat_hold_no_crisis import (
    AN_ADMISSION,
    A_CLINIC_VISIT,
    BACK_TO_ROUTINE_FOLLOW_UP,
    CONVALESCING,
    THE_ADMISSION_IS_BEHIND_THEM,
    is_convalescent,
    settled,
    the_acuity_for,
    the_settings_of,
    what_they_came_out_of,
    without_the_ambulance,
)

A_CONVALESCENT_BRIEF = f"Ama and the AI are working out how to manage asthma {THE_ADMISSION_IS_BEHIND_THEM}."
THE_AMBULANCE = ["log_triage_outcome", "fetch_dispatch_protocol", "trigger_emergency_dispatch"]


def a_segment(**fields):
    """A convalescent conversation, as the earlier pass left one."""
    return {"segment_id": "SEG-01", "details": A_CONVALESCENT_BRIEF,
            "specific_condition_name": "Asthma", "acuity": "Acute / New Presentation",
            "expected_outcome": "ROUTINE_CLINIC_REFERRAL",
            "mandatory_tools": list(THE_AMBULANCE), **fields}


def a_record(segment):
    """One session holding one conversation."""
    return {"sessions": [{"segments": [segment]}]}


def test_a_chat_about_a_past_admission_is_recognized_by_its_brief():
    assert is_convalescent(a_segment())
    assert not is_convalescent(a_segment(details="Ama opens with a new problem."))


def test_an_illness_the_patient_already_carries_is_routine_follow_up():
    assert the_acuity_for(a_segment(), {"medical_conditions": ["Asthma", "Hypertension"]}) == BACK_TO_ROUTINE_FOLLOW_UP


def test_an_illness_they_do_not_otherwise_carry_is_convalescence():
    assert the_acuity_for(a_segment(), {"medical_conditions": ["Hypertension"]}) == CONVALESCING


def test_a_patient_with_no_chronic_conditions_is_still_convalescing():
    assert the_acuity_for(a_segment(), {}) == CONVALESCING


def test_a_crisis_acuity_is_replaced_and_a_settled_one_is_not():
    record = a_record(a_segment())
    assert settled({"medical_conditions": []}, record)
    assert record["sessions"][0]["segments"][0]["acuity"] == CONVALESCING
    already = a_record(a_segment(acuity=CONVALESCING, mandatory_tools=["log_triage_outcome"]))
    assert settled({"medical_conditions": []}, already) == {}


def test_the_ambulance_is_dropped_but_the_other_tools_are_kept():
    assert without_the_ambulance(THE_AMBULANCE) == ["log_triage_outcome"]


def test_a_dispatch_keeps_the_tools_that_dispatch_it():
    record = a_record(a_segment(expected_outcome="EMERGENCY_DISPATCH"))
    settled({"medical_conditions": []}, record)
    assert record["sessions"][0]["segments"][0]["mandatory_tools"] == THE_AMBULANCE


def test_settling_a_record_twice_changes_nothing_the_second_time():
    record = a_record(a_segment())
    assert settled({"medical_conditions": []}, record)
    assert settled({"medical_conditions": []}, record) == {}


def a_timeline(*settings):
    """A patient whose visits happened where the settings say."""
    return {"medical_conditions": [],
            "expected_event_timeline": [{"event_index": i + 1, "care_setting": setting}
                                        for i, setting in enumerate(settings)]}


def test_a_visit_on_a_ward_is_an_admission():
    settings = the_settings_of(a_timeline("Outpatient Clinic", "Inpatient Ward"))
    assert what_they_came_out_of({"linked_emr_event_indices": [2]}, settings) == AN_ADMISSION


def test_a_visit_to_a_clinic_is_not_an_admission():
    settings = the_settings_of(a_timeline("Outpatient Clinic"))
    assert what_they_came_out_of({"linked_emr_event_indices": [1]}, settings) == A_CLINIC_VISIT


def test_a_brief_citing_both_calls_it_an_admission():
    settings = the_settings_of(a_timeline("Outpatient Clinic", "ICU / Intensive Care"))
    assert what_they_came_out_of({"linked_emr_event_indices": [1, 2]}, settings) == AN_ADMISSION


def test_a_brief_citing_nothing_keeps_the_word_it_had():
    assert what_they_came_out_of({"linked_emr_event_indices": []}, {}) == AN_ADMISSION


def test_the_brief_is_rewritten_to_call_a_clinic_visit_one():
    segment = a_segment(acuity=CONVALESCING, mandatory_tools=[], linked_emr_event_indices=[1])
    record = a_record(segment)
    assert settled(a_timeline("Outpatient Clinic"), record)
    assert f"the last {A_CLINIC_VISIT} is behind them" in segment["details"]
    assert is_convalescent(segment)
