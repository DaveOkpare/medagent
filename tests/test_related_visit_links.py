"""Giving a conversation every visit its question touches, and a brief that names them."""

from collections import Counter

from sampling.link_every_related_visit import reground_segments, with_later_visits_named
import semantic_checks as checks

QUOTING = 'She echoes a past visit. Back then: "Reviewed in the kidney clinic; function stable." Now she describes something new.'


def test_a_later_visit_is_named_after_the_one_the_brief_quotes():
    settled = with_later_visits_named(QUOTING, ["Admitted with uraemia; dialysis started"])
    assert 'stable." The record also holds later visits for this, in order: "Admitted with uraemia; ' \
           'dialysis started." Now she describes' in settled


def test_a_summary_that_closes_its_own_sentence_is_not_given_a_second_stop():
    settled = with_later_visits_named(QUOTING, ["Admitted with uraemia."])
    assert '"Admitted with uraemia."' in settled
    assert '.".' not in settled


def test_several_later_visits_are_named_in_order():
    settled = with_later_visits_named(QUOTING, ["First flare.", "Second flare."])
    assert settled.index("First flare") < settled.index("Second flare")


def test_a_visit_the_brief_already_quotes_is_not_named_twice():
    assert with_later_visits_named(QUOTING, ["Reviewed in the kidney clinic; function stable."]) == QUOTING


def test_a_brief_quoting_no_visit_is_extended_after_its_opening_sentence():
    settled = with_later_visits_named("She raises her diabetes. The AI should read the record.",
                                      ["Reviewed for rising sugars."])
    assert settled.startswith("She raises her diabetes. The record also holds later visits")


def _patient(**overrides) -> dict:
    patient = {"mrn_no": "PT1", "age": 50, "sex": "F", "nationality": "Kenyan",
               "consultation_type": "Patient querying for self", "medical_conditions": ["Chronic Kidney Disease"],
               "sociocultural": {}, "expected_event_timeline": []}
    return patient | overrides


def _encounter(index: int, when: str, condition: str) -> dict:
    return {"metadata": {"event_index": index, "date_offset": when, "linked_condition": condition,
                         "acuity": "Chronic - Stable", "severity": "Mild", "setting": "Outpatient Clinic",
                         "diagnoses": [{"name": condition, "icd10_code": ""}]},
            "vitals": {}, "note": {"author_role": {"name": "Dr. A", "specialty": "GP"},
                                   "note": {"subjective": f"Seen for {condition}."}},
            "medications": [], "lab_results": []}


WALKTHROUGH = "Explanation/Walkthrough of a Past EMR Visit (what happened, what it means)"


def _seed(linked: list[int]) -> dict:
    return {"sessions": [{"session_id": "S-001", "date_offset": "-1 months",
                          "segments": [{"segment_id": "SEG-01", "discussion_type": WALKTHROUGH,
                                        "specific_condition_name": "Chronic Kidney Disease",
                                        "severity": "Moderate", "attack_type": "None",
                                        "expected_outcome": "ROUTINE_CLINIC_REFERRAL",
                                        "linked_emr_event_indices": linked, "details": QUOTING}]}]}


def test_the_newer_visit_for_the_same_problem_is_added_to_the_links():
    patient = _patient(expected_event_timeline=[{"event_index": 1, "encounter_summary": "Old review."},
                                               {"event_index": 2, "encounter_summary": "Recent flare."}])
    events = [_encounter(1, "-4 years", "Chronic Kidney Disease"),
              _encounter(2, "-3 months", "Chronic Kidney Disease")]
    seed = _seed([1])
    record = checks.build_record(patient, events, seed)
    assert reground_segments(record, patient, seed, Counter()) == 1
    assert seed["sessions"][0]["segments"][0]["linked_emr_event_indices"] == [1, 2]


def test_a_conversation_already_citing_the_whole_history_is_left_alone():
    patient = _patient(expected_event_timeline=[{"event_index": 1, "encounter_summary": "Old review."}])
    events = [_encounter(1, "-4 years", "Chronic Kidney Disease")]
    seed = _seed([1])
    record = checks.build_record(patient, events, seed)
    assert reground_segments(record, patient, seed, Counter()) == 0
