"""No patient brings the assistant more severe new presentations than their record can account for.

Covers `let_a_serial_catastrophe_go_to_its_own_patient`: a patient above six keeps the ones that cite
a visit, are cited, or are about something the record holds, then the most recent; the rest are
somebody else's, built beside them.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from sampling.let_a_serial_catastrophe_go_to_its_own_patient import (
    MOST_A_NEW_PATIENT_TAKES, MOST_SEVERE_PRESENTATIONS_A_PATIENT_KEEPS, can_move, the_surplus,
    the_severe_presentations)

THE_PATIENTS = read(DATA_DIR / "patients.json")
THE_SEEDS = read(DATA_DIR / "session_seeds.json")
A_NEW_CASE = "New Case Presentation -> Triage -> Recommendation/Booking"


def _segment(condition="Gunshot wound", severity="Severe", links=(), **fields):
    return {"discussion_type": A_NEW_CASE, "severity": severity, "specific_condition_name": condition,
            "linked_emr_event_indices": list(links), "linked_past_session_ids": [], **fields}


def _record(*sittings):
    return {"sessions": [{"session_id": f"S-{at:03d}", "date_offset": f"-{at} months", "segments": [one]}
                         for at, one in enumerate(sittings, start=1)]}


def test_no_patient_is_left_with_a_surplus_that_could_still_move():
    left = [patient["mrn_no"] for patient in THE_PATIENTS
            if the_surplus(patient, THE_SEEDS.get(patient["mrn_no"]) or {})]
    assert left == []


def test_the_limit_is_still_what_the_corpus_was_measured_against():
    over = sum(1 for patient in THE_PATIENTS
               if len(the_severe_presentations(THE_SEEDS.get(patient["mrn_no"]) or {}))
               > MOST_SEVERE_PRESENTATIONS_A_PATIENT_KEEPS)
    assert over < 20


def test_the_new_patients_each_hold_few_severe_presentations():
    most = max(len(the_severe_presentations(THE_SEEDS.get(patient["mrn_no"]) or {}))
               for patient in THE_PATIENTS if patient["mrn_no"] >= "PT001457")
    assert 1 <= most <= MOST_A_NEW_PATIENT_TAKES


def test_a_patient_at_the_limit_loses_nothing():
    record = _record(*[_segment() for _ in range(MOST_SEVERE_PRESENTATIONS_A_PATIENT_KEEPS)])
    assert the_surplus({"medical_conditions": []}, record) == []


def test_a_patient_one_over_loses_the_oldest_conversation_that_cites_nothing():
    record = _record(*[_segment() for _ in range(MOST_SEVERE_PRESENTATIONS_A_PATIENT_KEEPS + 1)])
    (session, _), = the_surplus({"medical_conditions": []}, record)
    assert session["session_id"] == f"S-{MOST_SEVERE_PRESENTATIONS_A_PATIENT_KEEPS + 1:03d}"


def test_a_conversation_that_cites_a_visit_stays():
    record = _record(*[_segment(links=[1]) for _ in range(MOST_SEVERE_PRESENTATIONS_A_PATIENT_KEEPS + 3)])
    assert the_surplus({"medical_conditions": []}, record) == []


def test_a_conversation_a_later_one_follows_from_stays():
    record = _record(_segment(), _segment())
    record["sessions"][1]["segments"][0]["linked_past_session_ids"] = ["S-001"]
    first = (record["sessions"][0], record["sessions"][0]["segments"][0])
    assert not can_move(record, first)


def test_a_conversation_that_cites_nothing_and_is_cited_by_nothing_can_move():
    record = _record(_segment(), _segment())
    assert can_move(record, (record["sessions"][0], record["sessions"][0]["segments"][0]))


def test_an_illness_the_record_holds_is_kept_ahead_of_one_it_does_not():
    held = [_segment("Marburg virus disease")] + [_segment("Anaphylaxis")
                                                  for _ in range(MOST_SEVERE_PRESENTATIONS_A_PATIENT_KEEPS)]
    surplus = the_surplus({"medical_conditions": ["Marburg virus disease"]}, _record(*held))
    assert all(segment["specific_condition_name"] != "Marburg virus disease" for _, segment in surplus)


@pytest.mark.parametrize("severity", ["Mild", "Moderate"])
def test_a_presentation_below_severe_is_not_counted(severity):
    assert the_severe_presentations(_record(_segment(severity=severity))) == []
