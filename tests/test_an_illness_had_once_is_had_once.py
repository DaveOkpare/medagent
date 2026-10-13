"""An illness a person has once is diagnosed once."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sampling.let_an_illness_had_once_be_had_once import (
    A_KNOWN_CANCER_REVIEWED,
    said_everywhere,
    settled,
    the_entry_for,
    the_event_index_of,
)

A_FIRST_DIAGNOSIS = "Diagnosed with Squamous cell carcinoma of the cervix; staging"


def a_record(mrn, event_index, summary):
    """One patient, one visit and one conversation quoting that visit."""
    patient = {"mrn_no": mrn,
               "expected_event_timeline": [{"event_index": event_index,
                                            "encounter_summary": summary}]}
    encounters = [{"metadata": {"event_index": event_index},
                   "note": {"note": {"assessment": "Acute appendicitis (ICD‑10 K35.8)"}}}]
    seeds = {"sessions": [{"segments": [{"details": f'Back then: "{summary}"'}]}]}
    return patient, encounters, seeds


def test_the_event_index_is_found_however_it_is_nested():
    assert the_event_index_of({"metadata": {"event_index": 4}}) == 4
    assert the_event_index_of({"note": {"metadata": {"event_index": 7}}}) == 7
    assert the_event_index_of({}) is None


def test_the_timeline_entry_is_found_by_its_index():
    patient = {"expected_event_timeline": [{"event_index": 2, "encounter_summary": "x"}]}
    assert the_entry_for(patient, 2)["encounter_summary"] == "x"
    assert the_entry_for(patient, 9) == {}


def test_a_summary_that_re_diagnoses_is_rewritten_from_the_note():
    patient, encounters, seeds = a_record("PT000725", 2, A_FIRST_DIAGNOSIS)
    assert settled(patient, encounters, seeds)
    written = patient["expected_event_timeline"][0]["encounter_summary"]
    assert written == A_KNOWN_CANCER_REVIEWED[("PT000725", 2)].summary
    assert "known squamous cell carcinoma" in written


def test_the_conversation_that_quoted_the_summary_follows_it():
    patient, encounters, seeds = a_record("PT000725", 2, A_FIRST_DIAGNOSIS)
    settled(patient, encounters, seeds)
    details = seeds["sessions"][0]["segments"][0]["details"]
    assert A_FIRST_DIAGNOSIS not in details
    assert "known squamous cell carcinoma" in details


def test_a_second_first_diagnosis_is_renamed_in_the_note():
    patient, encounters, seeds = a_record("PT000269", 19, A_FIRST_DIAGNOSIS)
    settled(patient, encounters, seeds)
    assessment = encounters[0]["note"]["note"]["assessment"]
    assert assessment.startswith("Stump appendicitis of the retained appendiceal stump")


def test_a_visit_nobody_read_by_hand_is_left_alone():
    patient, encounters, seeds = a_record("PT999999", 1, A_FIRST_DIAGNOSIS)
    assert settled(patient, encounters, seeds) == {}
    assert patient["expected_event_timeline"][0]["encounter_summary"] == A_FIRST_DIAGNOSIS


def test_a_replacement_that_keeps_its_own_words_does_not_grow():
    held = {"plan": "laparoscopic appendicectomy on the emergency list"}
    sentences = (("laparoscopic appendicectomy on the emergency",
                  "laparoscopic completion appendicectomy on the emergency"),)
    said_everywhere(held, sentences)
    said_everywhere(held, sentences)
    assert held["plan"].count("completion") == 1


def test_settling_a_record_twice_changes_nothing_the_second_time():
    patient, encounters, seeds = a_record("PT000495", 9, A_FIRST_DIAGNOSIS)
    assert settled(patient, encounters, seeds)
    assert settled(patient, encounters, seeds) == {}
