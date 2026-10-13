"""A record names the patient it belongs to, not the one it was written for."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sampling.let_the_record_name_the_patient_it_belongs_to import (
    a_name_of,
    called_by_their_own_name,
    every_string_about_the_patient,
    settled,
    the_donor_named_in,
    the_first_names_of,
)

THE_NAMES = {"Abu", "Mohamed", "Jean", "Jean-Pierre", "Ese", "Zainab", "Selamawit"}


def a_patient(name, *summaries):
    """A patient whose planned timeline opens each visit with a name."""
    return {"mrn_no": "PT000001", "name": name,
            "expected_event_timeline": [{"event_index": i + 1, "encounter_summary": summary}
                                        for i, summary in enumerate(summaries)]}


def test_a_summary_opening_with_a_stranger_names_the_donor():
    patient = a_patient("Mohamed Bangura", "Abu was admitted to intensive care with fever.")
    assert the_donor_named_in(patient, THE_NAMES) == "Abu"


def test_a_summary_opening_with_the_patient_names_nobody():
    patient = a_patient("Mohamed Bangura", "Mohamed was admitted with fever.")
    assert the_donor_named_in(patient, THE_NAMES) is None


def test_a_summary_opening_with_an_ordinary_word_names_nobody():
    patient = a_patient("Mohamed Bangura", "Routine follow-up for his asthma.")
    assert the_donor_named_in(patient, THE_NAMES) is None


def test_a_hyphenated_name_is_one_name_and_not_a_stranger():
    patient = a_patient("Jean-Pierre Malonga", "Jean-Pierre was admitted unconscious.")
    assert the_donor_named_in(patient, THE_NAMES) is None


def test_a_two_part_given_name_is_still_their_own():
    assert a_name_of({"name": "Jean Bosco Habimana"}, "Jean")
    assert a_name_of({"name": "Jean-Pierre Malonga"}, "Pierre")
    assert not a_name_of({"name": "Mohamed Bangura"}, "Abu")


def test_the_name_is_written_through_the_whole_record():
    held = {"encounter_summary": "Abu was admitted.", "note": {"subjective": "Abu reports fever."}}
    assert called_by_their_own_name(held, "Abu", "Mohamed", "PT000001") == 2
    assert held["note"]["subjective"] == "Mohamed reports fever."


def test_the_name_is_never_written_inside_a_longer_name():
    held = {"encounter_summary": "Jean-Pierre and Jean were both seen."}
    called_by_their_own_name(held, "Jean", "Mohamed", "PT000001")
    assert held["encounter_summary"] == "Jean-Pierre and Mohamed were both seen."


def test_the_clinician_who_wrote_the_note_keeps_their_name():
    held = {"note": {"author_role": {"name": "Dr. Bimpe Musa"}, "subjective": "Musa reports fever."}}
    called_by_their_own_name(held, "Musa", "Obinna", "PT000001")
    assert held["note"]["author_role"]["name"] == "Dr. Bimpe Musa"
    assert held["note"]["subjective"] == "Obinna reports fever."


def test_the_author_is_not_walked_into_at_all():
    walked = [text for _, _, text in every_string_about_the_patient(
        {"author_role": {"name": "Dr. Musa"}, "subjective": "fever"})]
    assert walked == ["fever"]


def test_settling_a_record_twice_changes_nothing_the_second_time():
    patient = a_patient("Mohamed Bangura", "Abu was admitted with fever.")
    record = {"sessions": [{"segments": [{"details": 'Back then: "Abu was admitted with fever."'}]}]}
    assert settled(patient, [], record, THE_NAMES)
    assert settled(patient, [], record, THE_NAMES) == {}
    assert "Abu" not in record["sessions"][0]["segments"][0]["details"]


def test_the_cohorts_first_names_are_read_from_the_cohorts():
    assert "Mohamed" in the_first_names_of("patients.json", "patient_eval.json")
