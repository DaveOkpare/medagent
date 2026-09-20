"""Repairing encounters whose prose describes somebody other than the patient who owns them."""

import pytest

from sampling.identity_drift import CohortNames, drifted_names, identity_of, repair_event, repair_plan_item

PATIENT = {"mrn_no": "PT1", "name": "Chantal Bizimana", "age": 60, "sex": "F", "nationality": "Rwandan",
           "language": "Kinyarwanda", "sociocultural": {"ethnicity": "Banyarwanda"}}
STRANGER = {"mrn_no": "PT2", "name": "Fatima Idris", "age": 60, "sex": "F", "nationality": "Sudanese",
            "language": "Arabic", "sociocultural": {"ethnicity": "Nubian"}}
FALL_PATIENT = {"mrn_no": "PT3", "name": "Amadou Fall", "age": 70, "sex": "M", "nationality": "Senegalese",
                "language": "Wolof", "sociocultural": {"ethnicity": "Wolof"}}
KATO_PATIENT = {"mrn_no": "PT4", "name": "Grace Kato", "age": 30, "sex": "F", "nationality": "Ugandan",
                "language": "Luganda", "sociocultural": {"ethnicity": "Baganda"}}
JEAN_PATIENT = {"mrn_no": "PT5", "name": "Jean Bosco Habimana", "age": 52, "sex": "M",
                "nationality": "Rwandan", "language": "Kinyarwanda", "sociocultural": {"ethnicity": "Banyarwanda"}}
SIPHO_PATIENT = {"mrn_no": "PT6", "name": "Sipho Dlamini", "age": 44, "sex": "M", "nationality": "South African",
                 "language": "Zulu", "sociocultural": {"ethnicity": "Zulu"}}
COHORT = (PATIENT, STRANGER, FALL_PATIENT, KATO_PATIENT, JEAN_PATIENT, SIPHO_PATIENT)


def _event(subjective, date_offset="-2 years", author="Dr. Sipho Mkhize"):
    return {"metadata": {"date_offset": date_offset},
            "note": {"author_role": {"name": author}, "note": {"subjective": subjective}}}


def _names(notes=()):
    return CohortNames.of(COHORT, notes)


def _authored(events, notes=()):
    return _names(notes).vocabulary.with_clinicians(events)


def _repaired(subjective, patient=PATIENT, date_offset="-2 years", author="Dr. Sipho Mkhize", notes=()):
    event = _event(subjective, date_offset, author)
    repair_event(event, identity_of(patient), _authored([event], notes), _names(notes))
    return event["note"]["note"]["subjective"]


# ==========================================================================
# WHAT COUNTS AS A PERSON
# ==========================================================================

@pytest.mark.parametrize("subjective, expected", [
    ("Fatima reports feeling well overall.", {"Fatima"}),
    ("her husband brought Fatima in after a seizure.", {"Fatima"}),
    ("Fatima Idris, 60-year-old woman, presents with jaundice.", {"Fatima", "Fatima Idris"}),
    ("Fatima's adherence has been good.", {"Fatima"}),
    ("Fatima, herself a nurse, had already suspected it.", {"Fatima"}),
])
def test_names_in_person_position_are_found(subjective, expected):
    event = _event(subjective)
    assert drifted_names(subjective, identity_of(PATIENT), _authored([event])) == expected


@pytest.mark.parametrize("subjective", [
    "Chantal reports feeling well overall.",
    "Bizimana was seen in clinic.",
    "Investigations: Alpha-Fetoprotein, Liver Function Tests.",
    "S. mansoni eggs on Kato-Katz stool microscopy.",
])
def test_the_patients_own_name_and_clinical_terms_are_left_alone(subjective):
    event = _event(subjective)
    assert drifted_names(subjective, identity_of(PATIENT), _authored([event])) == set()


def test_a_name_the_notes_also_use_as_an_ordinary_word_is_not_a_person():
    notes = ["The risk of a fall remains moderate; home safety measures are in place."]
    subjective = "Fall prevention advice was given."
    event = _event(subjective)
    assert drifted_names(subjective, identity_of(PATIENT), _authored([event], notes)) == set()


def test_a_name_that_is_also_a_language_is_not_a_person():
    subjective = "Wolof language education material was provided."
    event = _event(subjective)
    assert drifted_names(subjective, identity_of(PATIENT), _authored([event])) == set()


def test_the_notes_own_clinician_is_not_a_drifted_patient():
    subjective = "Dr. Sipho Mkhize reviewed the results with the patient."
    event = _event(subjective)
    assert drifted_names(subjective, identity_of(PATIENT), _authored([event])) == set()


def test_a_clinicians_given_name_does_not_shield_a_patient_of_the_same_name():
    subjective = "Sipho reports feeling well overall."
    assert _repaired(subjective, patient=KATO_PATIENT, author="Dr. Sipho Mkhize").startswith("Grace reports")


# ==========================================================================
# WHAT THE REPAIR WRITES
# ==========================================================================

def test_a_stranger_becomes_the_patient_who_owns_the_record():
    assert _repaired("Fatima reports feeling well.") == "Chantal reports feeling well."


def test_a_full_name_is_replaced_whole():
    repaired = _repaired("Fatima Idris, 60-year-old woman, presents with jaundice.")
    assert repaired.startswith("Chantal Bizimana,")
    assert "Idris" not in repaired


def test_a_stated_age_is_brought_to_the_age_at_the_visit():
    assert "58-year-old" in _repaired("Fatima Idris, 60-year-old woman, presents with jaundice.")


def test_a_stated_age_that_already_fits_is_left_alone():
    assert "60-year-old" in _repaired("Chantal, 60-year-old woman, presents with jaundice.", date_offset="-1 week")


def test_a_stranger_nationality_becomes_the_patients_own():
    assert "Rwandan woman" in _repaired("Fatima Idris, 60-year-old Sudanese woman, presents with jaundice.")


def test_a_hyphenated_given_name_is_recognised_from_its_first_half():
    assert _repaired("Jean-Claude presents with chest tightness.") == "Chantal presents with chest tightness."


def test_the_clinical_content_survives_the_repair():
    repaired = _repaired("Fatima reports jaundice, ascites and 4 kg of weight loss over two weeks.")
    assert repaired.endswith("reports jaundice, ascites and 4 kg of weight loss over two weeks.")


def test_a_timeline_summary_is_repaired_against_its_own_date():
    item = {"planned_date_offset": "-2 years", "encounter_summary": "Fatima was seen in clinic with jaundice."}
    assert repair_plan_item(item, identity_of(PATIENT), _authored([]), _names()) is True
    assert item["encounter_summary"] == "Chantal was seen in clinic with jaundice."


def test_a_clean_summary_reports_no_change():
    item = {"planned_date_offset": "-2 years", "encounter_summary": "Chantal was seen in clinic with jaundice."}
    assert repair_plan_item(item, identity_of(PATIENT), _authored([]), _names()) is False


def test_repairing_twice_changes_nothing_the_second_time():
    event = _event("Fatima Idris, 60-year-old Sudanese woman, presents with jaundice.")
    repair_event(event, identity_of(PATIENT), _authored([event]), _names())
    once = event["note"]["note"]["subjective"]
    assert repair_event(event, identity_of(PATIENT), _authored([event]), _names()) == 0
    assert event["note"]["note"]["subjective"] == once
