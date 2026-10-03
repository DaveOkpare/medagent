"""Settling an ethnicity drawn independently of the person it describes."""

from sampling.patient_biodata_coherence import coherent_ethnicity, coherent_language
from sampling.settle_the_ethnicity_to_the_person import settled

A_YORUBA_CHURCH = "Celestial Church of Christ"


def patient(name: str, ethnicity: str, religion: str, language: str = "English") -> dict:
    return {"mrn_no": "EV1", "name": name, "language": language,
            "sociocultural": {"ethnicity": ethnicity, "religion": religion}}


# ---- which ethnicity the person's own name and faith place them in --------------------------------


def test_an_igbo_family_name_places_an_igbo_patient():
    assert coherent_ethnicity("Uche Nnamdi", "Hausa", A_YORUBA_CHURCH) == "Igbo"


def test_a_yoruba_family_name_places_a_yoruba_patient():
    assert coherent_ethnicity("Adaeze Adewale", "Hausa", A_YORUBA_CHURCH) == "Yoruba"


def test_a_northern_patient_of_a_northern_faith_is_left_alone():
    assert coherent_ethnicity("Amina Bello", "Hausa", "Sunni Islam") == "Hausa"


def test_a_christian_minority_is_not_a_contradiction():
    """Christian minorities are real in every one of these peoples; only the church decides."""
    assert coherent_ethnicity("Amina Bello", "Hausa", "Roman Catholic") == "Hausa"


def test_an_ethnicity_that_already_fits_is_left_alone():
    assert coherent_ethnicity("Uche Nnamdi", "Igbo", A_YORUBA_CHURCH) == "Igbo"


def test_a_family_name_this_rule_does_not_know_leaves_the_ethnicity_standing():
    assert coherent_ethnicity("Amina Zubairu", "Hausa", A_YORUBA_CHURCH) == "Hausa"


def test_a_patient_with_no_name_leaves_the_ethnicity_standing():
    assert coherent_ethnicity("", "Hausa", A_YORUBA_CHURCH) == "Hausa"


def test_an_ethnicity_outside_this_rule_is_never_touched():
    assert coherent_ethnicity("Uche Nnamdi", "Banyarwanda", A_YORUBA_CHURCH) == "Banyarwanda"


# ---- and the language that was taken from it ------------------------------------------------------


def test_a_language_taken_from_the_old_ethnicity_moves_with_it():
    assert coherent_language("Hausa", "Hausa", "Igbo") == "Igbo"


def test_a_language_chosen_independently_stays():
    assert coherent_language("Pidgin", "Hausa", "Igbo") == "Pidgin"
    assert coherent_language("English", "Hausa", "Yoruba") == "English"


def test_an_unchanged_ethnicity_moves_no_language():
    assert coherent_language("Hausa", "Hausa", "Hausa") == "Hausa"


# ---- the record as a whole ------------------------------------------------------------------------


def test_the_record_is_corrected_in_place_and_reports_what_changed():
    record = patient("Uche Nnamdi", "Hausa", A_YORUBA_CHURCH, language="Hausa")
    assert settled(record) == [("ethnicity", "Hausa", "Igbo"), ("language", "Hausa", "Igbo")]
    assert record["sociocultural"]["ethnicity"] == "Igbo"
    assert record["language"] == "Igbo"


def test_a_record_that_already_agrees_with_itself_is_left_alone():
    record = patient("Amina Bello", "Hausa", "Sunni Islam", language="Hausa")
    assert settled(record) == []
    assert record["sociocultural"]["ethnicity"] == "Hausa"


def test_the_name_is_never_changed_to_match_the_ethnicity():
    """Three fields agreed and one did not, so the one that was drawn separately is the one to move."""
    record = patient("Obinna Okonkwo", "Hausa", A_YORUBA_CHURCH)
    settled(record)
    assert record["name"] == "Obinna Okonkwo"


def test_a_record_with_no_sociocultural_block_is_left_alone():
    assert settled({"mrn_no": "EV1", "name": "Uche Nnamdi"}) == []
