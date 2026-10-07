"""Making a patient's biodata say what their own notes say about them."""

from typing import Any, Dict, List

from sampling.let_the_biodata_agree_with_the_notes import (
    PREGNANT_NOW,
    settled,
    stated,
    the_amputation_described,
    the_pregnancy_still_running,
)
from sampling.let_the_biodata_agree_with_the_notes import A_PREGNANCY_UNDER_WAY


def visit(offset: str, note: str, diagnosis: str = "Routine review") -> Dict[str, Any]:
    return {"metadata": {"mrn_no": "PT1", "date_offset": offset, "diagnoses": [{"name": diagnosis}]},
            "note": {"note": {"objective": note}}}


FILED_AS_PAST = "History of prior pregnancy (not currently pregnant or breastfeeding)"


def test_a_stated_gestation_makes_the_patient_pregnant_now() -> None:
    patient = {"pregnancy_status": FILED_AS_PAST, "medical_conditions": []}
    settled(patient, [visit("-2 months", "Viable intra-uterine gestation at 9 weeks gestation.")])
    assert patient["pregnancy_status"] == PREGNANT_NOW


def test_a_gestation_older_than_a_pregnancy_lasts_is_already_history() -> None:
    patient = {"pregnancy_status": FILED_AS_PAST, "medical_conditions": []}
    settled(patient, [visit("-3 years", "Antenatal visit at 28 weeks gestation.")])
    assert patient["pregnancy_status"] == FILED_AS_PAST


def test_a_denied_pregnancy_is_not_a_pregnancy() -> None:
    assert not the_pregnancy_still_running(
        [visit("-1 month", "She is not currently pregnant or breastfeeding.")])


def test_counselling_about_future_breastfeeding_is_not_a_contradiction() -> None:
    patient = {"pregnancy_status": "Not applicable", "medical_conditions": []}
    settled(patient, [visit("-1 month", "Counselling: exclusive breastfeeding after delivery.")])
    assert patient["pregnancy_status"] == "Not applicable"


def test_a_phrase_in_its_own_sentence_is_stated() -> None:
    assert stated("Antenatal visit today.", A_PREGNANCY_UNDER_WAY)


def test_a_phrase_among_denials_is_not_stated() -> None:
    assert stated("She denies antenatal care.", A_PREGNANCY_UNDER_WAY) is None


def test_a_residual_limb_puts_an_amputation_on_the_list() -> None:
    patient = {"pregnancy_status": "Not applicable", "medical_conditions": ["Type 2 Diabetes Mellitus"]}
    settled(patient, [visit("-1 month", "Left below-knee residual limb: well-healed skin edges.")])
    assert any("amputation" in str(item).lower() for item in patient["medical_conditions"])


def test_the_level_and_side_the_note_gives_are_what_goes_on_the_list() -> None:
    found = the_amputation_described([visit("-1 month", "Left below-knee residual limb reviewed.")])
    assert found == "Below-knee amputation, left"


def test_a_limb_with_no_level_named_is_listed_plainly() -> None:
    assert the_amputation_described([visit("-1 month", "Stump care advice given.")]) == "Limb amputation"


def test_the_most_specific_description_in_the_record_wins() -> None:
    found = the_amputation_described([visit("-2 years", "Stump care advice given."),
                                      visit("-1 month", "Right above-knee residual limb reviewed.")])
    assert found == "Above-knee amputation, right"


def test_an_appendiceal_stump_is_not_a_missing_limb() -> None:
    assert the_amputation_described([visit("-1 month", "Appendiceal stump ligated with suture.")]) is None


def test_a_plaster_slab_is_not_a_missing_limb() -> None:
    assert the_amputation_described([visit("-1 month", "Apply above-knee back slab, elevate limb.")]) is None


def test_an_amputation_already_on_the_record_is_not_listed_twice() -> None:
    patient = {"pregnancy_status": "Not applicable", "medical_conditions": []}
    encounters = [visit("-1 month", "Stump care advice given.", "Below-knee amputation, left")]
    assert settled(patient, encounters)["amputations listed"] == 0


def test_a_record_with_nothing_to_correct_corrects_nothing() -> None:
    patient = {"pregnancy_status": "Not applicable", "medical_conditions": []}
    assert settled(patient, [visit("-1 month", "Reviewed, well.")]) == {
        "pregnancies recorded": 0, "amputations listed": 0, "diseases listed": 0}


def test_a_disease_the_visits_diagnose_goes_on_the_problem_list() -> None:
    """A ketoacidosis is an episode of a diabetes, and the diabetes is what a list carries."""
    patient = {"pregnancy_status": "Not applicable", "medical_conditions": []}
    encounters = [visit("-4 months", "Reviewed.", "Diabetic ketoacidosis in type 1 diabetes")]
    assert settled(patient, encounters)["diseases listed"] == 1
    assert any("iabetes" in str(item) for item in patient["medical_conditions"])


def test_a_disease_already_on_the_list_is_not_listed_twice() -> None:
    patient = {"pregnancy_status": "Not applicable",
               "medical_conditions": ["Type 2 Diabetes Mellitus"]}
    encounters = [visit("-4 months", "Reviewed.", "Diabetic ketoacidosis")]
    assert settled(patient, encounters)["diseases listed"] == 0


def test_a_sequela_puts_its_cause_on_the_list() -> None:
    patient = {"pregnancy_status": "Not applicable", "medical_conditions": []}
    encounters = [visit("-2 months", "Reviewed.", "Post-tuberculosis lung disease")]
    settled(patient, encounters)
    assert any("tuberculosis" in str(item).lower() for item in patient["medical_conditions"])


def test_a_sequela_whose_cause_is_already_on_file_adds_nothing() -> None:
    patient = {"pregnancy_status": "Not applicable", "medical_conditions": []}
    encounters = [visit("-2 years", "Reviewed.", "Pulmonary tuberculosis"),
                  visit("-2 months", "Reviewed.", "Post-tuberculosis lung disease")]
    assert not any("Previous pulmonary" in str(item)
                   for item in (settled(patient, encounters), patient["medical_conditions"])[1])
