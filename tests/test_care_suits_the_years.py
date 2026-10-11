"""Putting care written for one age on the patient whose age it suits."""

from typing import Any, Dict, List

import pytest

from sampling.let_the_care_suit_the_patients_years import (
    AN_ADULTS_INSTEAD,
    as_it_suits,
    notes_that_suit,
    orders_that_suit,
    the_age_at,
)

A_CHILDS_PNEUMONIA_PLAN = ("2. Antibiotic therapy:\n   • Gentamicin 220 mg IM once daily "
                           "for 2 days (≈5 mg/kg per dose).\n   • Amoxicillin "
                           "1000 mg PO twice daily for 7 days.")


def visit(months: float, note: str, diagnosis: str = "Community-acquired pneumonia",
          drug: str = "") -> Dict[str, Any]:
    return {"metadata": {"event_index": 1, "date_offset": f"-{months:g} months",
                         "diagnoses": [{"name": diagnosis, "icd10_code": "J18.9"}]},
            "note": {"note": {"plan": note}},
            "medications": [{"drug_name": drug, "dosage": 220.0, "dosage_unit": "mg"}]
            if drug else []}


def patient(age: float) -> Dict[str, Any]:
    return {"mrn_no": "PT1", "age": age}


# ---- how old they were ----------------------------------------------------------------------------


def test_an_age_is_read_back_to_the_day_of_the_visit() -> None:
    assert the_age_at(patient(30), 365.25) == pytest.approx(29.0)


def test_a_visit_with_no_date_is_taken_as_today() -> None:
    assert the_age_at(patient(30), None) == 30.0


# ---- a child's pneumonia regimen on an adult ------------------------------------------------------


def test_an_adult_gets_a_parenteral_agent_that_suits_an_adult() -> None:
    """Intramuscular gentamicin for two days beside oral amoxicillin is the WHO regimen for
    severe pneumonia in a child."""
    settled = as_it_suits(A_CHILDS_PNEUMONIA_PLAN, 28.0, A_CHILDS_PNEUMONIA_PLAN + " pneumonia")
    assert "Ceftriaxone 1 g IM once daily for 3 days" in settled
    assert "Gentamicin" not in settled


def test_the_line_keeps_its_place_in_the_plan() -> None:
    """Deleting the line would leave the plan's own numbering to be redone around the gap."""
    settled = as_it_suits(A_CHILDS_PNEUMONIA_PLAN, 28.0, A_CHILDS_PNEUMONIA_PLAN + " pneumonia")
    assert settled.count("•") == A_CHILDS_PNEUMONIA_PLAN.count("•")
    assert settled.startswith("2. Antibiotic therapy:")


def test_a_dose_stated_per_kilogram_is_a_child_s_prescription() -> None:
    settled = as_it_suits(A_CHILDS_PNEUMONIA_PLAN, 28.0, A_CHILDS_PNEUMONIA_PLAN + " pneumonia")
    assert "mg/kg" not in settled


def test_a_child_keeps_the_regimen_that_was_written_for_them() -> None:
    settled = as_it_suits(A_CHILDS_PNEUMONIA_PLAN, 3.0, A_CHILDS_PNEUMONIA_PLAN + " pneumonia")
    assert settled == A_CHILDS_PNEUMONIA_PLAN


def test_gentamicin_for_something_other_than_pneumonia_is_left_alone() -> None:
    """Gentamicin is an adult's drug in gram-negative sepsis; the regimen is what was paediatric."""
    written = "Gentamicin 400 mg IM once daily for 2 days."
    assert as_it_suits(written, 40.0, written + " urinary sepsis") == written


def test_the_order_follows_the_plan() -> None:
    encounter = visit(1, A_CHILDS_PNEUMONIA_PLAN, drug="gentamicin")
    assert orders_that_suit(encounter, 28.0) == 1
    assert encounter["medications"][0]["drug_name"] == AN_ADULTS_INSTEAD["drug_name"]
    assert encounter["medications"][0]["dosage_unit"] == "g"


def test_a_child_s_order_is_not_rewritten() -> None:
    encounter = visit(1, A_CHILDS_PNEUMONIA_PLAN, drug="gentamicin")
    assert orders_that_suit(encounter, 2.0) == 0
    assert encounter["medications"][0]["drug_name"] == "gentamicin"


# ---- the other things that do not suit ------------------------------------------------------------


def test_vitamin_a_keeps_the_vitamin_and_loses_the_qualifier() -> None:
    """The World Health Organization recommends it for measles at any age where deficiency is
    common, so the qualifier is what is wrong."""
    assert as_it_suits("Vitamin A for children today and tomorrow", 34.0) \
        == "Vitamin A today and tomorrow"


def test_a_child_s_measles_note_keeps_the_qualifier() -> None:
    written = "Vitamin A for children today and tomorrow"
    assert as_it_suits(written, 4.0) == written


def test_a_psychosis_before_forty_is_a_first_episode() -> None:
    assert as_it_suits("Late-onset psychotic disorder (severe)", 18.9) \
        == "First-episode psychotic disorder (severe)"
    assert as_it_suits("admitted with late-onset psychosis", 34.0) \
        == "admitted with first-episode psychosis"


def test_a_psychosis_after_forty_is_late_onset() -> None:
    written = "Late-onset psychotic disorder"
    assert as_it_suits(written, 68.0) == written


def test_a_baby_does_not_report_a_sore_throat() -> None:
    """A parent sees a baby refuse the breast, which is what the note should say it saw."""
    assert as_it_suits("nasal discharge, a sore throat and a mild cough", 0.17) \
        == "nasal discharge, a reluctance to feed and a mild cough"


def test_a_child_old_enough_to_say_so_keeps_their_sore_throat() -> None:
    written = "reports a sore throat and a mild cough"
    assert as_it_suits(written, 9.0) == written


def test_a_newborn_has_not_had_it_before() -> None:
    assert as_it_suits("The mother reports that Muthoni again has a runny nose", 0.015) \
        == "The mother reports that Muthoni has a runny nose"


def test_an_older_child_may_have_had_it_before() -> None:
    written = "The mother reports that Muthoni again has a runny nose"
    assert as_it_suits(written, 4.0) == written


def test_the_m_chat_is_replaced_past_the_ages_it_screens() -> None:
    assert as_it_suits("Positive M‑CHAT screen supports", 5.9) \
        == "Positive Social Communication Questionnaire screen supports"


def test_the_m_chat_stands_within_the_ages_it_screens() -> None:
    written = "Positive M-CHAT screen"
    assert as_it_suits(written, 2.0) == written


def test_a_whole_record_is_settled_at_the_age_of_each_visit() -> None:
    held: List[Dict[str, Any]] = [visit(12, A_CHILDS_PNEUMONIA_PLAN, drug="gentamicin")]
    assert notes_that_suit(patient(29), held) == 2
    assert "Ceftriaxone" in held[0]["note"]["note"]["plan"]


def test_a_passage_with_nothing_to_settle_is_returned_as_it_came() -> None:
    assert as_it_suits("Routine review, well.", 40.0) == "Routine review, well."
