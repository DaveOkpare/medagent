"""Putting care written for one age on the patient whose age it suits."""

from typing import Any, Dict, List

import pytest

from sampling.let_the_care_suit_the_patients_years import (
    AN_ADULTS_INSTEAD,
    as_it_suits,
    diagnoses_that_suit,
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


# ---- a reflux visit written from the adult template -----------------------------------------------

A_REFLUX_VISIT = ("Joel was seen in clinic with heartburn and sour regurgitation after meals and "
                  "on lying down for 6 weeks. Well, BMI noted, mild epigastric tenderness, no "
                  "masses. Diagnosed with Gastro-oesophageal reflux disease; omeprazole for 8 "
                  "weeks then step down, avoid late meals, raise the head of the bed, weight loss "
                  "and reduce alcohol, caffeine and spicy food; in infants, smaller more frequent "
                  "feeds and upright positioning after feeds.")


def test_a_baby_does_not_report_heartburn() -> None:
    """What a mother sees is the regurgitation and the discomfort that goes with it."""
    settled = as_it_suits(A_REFLUX_VISIT, 0.4)
    assert "heartburn" not in settled
    assert "sour regurgitation and discomfort" in settled


def test_a_burning_chest_is_not_reported_either() -> None:
    written = "The mother reports a burning sensation in the chest and sour-tasting regurgitation."
    settled = as_it_suits(written, 0.4, written + " reflux")
    assert settled == "The mother reports sour regurgitation and discomfort."


def test_growth_under_five_is_read_from_the_weight_for_age() -> None:
    settled = as_it_suits(A_REFLUX_VISIT, 4.0)
    assert "Well grown, weight for age noted, abdomen soft with no masses" in settled


def test_a_body_mass_index_is_not_plotted_before_the_second_birthday() -> None:
    written = "Weight 6.9 kg, height 53.2 cm (BMI ~ 24 kg/m²). Infant appears well-developed."
    assert as_it_suits(written, 0.4) == "Weight 6.9 kg, height 53.2 cm. Infant appears well-developed."


def test_a_body_mass_index_stands_once_it_is_plotted() -> None:
    written = "Weight 31 kg, height 130 cm (BMI 18.3 kg/m²)."
    assert as_it_suits(written, 9.0) == written


def test_an_infant_is_fed_rather_than_counselled_on_meals() -> None:
    settled = as_it_suits(A_REFLUX_VISIT, 0.4)
    assert "smaller more frequent feeds, upright positioning after feeds" in settled
    assert "the head of the cot" in settled
    for adult_advice in ("alcohol", "caffeine", "weight loss", "late meals"):
        assert adult_advice not in settled


def test_a_child_old_enough_for_meals_keeps_them() -> None:
    """A four-year-old eats meals at a table and sleeps in a bed, and still gets no caffeine
    advice."""
    settled = as_it_suits(A_REFLUX_VISIT, 4.0)
    assert "after meals and on lying down" in settled
    assert "smaller more frequent meals, staying upright after eating" in settled
    assert "the head of the bed" in settled
    assert "caffeine" not in settled


def test_an_adults_reflux_visit_is_left_as_it_was() -> None:
    assert as_it_suits(A_REFLUX_VISIT, 44.0) == A_REFLUX_VISIT


# ---- a child's pneumonia recapped as an adult's ---------------------------------------------------

A_PNEUMONIA_RECAP = ("Yakubu was brought to the emergency department with fever, productive cough "
                     "with rusty sputum, right-sided pleuritic chest pain and breathlessness for 5 "
                     "days. Febrile, confused, tachypnoeic, hypoxic on air. Diagnosed with "
                     "Community-acquired pneumonia; admitted for IV ceftriaxone with oral "
                     "azithromycin, fluids and sputum GeneXpert to exclude TB.")


def test_a_child_has_no_sputum_to_describe_and_none_to_give() -> None:
    settled = as_it_suits(A_PNEUMONIA_RECAP, 0.8)
    assert "cough, fast breathing and difficulty feeding" in settled
    assert "Febrile, drowsy but rousable, tachypnoeic" in settled
    assert "a nasopharyngeal aspirate for GeneXpert" in settled
    for adults_words in ("rusty sputum", "pleuritic", "chest pain", "confused"):
        assert adults_words not in settled


def test_an_induced_sputum_keeps_its_name() -> None:
    """Sputum induction is a technique for a child old enough for it."""
    written = "Induced sputum GeneXpert and chest X-ray requested; pneumonia excluded."
    assert as_it_suits(written, 4.0) == written


def test_an_adults_pneumonia_recap_is_left_as_it_was() -> None:
    assert as_it_suits(A_PNEUMONIA_RECAP, 40.0) == A_PNEUMONIA_RECAP


# ---- a child counselled as an adult ---------------------------------------------------------------

A_SEIZURE_PLAN = ("Carbamazepine titrated, seizure diary, sleep hygiene, avoid alcohol, water and "
                  "heights safety advice, no driving until seizure-free per local rules. No fever, "
                  "no head injury, no alcohol or drug use.")


def test_a_toddler_is_not_counselled_on_driving_or_drinking() -> None:
    settled = as_it_suits(A_SEIZURE_PLAN, 2.4, A_SEIZURE_PLAN)
    assert settled == ("Carbamazepine titrated, seizure diary, sleep hygiene, water and heights "
                       "safety advice. No fever, no head injury.")


def test_an_adult_with_a_first_seizure_keeps_that_advice() -> None:
    assert as_it_suits(A_SEIZURE_PLAN, 30.0, A_SEIZURE_PLAN) == A_SEIZURE_PLAN


def test_a_toddler_is_not_given_an_adults_paracetamol_ceiling() -> None:
    written = ("Diagnosed with Acute hepatitis A; rest, adequate oral fluids, avoid alcohol and "
               "paracetamol above 2 g daily, hand hygiene.")
    settled = as_it_suits(written, 1.7, written)
    assert "keep paracetamol within the weight-band dose" in settled
    assert "alcohol" not in settled


# ---- nothing left in the corpus for any of these rules to find ------------------------------------


def _the_cohorts() -> List[Dict[str, Any]]:
    """Each cohort's roster, chart and conversations, read once."""
    import json
    from pathlib import Path

    from data.corpus_files import DATA_DIR

    held = []
    for roster, chart, conversations in (("patients", "emr", "session_seeds"),
                                         ("patient_eval", "emr_eval", "session_seeds_eval")):
        held.append({name: json.loads((DATA_DIR / f"{file}.json").read_text(encoding="utf-8"))
                     for name, file in (("roster", roster), ("chart", chart),
                                        ("conversations", conversations))})
    return held


def test_every_record_already_suits_the_years_it_is_written_for() -> None:
    """The pass settles: no passage in either cohort still says something for another age."""
    from jobs.common.date_offsets import parse_date_offset_days_ago

    examined = 0
    for cohort in _the_cohorts():
        for person in cohort["roster"]:
            mrn = person["mrn_no"]
            for visit in cohort["chart"].get(mrn) or []:
                years = the_age_at(person, parse_date_offset_days_ago(
                    str(visit["metadata"].get("date_offset") or "")))
                among = " ".join(str(value) for value
                                 in ((visit.get("note") or {}).get("note") or {}).values()
                                 if isinstance(value, str))
                coded = [str(found.get("name") or "")
                         for found in visit["metadata"].get("diagnoses") or []]
                for written in list(((visit.get("note") or {}).get("note") or {}).values()) + coded:
                    if isinstance(written, str) and written:
                        examined += 1
                        assert as_it_suits(written, years, among) == written, f"{mrn} {years:.1f}"
            for entry in person.get("expected_event_timeline") or []:
                years = the_age_at(person, parse_date_offset_days_ago(
                    str(entry.get("planned_date_offset") or "")))
                for written in [str(entry.get("encounter_summary") or "")] + [
                        said for stated in (entry.get("key_highlights") or {}).values()
                        for said in stated or [] if isinstance(said, str)]:
                    examined += 1
                    assert as_it_suits(written, years) == written, f"{mrn} {years:.1f}"
    assert examined > 100_000, f"only {examined} passages examined"


# ---- what a small child is recorded as having told somebody ---------------------------------------

A_MALARIA_HISTORY = ("Mother reports intermittent fever with chills, headache, body aches and poor "
                     "appetite for 4 days.")


def test_a_toddlers_fever_is_reported_as_a_mother_sees_it() -> None:
    """The template is right in seventy-four adult records and not in a toddler."""
    settled = as_it_suits(A_MALARIA_HISTORY, 1.5)
    assert settled == ("Mother reports intermittent fever with chills, irritability, poor feeding "
                       "and less interest in play for 4 days.")


def test_an_adults_malaria_history_keeps_the_aches() -> None:
    assert as_it_suits(A_MALARIA_HISTORY, 30.0) == A_MALARIA_HISTORY


def test_an_infant_with_meningitis_is_not_photophobic() -> None:
    written = ("He reports a 2-day history of high fever, severe headache, neck stiffness, "
               "photophobia and vomiting.")
    settled = as_it_suits(written, 0.1, written + " meningococcal meningitis")
    assert settled == ("He reports a 2-day history of high fever, irritability, poor feeding, "
                       "dislike of being handled and vomiting.")


def test_an_infants_nuchal_rigidity_stands_and_the_photophobia_does_not() -> None:
    """The rigidity is an examination finding; the photophobia is a report."""
    written = "Neurological: marked nuchal rigidity, photophobia, no focal deficits."
    settled = as_it_suits(written, 0.1, written + " meningitis")
    assert settled == ("Neurological: marked nuchal rigidity, irritability on handling, no focal "
                       "deficits.")


def test_an_infant_is_lethargic_rather_than_confused() -> None:
    written = "General: febrile, irritable, confused."
    assert as_it_suits(written, 0.1, written + " meningitis") == "General: febrile, irritable, lethargic."


def test_an_infant_has_no_speech_to_lose() -> None:
    written = "Her Glasgow Coma Scale was 12/15 with expressive dysphasia but no neck stiffness."
    assert as_it_suits(written, 0.26) == ("Her Glasgow Coma Scale was 12/15 with no neck "
                                          "stiffness.")


def test_an_infants_delirium_is_an_altered_mental_status() -> None:
    """The term that covers an infant is the one her own record links the visit to."""
    assert as_it_suits("Acute confusional state (delirium) under evaluation", 0.86) == (
        "Acute altered mental status under evaluation")


def test_an_older_patients_delirium_keeps_its_name() -> None:
    written = "Acute confusional state (delirium) under evaluation"
    assert as_it_suits(written, 78.0) == written


def test_a_one_year_old_does_not_localise_a_headache() -> None:
    written = ("Since arrival she has been drowsy but arousable and complains of headache over the "
               "left parietal region. Mother is concerned about the swelling of the arm and the "
               "headache.")
    settled = as_it_suits(written, 1.0, written + " head injury")
    assert settled == ("Since arrival she has been drowsy but arousable. Mother is concerned about "
                       "the swelling of the arm and the head injury.")


def test_a_toddler_does_not_give_the_quality_of_a_headache() -> None:
    written = "two-day history of high fever, vomiting, irritability, a pressure-like headache and neck stiffness"
    settled = as_it_suits(written, 3.4, written + " bacterial meningitis")
    assert settled == ("two-day history of high fever, vomiting, irritability and neck stiffness")


# ---- a coded diagnosis agrees with the note beside it ---------------------------------------------


def test_a_coded_diagnosis_is_renamed_with_the_note_it_sits_beside() -> None:
    """Renaming the prose and leaving the code left seven visits disagreeing with themselves."""
    encounter = {"metadata": {"diagnoses": [{"name": "Late-onset psychotic disorder"}]},
                 "note": {"note": {"admission_diagnosis": "First-episode psychotic disorder"}}}
    assert diagnoses_that_suit(encounter, 35.0) == 1
    assert encounter["metadata"]["diagnoses"][0]["name"] == "First-episode psychotic disorder"


def test_a_coded_diagnosis_that_suits_the_years_is_left_alone() -> None:
    encounter = {"metadata": {"diagnoses": [{"name": "Late-onset psychotic disorder"}]},
                 "note": {"note": {"admission_diagnosis": "Late-onset psychotic disorder"}}}
    assert diagnoses_that_suit(encounter, 74.0) == 0
