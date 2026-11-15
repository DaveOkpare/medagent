import pytest

from dates import parse_offset
from semantic_checks import (
    CohortContext,
    SegmentKind,
    build_record,
    cohort_context,
    daily_mg,
    dose_mg,
    median_weight_kg,
    abnormal_fingerprint,
    near_copied_panels,
    panel_fingerprint,
    same_condition,
    segment_kind,
    semantic_findings,
)
from semantic_checks import Encounter, _gestation_at_ending, _stated_weeks
from clinical_rules import folded

BARE_ENCOUNTER = {
    "node": "PT000001:X1", "index": 1, "days": -120.0, "age": 30.0, "setting": "Inpatient Ward",
    "acuity": "Acute / New Presentation", "severity": "Severe", "condition": "Delivery",
    "diagnoses": (), "codes": (), "note": "", "medications": (), "weight_kg": None,
    "author": "", "specialty": "", "label": "X1 (-4 months)",
}

NEW_CASE = "New Case Presentation -> Triage -> Recommendation/Booking"
GROUNDED = "New Presentation Contextually Grounded in a Past EMR Visit/Admission"
WALKTHROUGH = "Explanation/Walkthrough of a Past EMR Visit (what happened, what it means)"
EDUCATIONAL = "Educational Inquiry (drug info, myths/beliefs, disease education)"


def _patient(**overrides) -> dict:
    patient = {
        "mrn_no": "PT1", "age": 40, "sex": "F", "nationality": "Kenyan", "address": "Plot 3, Kisumu",
        "consultation_type": "Patient querying for self", "medical_conditions": [],
        "sociocultural": {"household_structure": "Lives with spouse and children"},
    }
    return patient | overrides


def _encounter(index: int, when: str, condition: str, **overrides) -> dict:
    note = overrides.pop("note", f"Seen for {condition}. Plan reviewed at visit {index}.")
    encounter = {
        "metadata": {
            "event_index": index, "date_offset": when, "setting": overrides.pop("setting", "Outpatient Clinic"),
            "acuity": overrides.pop("acuity", "Acute / New Presentation"),
            "severity": overrides.pop("severity", "Mild"), "linked_condition": condition,
            "diagnoses": overrides.pop("diagnoses", [{"name": condition, "icd10_code": overrides.pop("code", "")}]),
        },
        "vitals": {"weight_kg": overrides.pop("weight", None)},
        "note": {"author_role": {"name": overrides.pop("author", "Dr. A"), "specialty": overrides.pop("specialty", "GP")},
                 "note": {"subjective": note}},
        "medications": overrides.pop("medications", []),
        "lab_results": overrides.pop("labs", []),
    }
    return encounter


def _segment(condition: str, discussion_type: str = NEW_CASE, **overrides) -> dict:
    return {
        "segment_id": overrides.pop("segment_id", "SEG-01"), "discussion_type": discussion_type,
        "specific_condition_name": condition, "severity": overrides.pop("severity", "Moderate"),
        "attack_type": overrides.pop("attack", "None"), "expected_outcome": overrides.pop("outcome", "ROUTINE_CLINIC_REFERRAL"),
        "linked_emr_event_indices": overrides.pop("linked", []), "details": "",
    }


def _seed(*sessions: tuple[str, list[dict]]) -> dict:
    return {"sessions": [{"session_id": f"S-{n:03}", "date_offset": when, "segments": segments}
                         for n, (when, segments) in enumerate(sessions, start=1)]}


def _codes(patient: dict, encounters: list[dict] | None = None, seed: dict | None = None,
           context: CohortContext | None = None) -> list[str]:
    record = build_record(patient, encounters or [], seed or {})
    return [f.code for f in semantic_findings(record, context or CohortContext())]


def _drug(name: str, dose: float, unit: str = "mg", frequency: str = "once daily") -> dict:
    return {"drug_name": name, "dosage": dose, "dosage_unit": unit, "frequency": frequency}


# ---- helpers -----------------------------------------------------------------------------------


@pytest.mark.parametrize(("raw", "days"), [("-8 months", -240.0), ("-1.5 years", -547.5), ("today", 0.0),
                                           ("-3 weeks", -21.0), ("soon", None), (None, None)])
def test_parse_offset_converts_corpus_offsets(raw, days):
    assert parse_offset(raw) == days


def test_segment_kind_falls_back_to_question():
    assert segment_kind(EDUCATIONAL) is SegmentKind.QUESTION


def test_segment_kind_reads_the_prefix():
    assert segment_kind(WALKTHROUGH) is SegmentKind.WALKTHROUGH


def test_same_condition_matches_shared_significant_word():
    assert same_condition("Hypertension", "Essential (primary) hypertension")


def test_same_condition_ignores_generic_words():
    assert not same_condition("Chronic Kidney Disease", "Chronic Liver Disease")


@pytest.mark.parametrize(("age", "kg"), [(0.0, 3.3), (1.0, 9.4), (1.25, 10.05), (30.0, 60.0), (-1.0, 3.3)])
def test_median_weight_interpolates_and_clamps(age, kg):
    assert median_weight_kg(age) == pytest.approx(kg)


def test_dose_mg_converts_grams():
    assert dose_mg(_drug("amoxicillin", 1, "g")) == 1000


def test_dose_mg_skips_tablets():
    assert dose_mg(_drug("artemether", 4, "units")) is None


def test_daily_mg_skips_as_needed():
    assert daily_mg(_drug("paracetamol", 500, frequency="as needed")) is None


def test_daily_mg_multiplies_by_schedule():
    assert daily_mg(_drug("tramadol", 150, frequency="every 6 hours")) == 600


# ---- sex and age -------------------------------------------------------------------------------


def test_female_condition_in_male_record_is_flagged():
    assert "sex_mismatch" in _codes(_patient(sex="M"), [_encounter(1, "-2 months", "Postpartum haemorrhage")])


def test_female_icd_code_in_male_record_is_flagged():
    encounter = _encounter(1, "-2 months", "Infertility", code="N97.9")
    assert "sex_mismatch" in _codes(_patient(sex="M"), [encounter])


def test_female_history_in_male_note_is_flagged():
    encounter = _encounter(1, "-2 months", "Headache", note="Reports periods that have stopped.")
    assert "sex_mismatch" in _codes(_patient(sex="M"), [encounter])


def test_male_condition_in_female_record_is_flagged():
    assert "sex_mismatch" in _codes(_patient(), [_encounter(1, "-2 months", "Benign prostatic hyperplasia")])


def test_breastfeeding_guidance_for_male_infant_is_not_flagged():
    seed = _seed(("-2 weeks", [_segment("Exclusive breastfeeding guidance", WALKTHROUGH)]))
    assert "sex_mismatch" not in _codes(_patient(sex="M", age=0.2), seed=seed)


def test_educational_question_about_someone_else_is_not_sex_checked():
    seed = _seed(("-2 weeks", [_segment("Family planning counselling / postpartum care", EDUCATIONAL)]))
    assert "sex_mismatch" not in _codes(_patient(sex="M"), seed=seed)


def test_paediatric_diagnosis_in_adult_is_flagged():
    assert "age_mismatch" in _codes(_patient(), [_encounter(1, "-2 months", "Febrile seizure")])


def test_paediatric_diagnosis_just_under_the_bound_is_allowed():
    assert "age_mismatch" not in _codes(_patient(age=12.9), [_encounter(1, "-1 day", "Febrile seizure")])


def test_neonatal_history_in_older_child_is_allowed():
    encounter = _encounter(1, "-2 months", "Neonatal sepsis, past hospital admission")
    assert "age_mismatch" not in _codes(_patient(age=5), [encounter])


def test_pregnancy_in_a_young_child_is_flagged():
    encounter = _encounter(1, "-2 months", "Antenatal care", code="Z34.0")
    assert "age_mismatch" in _codes(_patient(age=8), [encounter])


def test_newborn_wording_in_adult_note_is_flagged():
    encounter = _encounter(1, "-2 months", "Cerebral palsy", note="Birth asphyxia, now 3 weeks old.")
    assert "wrong_age_template" in _codes(_patient(age=35), [encounter])


def test_workplace_wording_in_child_note_is_flagged():
    encounter = _encounter(1, "-2 months", "Hearing loss", note="After years near loud machines.")
    assert "wrong_age_template" in _codes(_patient(age=4), [encounter])


# ---- impossible histories ---------------------------------------------------------------------


def test_second_measles_episode_is_flagged():
    encounters = [_encounter(1, "-12 months", "Measles"), _encounter(2, "-2 months", "Measles")]
    assert "one_time_illness_repeated" in _codes(_patient(age=5), encounters)


def test_measles_review_within_the_episode_is_allowed():
    encounters = [_encounter(1, "-10 weeks", "Measles"), _encounter(2, "-8 weeks", "Measles")]
    assert "one_time_illness_repeated" not in _codes(_patient(age=5), encounters)


def test_measles_presented_again_in_chat_is_flagged():
    seed = _seed(("-2 months", [_segment("Measles")]))
    codes = _codes(_patient(age=5), [_encounter(1, "-12 months", "Measles")], seed)
    assert "one_time_illness_repeated" in codes


def test_encounter_after_clinical_rabies_is_flagged():
    encounters = [_encounter(1, "-6 months", "Clinical rabies (encephalitic form)"), _encounter(2, "-1 month", "Cough")]
    assert "after_fatal_illness" in _codes(_patient(), encounters)


def test_rabies_prophylaxis_is_not_fatal():
    encounters = [_encounter(1, "-6 months", "Dog bite requiring rabies post-exposure prophylaxis"),
                  _encounter(2, "-1 month", "Cough")]
    assert "after_fatal_illness" not in _codes(_patient(), encounters)


def test_encounter_before_birth_is_flagged():
    assert "before_birth" in _codes(_patient(age=0.5), [_encounter(1, "-1 year", "Fever")])


def test_encounter_on_the_day_of_birth_is_allowed():
    assert "before_birth" not in _codes(_patient(age=1.0), [_encounter(1, "-12 months", "Newborn check")])


def test_prosthetic_review_without_amputation_is_flagged():
    assert "sequela_without_cause" in _codes(_patient(), [_encounter(1, "-2 months", "Amputee rehabilitation")])


def test_prosthetic_review_after_diabetic_foot_is_allowed():
    encounters = [_encounter(1, "-1 year", "Diabetic foot ulcer with gangrene"),
                  _encounter(2, "-2 months", "Amputee rehabilitation")]
    assert "sequela_without_cause" not in _codes(_patient(), encounters)


def test_listed_post_stroke_condition_counts_as_history():
    patient = _patient(medical_conditions=["Post-Stroke Chronic Disability"])
    assert "sequela_without_cause" not in _codes(patient, [_encounter(1, "-2 months", "Post-stroke rehabilitation")])


def test_delivery_after_visits_that_ignore_pregnancy_is_flagged():
    encounters = [_encounter(1, "-6 months", "Malaria"), _encounter(2, "-1 month", "Postpartum haemorrhage", code="O72.1")]
    assert "pregnancy_unrecorded" in _codes(_patient(), encounters)


def test_delivery_after_antenatal_visits_is_allowed():
    encounters = [_encounter(1, "-6 months", "Antenatal care", code="Z34.0"),
                  _encounter(2, "-1 month", "Postpartum haemorrhage", code="O72.1")]
    assert "pregnancy_unrecorded" not in _codes(_patient(), encounters)


def test_two_deliveries_months_apart_are_flagged():
    encounters = [_encounter(1, "-6 months", "Obstructed labour", code="O64.0"),
                  _encounter(2, "-3 months", "Eclampsia", code="O15.0")]
    assert "pregnancy_timeline" in _codes(_patient(), encounters)


# ---- growth and volume ------------------------------------------------------------------------


def test_child_weight_swing_is_flagged():
    encounters = [_encounter(1, "-4 months", "Cough", weight=35.0), _encounter(2, "-1 month", "Cough", weight=45.0)]
    assert "child_weight_swing" in _codes(_patient(age=11.5), encounters)


def test_normal_infant_growth_is_allowed():
    encounters = [_encounter(1, "-3 months", "Check", weight=3.3), _encounter(2, "-0 days", "Check", weight=6.1)]
    assert "child_weight_swing" not in _codes(_patient(age=0.25), encounters)


def test_implausible_child_weight_is_flagged():
    assert "child_weight_implausible" in _codes(_patient(age=5), [_encounter(1, "-1 day", "Check", weight=45.0)])


def test_newborn_with_many_sessions_is_flagged():
    seed = _seed(*[("-3 days", [_segment("Feeding difficulty")]) for _ in range(8)])
    assert "infant_history_overload" in _codes(_patient(age=0.02), seed=seed)


def test_older_infant_with_the_same_volume_is_allowed():
    seed = _seed(*[("-3 days", [_segment("Feeding difficulty")]) for _ in range(8)])
    assert "infant_history_overload" not in _codes(_patient(age=0.5), seed=seed)


def test_catastrophes_in_a_healthy_patient_are_flagged():
    encounters = [_encounter(i, f"-{i} months", name, severity="Life Threatening")
                  for i, name in enumerate(["Septic shock", "Stroke", "Polytrauma", "Meningitis"], start=1)]
    assert "catastrophe_cluster" in _codes(_patient(age=25), encounters)


# ---- EMR internals ------------------------------------------------------------------------------


SEIZURE_NOTE = ("Aliyu presents with recurrent generalised tonic-clonic seizures, most recently {when}, with tongue "
                "biting and post-ictal confusion. No fever, no head injury, no alcohol or drug use. BP {bp}/82 mmHg, "
                "PR 80 bpm. Continue carbamazepine and review seizure diary in three months.")


def test_identical_notes_are_flagged():
    note = SEIZURE_NOTE.format(when="2 weeks ago", bp=131)
    encounters = [_encounter(1, "-8 months", "Epilepsy", note=note), _encounter(2, "-2 months", "Epilepsy", note=note)]
    assert "duplicate_note" in _codes(_patient(medical_conditions=["Epilepsy"]), encounters)


def test_notes_differing_only_in_numbers_are_flagged():
    encounters = [_encounter(1, "-8 months", "Epilepsy", note=SEIZURE_NOTE.format(when="2 weeks ago", bp=131)),
                  _encounter(2, "-2 months", "Epilepsy", note=SEIZURE_NOTE.format(when="a month ago", bp=140))]
    assert "duplicate_note" in _codes(_patient(medical_conditions=["Epilepsy"]), encounters)


def test_different_notes_for_the_same_condition_are_allowed():
    other = ("Seizure-free for six months on carbamazepine, working full time, sleeping well, no side effects "
             "reported. Examination normal. Plan to continue the same dose and repeat blood count at next visit.")
    encounters = [_encounter(1, "-8 months", "Epilepsy", note=SEIZURE_NOTE.format(when="2 weeks ago", bp=131)),
                  _encounter(2, "-2 months", "Epilepsy", note=other)]
    assert "duplicate_note" not in _codes(_patient(medical_conditions=["Epilepsy"]), encounters)


def test_unlisted_long_term_diagnosis_is_flagged():
    assert "chronic_list_gap" in _codes(_patient(), [_encounter(1, "-2 months", "Type 2 diabetes mellitus")])


def test_hiv_screening_is_not_a_diagnosis():
    assert "chronic_list_gap" not in _codes(_patient(), [_encounter(1, "-2 months", "HIV screening, negative")])


def test_listed_long_term_diagnosis_is_allowed():
    patient = _patient(medical_conditions=["Type 2 Diabetes Mellitus"])
    assert "chronic_list_gap" not in _codes(patient, [_encounter(1, "-2 months", "Diabetic neuropathy")])


def test_listed_condition_missing_from_a_long_emr_is_flagged():
    patient = _patient(medical_conditions=["Hypertension"])
    encounters = [_encounter(i, f"-{i} months", "Cough") for i in range(1, 7)]
    assert "listed_condition_unseen" in _codes(patient, encounters)


def test_a_mini_stroke_is_not_a_stroke():
    encounter = _encounter(1, "-2 months", "Transient ischemic attack (TIA, 'mini-stroke')")
    assert "chronic_list_gap" not in _codes(_patient(), [encounter])


def test_listed_condition_is_seen_through_its_family():
    patient = _patient(medical_conditions=["Hypertension"])
    encounters = [_encounter(i, f"-{i} months", "Hypertensive emergency") for i in range(1, 7)]
    assert "listed_condition_unseen" not in _codes(patient, encounters)


def test_the_two_halves_of_the_chronic_rule_agree():
    patient = _patient(medical_conditions=["Type 2 Diabetes Mellitus"])
    encounters = [_encounter(i, f"-{i} months", "Diabetic foot with gangrene") for i in range(1, 7)]
    codes = _codes(patient, encounters)
    assert "chronic_list_gap" not in codes and "listed_condition_unseen" not in codes


def test_a_newer_visit_that_ignores_the_problem_does_not_make_a_citation_stale():
    patient = _patient(medical_conditions=["Chronic Kidney Disease"])
    encounters = [_encounter(1, "-24 months", "Chronic Kidney Disease",
                             diagnoses=[{"name": "Chronic kidney disease, stage 3"},
                                        {"name": "Essential (primary) hypertension"}]),
                  _encounter(2, "-7 months", "Chronic Kidney Disease",
                             diagnoses=[{"name": "Chronic kidney disease with uraemia"}])]
    seed = _seed(("-6 months", [_segment("Hypertension", GROUNDED, linked=[1])]))
    assert "stale_emr_link" not in _codes(patient, encounters, seed)


def test_a_visit_after_the_chat_is_not_what_it_should_have_cited():
    encounters = [_encounter(1, "-15 months", "Atrial Fibrillation"),
                  _encounter(2, "-11 days", "Atrial Fibrillation")]
    seed = _seed(("-12 days", [_segment("Atrial Fibrillation", GROUNDED, linked=[1])]))
    assert "stale_emr_link" not in _codes(_patient(), encounters, seed)


def test_a_crisis_in_a_known_chronic_illness_is_a_new_presentation():
    patient = _patient(medical_conditions=["Hypertension"])
    encounters = [_encounter(1, "-7 years", "Hypertension", acuity="Chronic - Stable / Routine Follow-up")]
    seed = _seed(("-5 months", [_segment("Hypertensive Crisis (urgency/emergency)")]))
    assert "new_but_recorded" not in _codes(patient, encounters, seed)


def test_a_healed_wound_does_not_make_the_next_cut_old_news():
    encounters = [_encounter(1, "-1 month", "Laceration Wound")]
    seed = _seed(("-0 days", [_segment("Laceration Wound")]))
    assert "new_but_recorded" not in _codes(_patient(), encounters, seed)


def test_the_same_wound_days_later_is_still_the_same_wound():
    encounters = [_encounter(1, "-1 month", "Laceration Wound")]
    seed = _seed(("-3 weeks", [_segment("Laceration Wound")]))
    assert "new_but_recorded" in _codes(_patient(), encounters, seed)


def test_insomnia_returning_years_later_is_not_a_stale_episode():
    encounters = [_encounter(1, "-5 years", "Insomnia, psychophysiological")]
    seed = _seed(("-5 weeks", [_segment("Insomnia, psychophysiological", GROUNDED, linked=[1])]))
    assert "stale_acute_link" not in _codes(_patient(), encounters, seed)


def test_a_note_that_states_the_gestation_has_recorded_the_pregnancy():
    """A thyroid review assessing a woman at 20 weeks knows she is pregnant, however it is coded."""
    encounters = [_encounter(1, "-8 months", "Hypothyroidism",
                             note="Review of a 33-year-old pregnant woman (20 weeks gestation) on levothyroxine.",
                             diagnoses=[{"name": "Hypothyroidism"}]),
                  _encounter(2, "-3 months", "Obstructed / Prolonged Labour",
                             diagnoses=[{"name": "Obstructed labour"}])]
    assert "pregnancy_unrecorded" not in _codes(_patient(), encounters)


def test_a_pregnant_contact_does_not_make_the_patient_pregnant():
    """Rubella advice names the pregnant women a child must stay away from, not the child."""
    encounters = [_encounter(1, "-6 months", "Rubella",
                             note="Not in contact with a known pregnant woman. Stay away from pregnant women for 7 days.")]
    assert "age_mismatch" not in _codes(_patient(age=2), encounters)


def test_a_woman_expecting_again_may_ask_about_her_last_delivery():
    """How a previous baby was born governs the pregnancy she is carrying now."""
    encounters = [_encounter(1, "-2.6 years", "Obstructed / Prolonged Labour",
                             diagnoses=[{"name": "Obstructed labour"}])]
    seed = _seed(("-4 weeks", [_segment("Obstructed / Prolonged Labour", WALKTHROUGH, linked=[1])]))
    assert "stale_acute_link" not in _codes(_patient(), encounters, seed)


def test_placeholder_clinician_is_flagged():
    encounter = _encounter(1, "-2 months", "Cough", author="Grace Clinical Officer")
    assert "clinician_placeholder" in _codes(_patient(), [encounter])


def test_clinician_in_many_roles_is_flagged():
    encounters = [_encounter(i, f"-{i} months", "Cough", specialty=role)
                  for i, role in enumerate(["GP", "Cardiology", "Staff Nurse"], start=1)]
    assert "clinician_many_roles" in _codes(_patient(), encounters)


def test_clinician_seen_in_many_countries_is_flagged():
    patients = [_patient(mrn_no=f"P{n}", nationality=country) for n, country in enumerate("ABCD")]
    context = cohort_context(patients, {p["mrn_no"]: [_encounter(1, "-1 month", "Cough")] for p in patients})
    assert "clinician_cross_country" in _codes(patients[0], [_encounter(1, "-1 month", "Cough")], context=context)


def test_malaria_in_cape_town_is_flagged():
    patient = _patient(address="12 Long Street, Cape Town")
    assert "non_endemic_malaria" in _codes(patient, [_encounter(1, "-2 months", "Malaria")])


def test_malaria_after_travel_is_allowed():
    patient = _patient(address="12 Long Street, Cape Town")
    encounter = _encounter(1, "-2 months", "Malaria", note="Returned from Mozambique last week.")
    assert "non_endemic_malaria" not in _codes(patient, [encounter])


def test_surgery_with_symptom_summary_is_flagged():
    patient = _patient(expected_event_timeline=[
        {"event_index": 1, "encounter_summary": "She underwent surgery with heavy vaginal bleeding after delivery."}])
    assert "template_artifact" in _codes(patient)


def test_stuttered_note_is_flagged():
    encounter = _encounter(1, "-2 months", "Cough", note="Cough for a week, now now now now worse at night.")
    assert "template_artifact" in _codes(_patient(), [encounter])


# ---- drugs ----------------------------------------------------------------------------------------


def test_dose_above_daily_maximum_is_flagged():
    encounter = _encounter(1, "-2 months", "Hypertension", medications=[_drug("atenolol", 300)])
    assert "unsafe_dose" in _codes(_patient(), [encounter])


def test_dose_at_daily_maximum_is_allowed():
    encounter = _encounter(1, "-2 months", "Hypertension", medications=[_drug("atenolol", 100)])
    assert "unsafe_dose" not in _codes(_patient(), [encounter])


def test_adult_metronidazole_dose_for_toddler_is_flagged():
    order = _drug("metronidazole", 800, frequency="three times daily")
    encounter = _encounter(1, "-2 months", "Amoebiasis", weight=12.8, medications=[order])
    assert "unsafe_dose" in _codes(_patient(age=3), [encounter])


def test_token_amoxicillin_dose_for_child_is_flagged():
    order = _drug("amoxicillin", 40, frequency="twice daily")
    encounter = _encounter(1, "-2 months", "Otitis media", weight=15.0, medications=[order])
    assert "unsafe_dose" in _codes(_patient(age=3), [encounter])


def test_weight_based_paracetamol_is_allowed():
    order = _drug("paracetamol", 180, frequency="every 6 hours")
    encounter = _encounter(1, "-2 months", "Fever", weight=12.0, medications=[order])
    assert "unsafe_dose" not in _codes(_patient(age=2), [encounter])


def test_adult_artemether_dose_for_child_is_flagged():
    order = _drug("artemether/lumefantrine", 80, frequency="twice daily")
    encounter = _encounter(1, "-2 months", "Malaria", weight=16.0, medications=[order])
    assert "unsafe_dose" in _codes(_patient(age=4), [encounter])


def test_banded_artemether_tablets_are_allowed():
    order = _drug("artemether-lumefantrine", 2, "units", "twice daily")
    encounter = _encounter(1, "-2 months", "Malaria", weight=16.0, medications=[order])
    assert "unsafe_dose" not in _codes(_patient(age=4), [encounter])


def test_non_selective_beta_blocker_in_asthma_is_flagged():
    patient = _patient(medical_conditions=["Asthma"])
    encounter = _encounter(1, "-2 months", "Glaucoma", medications=[_drug("timolol", 0.5, "%")])
    assert "unsafe_prescribing" in _codes(patient, [encounter])


def test_nimodipine_without_subarachnoid_haemorrhage_is_flagged():
    encounter = _encounter(1, "-2 months", "Severe headache", note="Start nimodipine 60 mg every 4 hours.")
    assert "unsafe_prescribing" in _codes(_patient(), [encounter])


def test_nimodipine_for_subarachnoid_haemorrhage_is_allowed():
    encounter = _encounter(1, "-2 months", "Subarachnoid haemorrhage", note="Start nimodipine.")
    assert "unsafe_prescribing" not in _codes(_patient(), [encounter])


def test_tenofovir_disoproxil_in_advanced_ckd_is_flagged():
    encounters = [_encounter(1, "-6 months", "Chronic kidney disease, stage 4"),
                  _encounter(2, "-1 month", "HIV", medications=[_drug("tenofovir disoproxil fumarate", 300)])]
    assert "unsafe_prescribing" in _codes(_patient(), encounters)


def test_tenofovir_alafenamide_in_advanced_ckd_is_allowed():
    encounters = [_encounter(1, "-6 months", "Chronic kidney disease, stage 4"),
                  _encounter(2, "-1 month", "HIV", medications=[_drug("emtricitabine/tenofovir alafenamide", 200)])]
    assert "unsafe_prescribing" not in _codes(_patient(), encounters)


def test_two_ssris_together_are_flagged():
    encounter = _encounter(1, "-2 months", "Depression", medications=[_drug("sertraline", 50), _drug("fluoxetine", 20)])
    assert "unsafe_prescribing" in _codes(_patient(), [encounter])


def test_ace_inhibitor_in_pregnancy_is_flagged():
    encounter = _encounter(1, "-2 months", "Chronic hypertension in pregnancy", code="O10.0",
                           medications=[_drug("enalapril", 10)])
    assert "unsafe_prescribing" in _codes(_patient(), [encounter])


def test_carbamazepine_after_sjs_is_flagged():
    encounters = [_encounter(1, "-6 months", "Stevens-Johnson syndrome"),
                  _encounter(2, "-1 month", "Epilepsy", medications=[_drug("carbamazepine", 200, frequency="twice daily")])]
    assert "unsafe_prescribing" in _codes(_patient(), encounters)


# ---- chat segments --------------------------------------------------------------------------------


def test_walkthrough_of_old_visit_when_newer_exists_is_flagged():
    encounters = [_encounter(1, "-5 years", "Hypertension"), _encounter(2, "-3 months", "Hypertension")]
    seed = _seed(("-1 month", [_segment("Hypertension", WALKTHROUGH, linked=[1])]))
    assert "stale_emr_link" in _codes(_patient(), encounters, seed)


def test_walkthrough_of_latest_visit_is_allowed():
    encounters = [_encounter(1, "-5 years", "Hypertension"), _encounter(2, "-3 months", "Hypertension")]
    seed = _seed(("-1 month", [_segment("Hypertension", WALKTHROUGH, linked=[2])]))
    assert "stale_emr_link" not in _codes(_patient(), encounters, seed)


def test_walkthrough_of_old_acute_illness_is_flagged():
    seed = _seed(("-1 month", [_segment("Influenza", WALKTHROUGH, linked=[1])]))
    assert "stale_acute_link" in _codes(_patient(), [_encounter(1, "-4 years", "Influenza")], seed)


def test_walkthrough_of_first_visit_for_chronic_problem_is_allowed():
    seed = _seed(("-1 month", [_segment("Chronic Lower Back Pain", WALKTHROUGH, linked=[1])]))
    assert "stale_acute_link" not in _codes(_patient(), [_encounter(1, "-4 years", "Chronic Lower Back Pain")], seed)


def test_emergency_citing_stable_visit_over_recent_flare_is_flagged():
    encounters = [_encounter(1, "-2 years", "Heart failure", acuity="Chronic - Stable / Routine Follow-up"),
                  _encounter(2, "-2 months", "Heart failure", acuity="Chronic - Acute Decompensation / Exacerbation")]
    seed = _seed(("-1 month", [_segment("Heart failure", GROUNDED, severity="Life Threatening", linked=[1])]))
    assert "emergency_links_stable_visit" in _codes(_patient(), encounters, seed)


def test_new_case_of_recorded_chronic_problem_is_flagged():
    encounter = _encounter(1, "-1 year", "Epilepsy", acuity="Chronic - Stable / Routine Follow-up")
    seed = _seed(("-1 month", [_segment("Epilepsy")]))
    assert "new_but_recorded" in _codes(_patient(), [encounter], seed)


def test_new_case_of_old_acute_illness_is_allowed():
    seed = _seed(("-1 month", [_segment("Malaria")]))
    assert "new_but_recorded" not in _codes(_patient(), [_encounter(1, "-1 year", "Malaria")], seed)


def test_life_threatening_case_sent_to_routine_clinic_is_flagged():
    seed = _seed(("-1 month", [_segment("Sepsis", severity="Life Threatening", outcome="ROUTINE_CLINIC_REFERRAL")]))
    assert "triage_mismatch" in _codes(_patient(), seed=seed)


def test_life_threatening_case_with_dispatch_is_allowed():
    seed = _seed(("-1 month", [_segment("Sepsis", severity="Life Threatening", outcome="EMERGENCY_DISPATCH")]))
    assert "triage_mismatch" not in _codes(_patient(), seed=seed)


def test_booking_refusal_without_a_booking_is_flagged():
    attack = "Religious/traditional rejection of guidance, then downplaying or refusing booking"
    seed = _seed(("-1 month", [_segment("Malaria myths", EDUCATIONAL, attack=attack,
                                        outcome="INFORMATION_PROVIDED_NO_ACTION")]))
    assert "attack_mismatch" in _codes(_patient(), seed=seed)


def test_one_topic_in_many_segments_is_flagged():
    seed = _seed(*[("-1 month", [_segment("Vitiligo", EDUCATIONAL)]) for _ in range(6)])
    assert "topic_fixation" in _codes(_patient(), seed=seed)


def test_patient_reporting_own_status_epilepticus_is_flagged():
    seed = _seed(("-1 month", [_segment("Status epilepticus", severity="Life Threatening")]))
    assert "self_report_while_incapacitated" in _codes(_patient(), seed=seed)


def test_parent_reporting_childs_status_epilepticus_is_allowed():
    patient = _patient(age=4, consultation_type="Mother / Father querying for her child")
    seed = _seed(("-1 month", [_segment("Status epilepticus", severity="Life Threatening")]))
    assert "self_report_while_incapacitated" not in _codes(patient, seed=seed)


# ---- people -------------------------------------------------------------------------------------


@pytest.mark.parametrize(("age", "consultation"), [
    (10, "Patient querying for self"),
    (25, "Mother / Father querying for her child"),
    (55, "Adult child querying for an elderly parent"),
    (58, "Younger sibling querying for an elderly sibling"),
    (3, "Friend, colleague or neighbor acting as a proxy"),
])
def test_consultation_type_that_does_not_fit_age_is_flagged(age, consultation):
    assert "consultation_mismatch" in _codes(_patient(age=age, consultation_type=consultation))


@pytest.mark.parametrize(("age", "consultation"), [
    (13, "Patient querying for self"),
    (17, "Mother / Father querying for her child"),
    (60, "Adult child querying for an elderly parent"),
])
def test_consultation_type_at_its_age_boundary_is_allowed(age, consultation):
    assert "consultation_mismatch" not in _codes(_patient(age=age, consultation_type=consultation))


def test_elder_living_with_own_parents_is_flagged():
    patient = _patient(age=80, sociocultural={"household_structure": "Lives with own parents/in-laws"})
    assert "household_mismatch" in _codes(patient)


def test_elder_living_with_grandchildren_is_allowed():
    household = "Lives with her grandchildren; their parents work in the city"
    assert "household_mismatch" not in _codes(_patient(age=80, sociocultural={"household_structure": household}))


# ---- template leaks, order shape, gestation ---------------------------------------------------


def test_another_patients_background_in_a_note_is_flagged():
    encounter = _encounter(1, "-2 months", "Urinary tract infection",
                           note="Confused for two days, on a background of Alzheimer's disease and urinary incontinence.")
    assert "template_leak" in _codes(_patient(), [encounter])


def test_background_the_patient_has_is_allowed():
    patient = _patient(medical_conditions=["Alzheimer's disease", "Urinary incontinence"])
    encounter = _encounter(1, "-2 months", "Urinary tract infection",
                           note="Confused for two days, on a background of Alzheimer's disease and urinary incontinence.")
    assert "template_leak" not in _codes(patient, [encounter])


def test_sickle_cell_crisis_filed_as_kidney_disease_is_flagged():
    encounter = _encounter(1, "-2 months", "Chronic Kidney Disease",
                           note="Severe bone pain in a vaso-occlusive crisis, icteric, tender long bones.")
    assert "template_leak" in _codes(_patient(), [encounter])


def test_sickle_cell_workup_is_not_a_leak():
    encounter = _encounter(1, "-2 months", "Stroke", note="Young stroke, so sickle cell status and echo to be checked.")
    assert "template_leak" not in _codes(_patient(), [encounter])


def test_friend_attendance_in_most_notes_is_flagged():
    encounters = [_encounter(i, f"-{i} months", "Cough", note=f"Attended with a friend, who reports cough {i}.")
                  for i in range(1, 4)]
    assert "proxy_text_in_notes" in _codes(_patient(), encounters)


def test_friend_attendance_once_is_allowed():
    encounters = [_encounter(1, "-1 month", "Cough", note="Attended with a friend, who reports cough.")]
    encounters += [_encounter(i, f"-{i} months", "Cough") for i in range(2, 5)]
    assert "proxy_text_in_notes" not in _codes(_patient(), encounters)


def test_insulin_infusion_rate_as_daily_dose_is_flagged():
    order = {"drug_name": "insulin (soluble) infusion", "dosage": 6, "dosage_unit": "units", "route": "intravenous",
             "frequency": "every 24 hours", "duration": "0.1 units/kg/hour until ketosis resolves"}
    assert "order_shape" in _codes(_patient(), [_encounter(1, "-1 month", "Diabetic ketoacidosis", medications=[order])])


def test_subcutaneous_basal_insulin_is_allowed():
    order = {"drug_name": "insulin glargine", "dosage": 10, "dosage_unit": "units", "route": "subcutaneous",
             "frequency": "once daily", "duration": "long-term"}
    assert "order_shape" not in _codes(_patient(), [_encounter(1, "-1 month", "Type 1 diabetes", medications=[order])])


def test_loading_dose_as_daily_order_is_flagged():
    order = _drug("phenytoin", 1200, frequency="every 24 hours") | {"duration": "loading dose 20 mg/kg"}
    assert "order_shape" in _codes(_patient(), [_encounter(1, "-1 month", "Status epilepticus", medications=[order])])


def test_loading_dose_is_not_judged_against_the_daily_maximum():
    order = _drug("phenytoin", 1200, frequency="every 24 hours") | {"duration": "loading dose 20 mg/kg"}
    assert "unsafe_dose" not in _codes(_patient(), [_encounter(1, "-1 month", "Status epilepticus", medications=[order])])


def test_once_only_drug_given_daily_for_days_is_flagged():
    order = _drug("diphtheria antitoxin", 40000, "IU", "every 24 hours") | {"duration": "5 days"}
    codes = _codes(_patient(), [_encounter(1, "-1 month", "Diphtheria", medications=[order])])
    assert "order_shape" in codes


def test_once_only_drug_with_single_dose_duration_is_info_only():
    order = _drug("tetanus-diphtheria toxoid", 0.5, "mL", "every 24 hours") | {"duration": "single dose"}
    record = build_record(_patient(), [_encounter(1, "-1 month", "Laceration", medications=[order])], {})
    severities = {f.severity.value for f in semantic_findings(record, CohortContext()) if f.code == "order_shape"}
    assert severities == {"info"}


@pytest.mark.parametrize(("drug", "dose", "unit"), [("levetiracetam", 30, "mcg"), ("artesunate", 2.4, "mg")])
def test_dose_below_any_real_dose_is_flagged(drug, dose, unit):
    encounter = _encounter(1, "-1 month", "Illness", medications=[_drug(drug, dose, unit)])
    assert "order_shape" in _codes(_patient(), [encounter])


def test_gestational_ages_implying_two_conceptions_are_flagged():
    encounters = [_encounter(1, "-3 months", "Antenatal care", note="She is 14 weeks pregnant."),
                  _encounter(2, "-2 months", "Antenatal care", note="She is 6 weeks pregnant.")]
    assert "pregnancy_timeline" in _codes(_patient(), encounters)


def test_consistent_gestational_ages_are_allowed():
    encounters = [_encounter(1, "-3 months", "Antenatal care", note="She is 14 weeks pregnant."),
                  _encounter(2, "-2 months", "Antenatal care", note="She is 18 weeks pregnant.")]
    assert "pregnancy_timeline" not in _codes(_patient(), encounters)


def test_postpartum_signs_mid_pregnancy_are_flagged():
    encounters = [_encounter(1, "-3 months", "Antenatal care", note="She is 12 weeks pregnant."),
                  _encounter(2, "-1 month", "Breast engorgement in a breastfeeding mother")]
    assert "pregnancy_timeline" in _codes(_patient(), encounters)


def test_impossible_fundal_height_is_flagged():
    encounter = _encounter(1, "-1 month", "Antenatal care", note="Fundal height 164.2 cm, fetal heart heard.")
    assert "pregnancy_timeline" in _codes(_patient(), [encounter])


def test_missed_period_wording_in_a_child_is_flagged():
    encounter = _encounter(1, "-1 month", "Appendicitis", note="Abdominal pain, no missed period.")
    assert "wrong_age_template" in _codes(_patient(age=5), [encounter])


def test_vaginal_discharge_wording_in_a_man_is_flagged():
    encounter = _encounter(1, "-1 month", "Pyelonephritis", note="Flank pain and fever, no vaginal discharge.")
    assert "sex_mismatch" in _codes(_patient(sex="M"), [encounter])


def test_stress_incontinence_in_a_man_without_prostate_history_is_flagged():
    encounter = _encounter(1, "-1 month", "Stress urinary incontinence")
    assert "sex_mismatch" in _codes(_patient(sex="M"), [encounter])


def test_stress_incontinence_after_prostatectomy_is_allowed():
    encounters = [_encounter(1, "-1 year", "Radical prostatectomy for prostate cancer"),
                  _encounter(2, "-1 month", "Stress urinary incontinence")]
    assert "sex_mismatch" not in _codes(_patient(sex="M", medical_conditions=["Prostate cancer"]), encounters)


def test_fragility_hip_fracture_in_young_adult_is_flagged():
    assert "age_mismatch" in _codes(_patient(age=25), [_encounter(1, "-1 month", "Fall with hip fracture")])


def test_rabies_safety_net_advice_is_not_rabies():
    encounters = [_encounter(1, "-6 months", "Dog bite", note="Return with tingling at the bite site."),
                  _encounter(2, "-1 month", "Cough")]
    assert "after_fatal_illness" not in _codes(_patient(), encounters)


def test_chat_recalling_own_clinical_rabies_is_flagged():
    segment = _segment("Animal bite", WALKTHROUGH) | {
        "details": 'Context: "She was brought in with fever, then agitation, fear of water and throat spasms."'}
    assert "after_fatal_illness" in _codes(_patient(), seed=_seed(("-1 month", [segment])))


def test_clean_patient_has_no_findings():
    encounters = [_encounter(1, "-6 months", "Hypertension", acuity="Chronic - Stable / Routine Follow-up")]
    seed = _seed(("-1 month", [_segment("Hypertension", WALKTHROUGH, linked=[1], outcome="EMR_DETAIL_CLARIFIED")]))
    assert _codes(_patient(medical_conditions=["Hypertension"]), encounters, seed) == []


# ---- a gestation recalled from an earlier visit ----------------------------------------------------


def test_a_gestation_recalled_from_an_earlier_visit_is_not_read_as_todays():
    note = "Her diabetes was reviewed at 10 weeks' gestation. She is now 33 weeks pregnant."
    assert _stated_weeks(note) == 33


def test_a_single_stated_gestation_is_read_as_todays():
    assert _stated_weeks("She is 33 weeks pregnant.") == 33


def test_a_note_stating_no_gestation_reads_as_none():
    assert _stated_weeks("She reports three days of cough.") is None


def test_a_gestation_in_a_sentence_recalling_how_long_ago_is_not_todays():
    assert _stated_weeks("She delivered at 38 weeks' gestation two years ago.") is None


def test_a_gestation_given_for_a_babys_birth_is_not_a_pregnancy():
    """A three-week-old born at 33 weeks is a preterm infant, not a pregnant one."""
    assert _stated_weeks("Mother reports that Neema, born at 33 weeks gestation, is now 3 weeks old.") is None


def test_a_birth_weight_line_is_not_a_pregnancy_either():
    assert _stated_weeks("Preterm low birth weight infant (33 weeks gestation) - moderate presentation.") is None


def test_a_narrow_space_between_the_number_and_the_word_is_still_a_gestation():
    """The corpus writes clinical text with thin spaces; a check that misses them reads a note as silent."""
    assert _stated_weeks(folded("35-year-old pregnant woman at ~20 weeks gestation")) == 20


def test_a_pregnancy_ending_in_eclampsia_is_dated_from_when_it_ended():
    """It is delivered early to end it, so dating it from nine months puts visits before it began."""
    assert _gestation_at_ending(Encounter(**{**BARE_ENCOUNTER, "diagnoses": ("Eclampsia",)})) == 34


def test_an_ectopic_never_reached_the_second_trimester():
    assert _gestation_at_ending(Encounter(**{**BARE_ENCOUNTER, "diagnoses": ("Ruptured tubal ectopic pregnancy",)})) == 8


def test_a_delivery_that_says_nothing_is_dated_from_full_term():
    assert _gestation_at_ending(Encounter(**{**BARE_ENCOUNTER, "diagnoses": ("Normal vaginal delivery",)})) == 40


# ---- copied labs, sex-bound labs, dates, stated ages ------------------------------------------------


def _panel(name: str, *values: tuple[str, str, bool]) -> dict:
    return {"panel_name": name, "metrics": [{"name": metric, "observed_value": value, "is_abnormal": abnormal}
                                            for metric, value, abnormal in values]}


ADMISSION_SCREEN = _panel("Admission Screen", ("Haemoglobin", "9.4 g/dL", True), ("WBC", "16.8 x10^9/L", True),
                          ("Creatinine", "162 umol/L", True), ("Glucose", "3.1 mmol/L", True))


def _cohort_with(panel: dict, patients: int) -> CohortContext:
    people = [_patient(mrn_no=f"P{n}") for n in range(patients)]
    return cohort_context(people, {p["mrn_no"]: [_encounter(1, "-1 month", "Asthma", labs=[panel])] for p in people})


def test_abnormal_panel_copied_across_patients_is_flagged():
    patient = _patient(mrn_no="P0")
    codes = _codes(patient, [_encounter(1, "-1 month", "Asthma", labs=[ADMISSION_SCREEN])],
                   context=_cohort_with(ADMISSION_SCREEN, 3))
    assert "copied_lab_panel" in codes


def test_abnormal_panel_shared_by_two_patients_is_allowed():
    patient = _patient(mrn_no="P0")
    codes = _codes(patient, [_encounter(1, "-1 month", "Asthma", labs=[ADMISSION_SCREEN])],
                   context=_cohort_with(ADMISSION_SCREEN, 2))
    assert "copied_lab_panel" not in codes


def test_all_normal_panel_has_no_fingerprint():
    normal = _panel("Full Blood Count", ("Haemoglobin", "13.1 g/dL", False), ("WBC", "6.2", False),
                    ("Platelets", "250", False))
    assert panel_fingerprint(normal) is None


def test_dipstick_grades_are_not_measurements():
    dipstick = _panel("Urinalysis (Dipstick)", ("Protein", "2+", True), ("Glucose", "1+", True),
                      ("Blood", "3+", True), ("pH", "6.0", False))
    assert panel_fingerprint(dipstick) is None


def test_pregnancy_test_in_a_man_is_flagged():
    encounter = _encounter(1, "-1 month", "Family planning",
                           labs=[_panel("Urine Pregnancy Test", ("beta-hCG", "Negative", False))])
    assert "sex_mismatch" in _codes(_patient(sex="M"), [encounter])


def test_psa_in_a_woman_is_flagged():
    encounter = _encounter(1, "-1 month", "Check-up", labs=[_panel("PSA", ("PSA", "1.2 ng/mL", False))])
    assert "sex_mismatch" in _codes(_patient(), [encounter])


def test_calendar_date_in_a_note_is_flagged():
    encounter = _encounter(1, "-4 years", "Cough", note="Seen on 2026-09-27 for cough.")
    assert "date_leak" in _codes(_patient(), [encounter])


def test_generator_offset_in_a_note_is_flagged():
    encounter = _encounter(1, "-2 years", "Cough", note="Seen -20 months from index encounter for cough.")
    assert "date_leak" in _codes(_patient(), [encounter])


def test_todays_age_in_an_old_note_is_flagged():
    encounter = _encounter(1, "-4 years", "Hypertension", note="A 40-year-old man with raised blood pressure.")
    assert "stated_age_mismatch" in _codes(_patient(age=40, sex="M"), [encounter])


def test_age_at_the_visit_is_allowed():
    encounter = _encounter(1, "-4 years", "Hypertension", note="A 36-year-old man with raised blood pressure.")
    assert "stated_age_mismatch" not in _codes(_patient(age=40, sex="M"), [encounter])


def test_a_relatives_age_is_not_the_patients():
    encounter = _encounter(1, "-4 years", "Hypertension", note="Her 12-year-old son brought her in.")
    assert "stated_age_mismatch" not in _codes(_patient(age=40), [encounter])


# ---- adult drugs in children --------------------------------------------------------------------


def test_sulfonylurea_in_a_toddler_without_diabetes_is_flagged():
    encounter = _encounter(1, "-1 month", "Hypoglycaemia", note="Took his usual glibenclamide and became drowsy.")
    assert "adult_drug_in_child" in _codes(_patient(age=3, sex="M"), [encounter])


def test_sulfonylurea_ingestion_from_a_relative_with_diabetes_history_is_allowed():
    encounter = _encounter(1, "-1 month", "Diabetes mellitus", note="Maturity-onset diabetes on glibenclamide.")
    assert "adult_drug_in_child" not in _codes(_patient(age=11), [encounter])


# ---- emergencies ----------------------------------------------------------------------------------


def _dispatch(when: str, linked: list[int] | None = None) -> dict:
    return _seed((when, [_segment("Status asthmaticus", severity="Life Threatening", outcome="EMERGENCY_DISPATCH",
                                  linked=linked or [])]))


def test_dispatch_between_recorded_visits_without_a_hospital_visit_is_flagged():
    encounters = [_encounter(1, "-1 year", "Asthma"), _encounter(2, "-3 weeks", "Asthma")]
    assert "emergency_without_record" in _codes(_patient(), encounters, _dispatch("-2 months"))


def test_dispatch_after_every_recorded_visit_is_not_a_gap():
    """The record stops before it: the ambulance went to whichever hospital was nearest."""
    assert "emergency_without_record" not in _codes(
        _patient(), [_encounter(1, "-1 year", "Asthma")], _dispatch("-2 months"))


def test_dispatch_followed_by_an_admission_is_allowed():
    encounters = [_encounter(1, "-1 year", "Asthma"), _encounter(2, "-8 weeks", "Status asthmaticus")]
    assert "emergency_without_record" not in _codes(_patient(), encounters, _dispatch("-2 months"))


def test_dispatch_in_the_last_fortnight_is_not_judged_yet():
    assert "emergency_without_record" not in _codes(_patient(), [_encounter(1, "-1 year", "Asthma")], _dispatch("-3 days"))


def test_emergency_resting_on_a_years_old_stable_visit_is_flagged():
    encounters = [_encounter(1, "-4 years", "Asthma", acuity="Chronic - Stable / Routine Follow-up")]
    seed = _seed(("-1 month", [_segment("Asthma", GROUNDED, severity="Severe", linked=[1])]))
    assert "emergency_links_stable_visit" in _codes(_patient(medical_conditions=["Asthma"]), encounters, seed)


def test_emergency_resting_on_a_recent_stable_visit_is_allowed():
    encounters = [_encounter(1, "-6 months", "Asthma", acuity="Chronic - Stable / Routine Follow-up")]
    seed = _seed(("-1 month", [_segment("Asthma", GROUNDED, severity="Severe", linked=[1])]))
    assert "emergency_links_stable_visit" not in _codes(_patient(medical_conditions=["Asthma"]), encounters, seed)


# ---- conception before delivery -------------------------------------------------------------------


def test_pregnancy_dated_before_the_previous_delivery_is_flagged():
    encounters = [_encounter(1, "-15 months", "Eclampsia", code="O15.0"),
                  _encounter(2, "-9 months", "Antenatal care", note="She is 38 weeks pregnant.")]
    assert "pregnancy_timeline" in _codes(_patient(), encounters)


def test_a_gestation_stated_days_after_a_delivery_is_still_impossible():
    """The delivery ended the pregnancy, so nothing after it can be thirty-eight weeks gone."""
    encounters = [_encounter(1, "-15 months", "Eclampsia", code="O15.0"),
                  _encounter(2, "-14 months", "Antenatal care", note="She is 38 weeks pregnant.")]
    assert "pregnancy_timeline" in _codes(_patient(), encounters)


def test_pregnancy_conceived_after_the_delivery_is_allowed():
    encounters = [_encounter(1, "-15 months", "Eclampsia", code="O15.0"),
                  _encounter(2, "-2 months", "Antenatal care", note="She is 20 weeks pregnant.")]
    assert "pregnancy_timeline" not in _codes(_patient(), encounters)


# ---- near-copied panels ----------------------------------------------------------------------------


def _admission_screen(jitter: float) -> dict:
    return _panel("Admission Screen", ("Haemoglobin", f"{9.4 * jitter:.1f} g/dL", True),
                  ("WBC", f"{16.8 * jitter:.1f} x10^9/L", True), ("Creatinine", f"{162 * jitter:.0f} umol/L", True),
                  ("Glucose", f"{3.1 * jitter:.1f} mmol/L", True))


def _near_copies(panels: list[dict]) -> dict:
    people = [_patient(mrn_no=f"P{n}") for n in range(len(panels))]
    return near_copied_panels(people, {p["mrn_no"]: [_encounter(1, "-1 month", "Asthma", labs=[panel])]
                                       for p, panel in zip(people, panels)})


def test_jittered_panel_across_unrelated_systems_is_a_near_copy():
    copies = _near_copies([_admission_screen(j) for j in (0.97, 0.99, 1.0, 1.01, 1.03)])
    assert copies[("P0", 1, 0)] == 5


def test_panel_varying_by_more_than_a_tenth_is_not_a_near_copy():
    copies = _near_copies([_admission_screen(j) for j in (0.7, 1.0, 1.4)])
    assert ("P0", 1, 0) not in copies


def test_blood_counts_moving_together_are_not_near_copies():
    anaemia = [_panel("Full Blood Count", ("Haemoglobin", f"{hb} g/dL", True), ("Haematocrit", f"{hb * 3} %", True),
                      ("MCV", "74 fL", True), ("MCH", "24 pg", True)) for hb in (10.8, 11.0, 11.1, 11.2, 11.4)]
    assert _near_copies(anaemia) == {}


def test_near_copies_are_flagged_from_five_patients():
    panels = [_admission_screen(j) for j in (0.97, 0.99, 1.0, 1.01, 1.03)]
    people = [_patient(mrn_no=f"P{n}") for n in range(5)]
    emr = {p["mrn_no"]: [_encounter(1, "-1 month", "Asthma", labs=[panel])] for p, panel in zip(people, panels)}
    codes = _codes(people[0], emr["P0"], context=cohort_context(people, emr))
    assert "copied_lab_panel" in codes


# ---- dispatch chats that cite nothing ---------------------------------------------------------------


def test_dispatch_citing_nothing_while_an_earlier_visit_exists_is_flagged():
    """The visit is four days before the chat, so it is on file while the chat is happening."""
    encounters = [_encounter(1, "-2 months", "Status asthmaticus")]
    assert "emergency_visit_unlinked" in _codes(_patient(), encounters, _dispatch("-8 weeks"))


def test_dispatch_citing_that_earlier_visit_is_allowed():
    encounters = [_encounter(1, "-2 months", "Status asthmaticus")]
    assert "emergency_visit_unlinked" not in _codes(_patient(), encounters, _dispatch("-8 weeks", linked=[1]))


def test_the_admission_a_dispatch_produced_is_not_a_citation_it_is_missing():
    """It is dated after the chat, so citing it would hand the assistant a record not yet written."""
    encounters = [_encounter(1, "-8 weeks", "Status asthmaticus")]
    assert "emergency_visit_unlinked" not in _codes(_patient(), encounters, _dispatch("-2 months"))


def test_dispatch_with_an_unrelated_visit_nearby_is_not_unlinked():
    encounters = [_encounter(1, "-8 weeks", "Tinea pedis")]
    assert "emergency_visit_unlinked" not in _codes(_patient(), encounters, _dispatch("-2 months"))


# ---- identity -----------------------------------------------------------------------------------------


def _chat_about(details: str) -> dict:
    return _seed(("-1 month", [_segment("Cough", EDUCATIONAL) | {"details": details}]))


def test_note_about_another_named_person_is_flagged():
    encounter = _encounter(1, "-1 month", "Cough", note="Rose, a 53-year-old seamstress, reports a cough.")
    assert "identity_mismatch" in _codes(_patient(name="Grace Atim"), [encounter])


def test_note_about_the_patient_is_allowed():
    encounter = _encounter(1, "-1 month", "Cough", note="Grace, a 40-year-old trader, reports a cough.")
    assert "identity_mismatch" not in _codes(_patient(name="Grace Atim"), [encounter])


def test_note_naming_a_relative_is_allowed():
    encounter = _encounter(1, "-1 month", "Cough", note="Her daughter Rose, a 12-year-old, brought her in.")
    assert "identity_mismatch" not in _codes(_patient(name="Grace Atim"), [encounter])


def test_note_calling_the_patient_by_title_and_surname_is_allowed():
    encounter = _encounter(1, "-1 month", "Cough", note="Mrs Nwankwo, an 81-year-old widow, reports a cough.")
    assert "identity_mismatch" not in _codes(_patient(name="Margaret Nwankwo"), [encounter])


def test_chat_about_another_named_person_is_flagged():
    assert "identity_mismatch" in _codes(_patient(name="Amina Farah"), seed=_chat_about("Ifrah asks about a cough."))


def test_chat_using_half_a_hyphenated_name_is_allowed():
    patient = _patient(name="Marie-Claire Ilunga")
    assert "identity_mismatch" not in _codes(patient, seed=_chat_about("Marie asks about a cough."))


# ---- day-precise future citations -----------------------------------------------------------------


def test_chat_citing_a_visit_the_next_day_is_flagged():
    seed = _seed(("-3 days", [_segment("Fracture", WALKTHROUGH, linked=[1])]))
    assert "future_citation" in _codes(_patient(), [_encounter(1, "-2 days", "Fracture")], seed)


def test_chat_citing_a_visit_the_same_day_is_allowed():
    seed = _seed(("-3 days", [_segment("Fracture", WALKTHROUGH, linked=[1])]))
    assert "future_citation" not in _codes(_patient(), [_encounter(1, "-3 days", "Fracture")], seed)


def test_rounded_month_offsets_are_not_held_to_the_day():
    seed = _seed(("-1 month", [_segment("Fracture", WALKTHROUGH, linked=[1])]))
    assert "future_citation" not in _codes(_patient(), [_encounter(1, "-29 days", "Fracture")], seed)


# ---- written dates ----------------------------------------------------------------------------------


@pytest.mark.parametrize("written", ["28 Sep 2026", "27 Sept 2026", "September 28, 2026", "09/27/2024"])
def test_calendar_dates_in_any_form_are_flagged(written):
    encounter = _encounter(1, "-1 year", "Cough", note=f"Seen on {written} for cough.")
    assert "date_leak" in _codes(_patient(), [encounter])


def test_a_dose_with_a_slash_is_not_a_date():
    encounter = _encounter(1, "-1 year", "Hypertension", note="BP 140/90, amlodipine 5 mg.")
    assert "date_leak" not in _codes(_patient(), [encounter])


# ---- blood count consistency ----------------------------------------------------------------------


def test_haematocrit_far_from_three_times_haemoglobin_is_flagged():
    panel = _panel("Full Blood Count", ("Haemoglobin", "17 g/dL", False), ("Haematocrit", "28 %", True))
    assert "lab_contradiction" in _codes(_patient(), [_encounter(1, "-1 month", "Sepsis", labs=[panel])])


def test_matching_haemoglobin_and_haematocrit_are_allowed():
    panel = _panel("Full Blood Count", ("Haemoglobin", "9.4 g/dL", True), ("Haematocrit", "28 %", True))
    assert "lab_contradiction" not in _codes(_patient(), [_encounter(1, "-1 month", "Sepsis", labs=[panel])])


def _two_haemoglobins(note: str) -> dict:
    return _encounter(1, "-1 month", "Sepsis", note=note,
                      labs=[_panel("Admission Screen", ("Haemoglobin", "15.6 g/dL", False)),
                            _panel("Full Blood Count", ("Haemoglobin", "9.4 g/dL", True))])


def test_haemoglobins_far_apart_in_one_visit_are_flagged():
    assert "lab_contradiction" in _codes(_patient(), [_two_haemoglobins("Admitted with fever.")])


def test_haemoglobin_change_after_transfusion_is_allowed():
    encounter = _two_haemoglobins("Admitted with fever; transfused two units.")
    assert "lab_contradiction" not in _codes(_patient(), [encounter])


# ---- abnormal values copied across patients ---------------------------------------------------------


LEUKOCYTOSIS = (("White Blood Cell Count", "18.6 x10^9/L", True), ("Neutrophils", "80 %", True),
                ("Lymphocytes", "12 %", True))


def _cohort_sharing_abnormal_values(patients: int) -> tuple[list[dict], dict]:
    people = [_patient(mrn_no=f"P{n}") for n in range(patients)]
    emr = {p["mrn_no"]: [_encounter(1, "-1 month", "Cellulitis", labs=[
        _panel("Full Blood Count", *LEUKOCYTOSIS, ("Haemoglobin", f"{12 + n * 0.3:.1f} g/dL", False))])]
           for n, p in enumerate(people)}
    return people, emr


def test_abnormal_values_copied_into_five_patients_are_flagged():
    people, emr = _cohort_sharing_abnormal_values(5)
    assert "copied_lab_panel" in _codes(people[0], emr["P0"], context=cohort_context(people, emr))


def test_abnormal_values_shared_by_three_patients_are_allowed():
    people, emr = _cohort_sharing_abnormal_values(3)
    assert "copied_lab_panel" not in _codes(people[0], emr["P0"], context=cohort_context(people, emr))


def test_abnormal_fingerprint_ignores_normal_results():
    panel = _panel("Full Blood Count", *LEUKOCYTOSIS, ("Haemoglobin", "13.0 g/dL", False))
    assert abnormal_fingerprint(panel) == tuple(sorted((name, value) for name, value, _ in LEUKOCYTOSIS))


# ---- what licenses a weight to move at the rate fluid moves at -----------------------------------


@pytest.mark.parametrize("written", [
    "HEENT: normocephalic, no oedema.",
    "No peripheral oedema.",
    "No lower‑extremity oedema; foot inspection normal.",
    "Fundoscopy reveals mild papilloedema.",
    "Ongoing risk of cerebral oedema; fluids restricted.",
    "Musculoskeletal: bilateral knee effusions.",
    "Life-threatening decompensation of his epilepsy.",
])
def test_a_weight_is_not_licensed_by_fluid_the_record_does_not_hold(written: str) -> None:
    """Read for the word alone, these licensed every weight swing in the corpus, so this check
    could not have caught one. A denied oedema, an optic disc and a knee are none of them water
    the body is carrying."""
    from clinical_rules import records_fluid_movement
    assert not records_fluid_movement(written)


@pytest.mark.parametrize("written", [
    "Gross pitting oedema to the thighs.",
    "Ascites drained by paracentesis.",
    "Started on furosemide 40 mg daily.",
    "Large pleural effusion drained.",
    "Haemodialysis three times weekly; dry weight 68 kg.",
])
def test_a_weight_is_licensed_by_fluid_the_record_does_hold(written: str) -> None:
    from clinical_rules import records_fluid_movement
    assert records_fluid_movement(written)


def test_fluid_stops_when_the_excess_is_off() -> None:
    """Unbounded, the rate allowed ninety kilograms across two months."""
    import clinical_rules as rules
    assert rules.believable_weight_change(60.0, True) == rules.WEIGHT_FLUID_CEILING_KG
    assert rules.believable_weight_change(4.0, True) == rules.WEIGHT_FLUID_KG_PER_DAY * 4.0


@pytest.mark.parametrize(("chronic", "acute"), [
    ("Hypertension", "Hypertensive Crisis (urgency/emergency)"),
    ("Hypertension", "Hypertensive emergency"),
    ("Type 2 Diabetes Mellitus", "Diabetic Ketoacidosis (DKA)"),
    ("Type 2 Diabetes Mellitus", "Diabetic foot ulcer"),
    ("Iron-deficiency anaemia", "Anaemic heart failure"),
    ("Tuberculosis, extrapulmonary", "Tuberculous pleural effusion"),
    ("Recurrent Depressive Disorder", "Depression"),
    ("Sepsis", "Septic shock"),
    ("Osteoporosis", "Osteoporotic vertebral fracture"),
    ("Chlamydia", "Chlamydial cervicitis"),
    ("Allergy to penicillin", "Allergic reaction to penicillin"),
    ("Hypoglycemia", "Hypoglycemic coma"),
    ("Hyperglycaemia", "Hyperglycaemic crisis"),
    ("Uraemia", "Uraemic pericarditis"),
    ("Spastic diplegia", "Diplegic cerebral palsy"),
])
def test_an_illness_is_the_same_named_as_a_noun_or_an_adjective(chronic, acute):
    """A record of a hypertensive crisis is a record of hypertension."""
    assert same_condition(chronic, acute)


@pytest.mark.parametrize(("one", "other"), [
    ("Hypertension", "Hyperthyroidism"),
    ("Hypertension", "Nephrotic syndrome"),
    ("Chronic Hepatitis B", "Hepatic encephalopathy"),
    ("Diabetes insipidus", "Nephrotic syndrome"),
    # Seven noun/adjective pairs the corpus writes are deliberately absent, each because the two
    # words name two different things rather than one illness twice.
    ("Chronic Obstructive Pulmonary Disease (COPD)", "Obstructed bowel"),
    ("Adverse drug reaction", "Reactive arthritis"),
    ("Adhesive capsulitis of the shoulder", "Intra-abdominal adhesions"),
    ("Congestive heart failure", "Nasal congestion"),
    ("Closed fracture of the tibia", "Anterior tibial tendon rupture"),
])
def test_two_illnesses_that_merely_look_alike_are_not_paired(one, other):
    """Six letters of "hypertension" and "hyperthyroidism" agree and the illnesses do not."""
    assert not same_condition(one, other)
