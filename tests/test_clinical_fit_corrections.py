"""Fitting a condition's story to the patient, and keeping a note's prose true to its own orders."""

import pytest

from data.encounter_clinical_library import PatientVariant, template_for, template_for_patient
from sampling.emr_encounter_builder import MENARCHE_AGE, MENOPAUSE_AGE, VisitPatient, applicable_negatives
from sampling.fix_note_content import (
    NoteContext, align_plan_orders, reconcile_exposure, resolve_pregnancy_branch, restate_background,
    restate_duration,
)
from sampling.fix_clinical_fit import restate_diagnosis
from sampling.fix_pregnancy_timeline import (
    DELIVERY_ENDS, GESTATION_BOUNDS_WEEKS, _anchors, _as_offset, _conceptions_that_ended,
    _gestation_at_ending, _narrated_weeks, _restate_gestation, _stated_gestations, _weeks_from,
    drop_unsupportable_pregnancies, redate_narrated_gestations, withdraw_unsafe_orders,
)

CHILD_FALL = "Fall from a height with a supracondylar humerus fracture and head injury"
YOUNG_ADULT_FALL = "Fall from a height with a femoral shaft fracture"
FRAGILITY_FALL = "Fall with hip fracture and head injury"


def visit(age: float, sex: str = "F") -> VisitPatient:
    return VisitPatient(first_name="Ama", sex=sex, age=age, weight_kg=60.0, height_cm=160.0,
                        consultation_type="Self", nationality="Ghana", background=())


def note_context(event: dict, age: float = 40.0, sex: str = "F") -> NoteContext:
    return NoteContext({"age": age, "sex": sex, "medical_conditions": ["Hypertension"]}, event)


# ---- choosing the template that fits the patient ------------------------------------------------


@pytest.mark.parametrize(("age", "expected"), [
    (0.5, CHILD_FALL), (12.9, CHILD_FALL), (13.0, YOUNG_ADULT_FALL),
    (49.9, YOUNG_ADULT_FALL), (50.0, FRAGILITY_FALL), (88.0, FRAGILITY_FALL),
])
def test_a_fall_breaks_what_that_age_breaks(age, expected):
    fitting = template_for_patient(template_for("Fall-related injury"), age, "M")
    assert fitting.severe_diagnosis == expected


@pytest.mark.parametrize(("age", "sex", "expected"), [
    (9.0, "M", "Daytime urinary incontinence with an overactive bladder and constipation"),
    (17.9, "F", "Daytime urinary incontinence with an overactive bladder and constipation"),
    (18.0, "M", "Urge urinary incontinence with bladder outlet obstruction"),
    (40.0, "F", "Stress urinary incontinence"),
])
def test_incontinence_is_diagnosed_by_who_is_leaking(age, sex, expected):
    fitting = template_for_patient(template_for("Urinary incontinence"), age, sex)
    assert fitting.diagnosis == expected


def test_pneumonia_at_every_age_is_that_age_s_pneumonia():
    pneumonia = template_for("Pneumonia")
    diagnoses = [template_for_patient(pneumonia, age, "F").diagnosis for age in (0.05, 6.0, 36.0, 82.0)]
    assert diagnoses == ["Pneumonia in a young infant (possible serious bacterial infection)",
                         "Pneumonia in a child", "Community-acquired pneumonia", "Community-acquired pneumonia"]


def test_cervical_cancer_after_menopause_does_not_bleed_between_periods():
    fitting = template_for_patient(template_for("Cervical cancer"), 68.0, "F")
    assert "between periods" not in fitting.history
    assert "periods stopped" in fitting.history


def test_a_variant_with_no_bound_fits_everyone():
    base = template_for("Pneumonia")
    assert PatientVariant(base).fits(0.0, "M")
    assert PatientVariant(base, max_age=1.0, sex="F").fits(0.5, "f")
    assert not PatientVariant(base, max_age=1.0, sex="F").fits(0.5, "M")


# ---- questions only some patients can be asked ---------------------------------------------------


NEGATIVES = "No diarrhoea, no urinary symptoms, no vaginal discharge or missed period"


@pytest.mark.parametrize(("age", "sex"), [(30.0, "M"), (8.0, "F"), (70.0, "F")])
def test_nobody_is_asked_about_a_period_they_cannot_have(age, sex):
    assert applicable_negatives(NEGATIVES, visit(age, sex)) == "No diarrhoea, no urinary symptoms"


@pytest.mark.parametrize("age", [MENARCHE_AGE, 30.0, MENOPAUSE_AGE - 0.1])
def test_a_woman_of_reproductive_age_is_asked(age):
    assert applicable_negatives(NEGATIVES, visit(age)) == NEGATIVES


def test_negatives_that_are_all_inapplicable_leave_nothing_behind():
    assert applicable_negatives("No vaginal discharge", visit(30.0, "M")) == ""


def test_no_negatives_stay_no_negatives():
    assert applicable_negatives("", visit(30.0, "M")) == ""


# ---- a plan line states its own order -------------------------------------------------------------


def test_a_plan_line_is_restated_from_the_order_it_came_from():
    event = {"metadata": {}, "medications": [{"drug_name": "azithromycin", "dosage": 750.0, "dosage_unit": "mg",
                                              "route": "oral", "frequency": "once only"}]}
    written = "2. azithromycin 750 mg oral every 24 hours, single dose."
    assert align_plan_orders(written, note_context(event)) == "2. azithromycin 750 mg oral once only, single dose."


def test_restating_keeps_the_author_s_spelling_and_register():
    event = {"metadata": {}, "medications": [{"drug_name": "insulin glargine", "dosage": 10.0, "dosage_unit": "units",
                                              "route": "subcutaneous", "frequency": "once daily"}]}
    written = "Continue Insulin glargine 10 units PO twice daily."
    assert align_plan_orders(written, note_context(event)) == "Continue Insulin glargine 10 units subcutaneous once daily."


def test_a_route_written_as_an_abbreviation_is_left_alone():
    event = {"metadata": {}, "medications": [{"drug_name": "amlodipine", "dosage": 5.0, "dosage_unit": "mg",
                                              "route": "oral", "frequency": "once daily"}]}
    written = "amlodipine 5 mg PO once daily"
    assert align_plan_orders(written, note_context(event)) == written


def test_a_line_with_no_order_behind_it_is_left_alone():
    written = "cephalexin 500 mg oral every 6 hours for 7 days."
    assert align_plan_orders(written, note_context({"metadata": {}, "medications": []})) == written


# ---- prose the record contradicts ----------------------------------------------------------------


def test_a_background_keeps_only_what_the_patient_has():
    text = "Cellulitis, mild presentation against a background of Alzheimer's disease, Hypertension."
    assert restate_background(text, note_context({"metadata": {}})) == \
        "Cellulitis, mild presentation against a background of Hypertension."


def test_a_background_of_nothing_true_is_dropped_whole():
    text = "Cellulitis, mild presentation on a background of Alzheimer's disease."
    assert restate_background(text, note_context({"metadata": {}})) == "Cellulitis, mild presentation."


def test_a_duration_states_its_time_reference_once():
    assert restate_duration("a fall at home since this morning ago.", note_context({"metadata": {}})) == \
        "a fall at home about 12 hours ago."


# ---- an exposure the patient could have had ------------------------------------------------------


SILICOSIS = "dry cough for 4 months after years of quarrying and stone crushing without a respirator."
LEAD = "tingling in the hands for 2 months, working in battery recycling."


def exposure_context(occupation: str) -> NoteContext:
    return NoteContext({"age": 40, "sex": "M", "occupation": occupation}, {"metadata": {}})


@pytest.mark.parametrize("occupation", ["Stone quarry worker", "Bricklayer / construction worker", "Day laborer"])
def test_dusty_work_keeps_the_exposure_as_written(occupation):
    assert reconcile_exposure(SILICOSIS, exposure_context(occupation)) == SILICOSIS


@pytest.mark.parametrize("occupation", ["Bank branch supervisor", "Pharmacist", "Retired civil servant"])
def test_silicosis_without_dusty_work_is_dated_to_earlier_working_life(occupation):
    assert reconcile_exposure(SILICOSIS, exposure_context(occupation)).endswith(
        "after years of quarrying and stone crushing in earlier working life, without a respirator.")


def test_lead_reaches_the_student_who_lives_beside_the_yard_not_the_one_who_works_there():
    assert reconcile_exposure(LEAD, exposure_context("University student")).endswith(
        "living beside an informal battery-recycling yard.")
    assert reconcile_exposure(LEAD, exposure_context("Battery recycling worker")) == LEAD


def test_environmental_lead_is_notified_to_public_health_not_to_an_employer():
    written = "Occupational lead exposure with symptoms. Remove from exposure, occupational health notification."
    assert reconcile_exposure(written, exposure_context("Retired bank executive")) == (
        "Environmental lead exposure with symptoms. Remove from exposure, public health notification.")


# ---- dating a pregnancy ---------------------------------------------------------------------------


def test_a_visit_outside_any_pregnancy_carries_no_gestation():
    conception, low, high = 300.0, *GESTATION_BOUNDS_WEEKS
    assert _weeks_from(conception, {"metadata": {"date_offset": "-301 days"}}) is None
    assert _weeks_from(conception, {"metadata": {"date_offset": "-1 days"}}) is None
    assert _weeks_from(conception, {"metadata": {"date_offset": f"-{conception - low * 7:.0f} days"}}) == low
    assert _weeks_from(conception, {"metadata": {"date_offset": f"-{conception - high * 7:.0f} days"}}) == high


@pytest.mark.parametrize(("days", "expected"), [(7, "-1 weeks"), (44, "-6 weeks"), (60, "-2 months"), (365, "-12 months")])
def test_a_date_offset_is_written_the_way_the_record_writes_it(days, expected):
    assert _as_offset(days) == expected


# ---- which visits ended a pregnancy, and when it began -------------------------------------------


def ending(diagnosis: str, offset: str, note: str = "") -> dict:
    return {"metadata": {"date_offset": offset, "diagnoses": [{"name": diagnosis, "icd10_code": "O00"}]},
            "note": {"note": {"subjective": note}}}


@pytest.mark.parametrize(("diagnosis", "ends"), [
    ("Eclampsia", True), ("Primary postpartum haemorrhage from uterine atony", True),
    ("Puerperal sepsis", True), ("Obstructed labour", True),
    ("Pre-eclampsia without severe features", False), ("Severe pre-eclampsia", False),
])
def test_pre_eclampsia_is_carried_on_rather_than_delivered_by(diagnosis, ends):
    assert bool(DELIVERY_ENDS.search(diagnosis)) is ends


@pytest.mark.parametrize(("diagnosis", "weeks"), [
    ("Ruptured tubal ectopic pregnancy", 8), ("Incomplete miscarriage with haemorrhage", 10),
    ("Eclampsia", 34), ("Primary postpartum haemorrhage from uterine atony", 40),
])
def test_an_ending_dates_the_pregnancy_by_how_it_ended(diagnosis, weeks):
    assert _gestation_at_ending(ending(diagnosis, "-3 months")) == weeks


def test_a_stated_gestation_outranks_the_kind_of_ending():
    assert _gestation_at_ending(ending("Eclampsia", "-3 months", "seizure at 28 weeks of pregnancy")) == 28


def test_one_delivery_recorded_twice_dates_one_conception():
    events = [ending("Eclampsia", "-3 months", "seizure at 34 weeks of pregnancy"),
              ending("Primary postpartum haemorrhage from uterine atony", "-3 months")]
    assert _conceptions_that_ended(events) == [90 + 34 * 7]


def test_a_miscarriage_and_a_later_delivery_are_two_pregnancies():
    events = [ending("Incomplete miscarriage with haemorrhage", "-24 months"),
              ending("Primary postpartum haemorrhage from uterine atony", "-3 months")]
    assert len(_conceptions_that_ended(events)) == 2


# ---- drugs that cannot continue once the pregnancy is known ---------------------------------------


def encounter_with(orders: list, plan: str) -> dict:
    return {"metadata": {}, "medications": orders, "note": {"note": {"plan": plan}}}


def test_a_statin_is_stopped_and_not_replaced():
    event = encounter_with([{"drug_name": "metformin", "dosage": 1000.0, "dosage_unit": "mg",
                             "route": "oral", "frequency": "twice daily"},
                            {"drug_name": "atorvastatin", "dosage": 40.0, "dosage_unit": "mg",
                             "route": "oral", "frequency": "once daily"}],
                           "2. atorvastatin 40 mg oral once daily, long-term.")
    assert withdraw_unsafe_orders(event) == 1
    assert [order["drug_name"] for order in event["medications"]] == ["metformin"]
    assert event["note"]["note"]["plan"] == (
        "2. atorvastatin stopped on confirming the pregnancy, to be restarted after delivery.")


def test_an_ace_inhibitor_is_replaced_by_methyldopa():
    event = encounter_with([{"drug_name": "lisinopril", "dosage": 10.0, "dosage_unit": "mg",
                             "route": "oral", "frequency": "once daily"}],
                           "1. lisinopril 10 mg oral once daily, long-term.")
    assert withdraw_unsafe_orders(event) == 1
    assert [order["drug_name"] for order in event["medications"]] == ["methyldopa"]
    assert "methyldopa 250 mg oral three times daily in its place" in event["note"]["note"]["plan"]


def test_an_encounter_with_nothing_to_stop_is_left_alone():
    event = encounter_with([{"drug_name": "paracetamol", "dosage": 1000.0, "dosage_unit": "mg",
                             "route": "oral", "frequency": "four times daily"}], "1. paracetamol.")
    assert withdraw_unsafe_orders(event) == 0
    assert [order["drug_name"] for order in event["medications"]] == ["paracetamol"]


# ---- a course of dated doses is not a daily order -------------------------------------------------


def test_a_dated_course_states_its_days_rather_than_an_interval():
    event = {"metadata": {}, "medications": [{"drug_name": "rabies vaccine", "dosage": 1.0, "dosage_unit": "mL",
                                              "route": "intramuscular", "frequency": "on scheduled days",
                                              "duration": "days 0, 3, 7 and 14"}]}
    written = "2. rabies vaccine 1 mL intramuscular every 24 hours, days 0, 3, 7 and 2."
    assert align_plan_orders(written, note_context(event)) == (
        "2. rabies vaccine 1 mL intramuscular on scheduled days, days 0, 3, 7 and 14.")


def test_a_teratogenic_dose_is_only_capped_where_a_pregnancy_is_recorded():
    from sampling.fix_prescription_errors import _cap_retinol_in_pregnancy
    from collections import Counter

    order = {"drug_name": "vitamin A (retinol)", "dosage": 200000.0, "dosage_unit": "IU",
             "route": "oral", "frequency": "on scheduled days", "duration": "days 1, 2 and 14"}
    not_pregnant = {"metadata": {"diagnoses": [{"name": "Vitamin A deficiency with night blindness"}]}}
    assert _cap_retinol_in_pregnancy(dict(order), not_pregnant, Counter()) is False

    pregnant = {"metadata": {"diagnoses": [{"name": "Vitamin A deficiency with night blindness"},
                                           {"name": "Pregnant state, incidental (13 weeks' gestation)"}]}}
    capped = dict(order)
    assert _cap_retinol_in_pregnancy(capped, pregnant, Counter()) is True
    assert (capped["dosage"], capped["frequency"]) == (10000.0, "once daily")


def test_a_conditional_is_only_resolved_where_a_pregnancy_is_recorded():
    written = ("No eye pain, not pregnant. Vitamin A 200,000 IU on days 1, 2 and 14 "
               "(lower daily dosing if pregnant), dietary counselling.")
    context = NoteContext({"age": 35, "sex": "F", "medical_conditions": []},
                          {"metadata": {"diagnoses": [{"name": "Pregnant state, incidental (13 weeks' gestation)"}]}})
    resolved = resolve_pregnancy_branch(written, context)
    assert "not pregnant" not in resolved
    assert "Vitamin A 10,000 IU daily for 14 days, the lower dosing used in pregnancy" in resolved

    unchanged = NoteContext({"age": 35, "sex": "F", "medical_conditions": []},
                            {"metadata": {"diagnoses": [{"name": "Vitamin A deficiency with night blindness"}]}})
    assert resolve_pregnancy_branch(written, unchanged) == written


# ---- symptoms a body cannot produce ---------------------------------------------------------------


def male_context() -> NoteContext:
    return NoteContext({"age": 29, "sex": "M", "medical_conditions": []}, {"metadata": {}})


def test_a_female_only_symptom_is_struck_from_a_man_s_own_watch_list():
    from sampling.fix_note_content import strike_impossible_symptoms

    written = "Return if: testicular swelling, scrotal pain, abnormal vaginal bleeding, fever."
    assert strike_impossible_symptoms(written, male_context()) == \
        "Return if: testicular swelling, scrotal pain, fever."


def test_a_sentence_about_the_partner_keeps_everything_it_says():
    """A man's infertility work-up properly investigates her too."""
    from sampling.fix_note_content import strike_impossible_symptoms

    written = "Female partner investigation - transvaginal pelvic ultrasound and progesterone."
    assert strike_impossible_symptoms(written, male_context()) == written


def test_a_cervical_spine_is_not_a_cervix():
    from sampling.fix_note_content import strike_impossible_symptoms

    written = "Cervical spine tenderness with reduced neck rotation."
    assert strike_impossible_symptoms(written, male_context()) == written


def test_the_note_s_own_layout_survives():
    """Rebuilding the whole field would reflow every numbered plan in the corpus."""
    from sampling.fix_note_content import strike_impossible_symptoms

    written = "1. Analgesia.\nReturn if: scrotal pain, vaginal bleeding.\n3. Review in 6 weeks."
    corrected = strike_impossible_symptoms(written, male_context())
    assert corrected.count("\n") == written.count("\n") and "vaginal" not in corrected


def test_a_womans_note_is_left_alone():
    from sampling.fix_note_content import strike_impossible_symptoms

    written = "Return if: heavy vaginal bleeding, fever."
    assert strike_impossible_symptoms(written, note_context({"metadata": {}})) == written


# ---- gestations on the wrong visit ----------------------------------------------------------------


def postpartum_event(text: str) -> dict:
    return {"metadata": {"date_offset": "-13 months", "diagnoses": [{"name": "Breast engorgement in lactation"}]},
            "note": {"note": {"subjective": text}}}


def test_a_breastfeeding_mother_is_not_also_ten_weeks_pregnant():
    from sampling.fix_pregnancy_timeline import strip_gestation_from_postpartum_visits

    event = postpartum_event("A 33-year-old pregnant woman (10 weeks gestation) reports hard breasts.")
    assert strip_gestation_from_postpartum_visits([event]) == 1
    assert "10 weeks" not in event["note"]["note"]["subjective"]


def test_the_visit_that_ends_a_pregnancy_keeps_its_gestation():
    """A miscarriage at nine weeks is the record of that pregnancy, not a contradiction of it."""
    from sampling.fix_pregnancy_timeline import strip_gestation_from_postpartum_visits

    event = {"metadata": {"date_offset": "-10 months",
                          "diagnoses": [{"name": "Incomplete miscarriage with haemorrhage"}]},
             "note": {"note": {"subjective": "Spotting at 9 weeks of pregnancy."}}}
    assert strip_gestation_from_postpartum_visits([event]) == 0


def test_a_teratogen_is_stopped_wherever_the_note_records_a_pregnancy():
    """The pregnancy can be in the prose while the coded diagnosis says only diabetes."""
    from sampling.fix_pregnancy_timeline import stop_teratogens_in_pregnancy

    event = {"metadata": {"date_offset": "-2 years", "diagnoses": [{"name": "Type 2 diabetes mellitus",
                                                                   "icd10_code": "E11.9"}]},
             "note": {"note": {"assessment": "Current pregnancy, early gestation, no complications."}},
             "medications": [{"drug_name": "atorvastatin", "dosage": 40.0, "dosage_unit": "mg",
                              "route": "oral", "frequency": "once daily", "duration": "long-term"}]}
    assert stop_teratogens_in_pregnancy([event]) == 1
    assert [order["drug_name"] for order in event["medications"]] == []


# ---- pregnancies the record could not have held ----------------------------------------------------


def obstetric(index: int, offset: str, diagnosis: str, note: str = "") -> dict:
    """One encounter recording an obstetric event."""
    return {"metadata": {"mrn_no": "PT000449", "event_index": index, "date_offset": offset,
                         "linked_condition": diagnosis, "diagnoses": [{"name": diagnosis}]},
            "note": {"note": {"subjective": note}}}


def conversation(links: list, turns: int = 40, position: int = 1) -> dict:
    """One chat segment citing those encounters."""
    return {"segment_id": f"SEG-{position:02d}", "estimated_turns": turns,
            "linked_emr_event_indices": list(links), "when": {"segment_position": position}}


def seeded(*segments: dict) -> dict:
    """A seed holding one session of those segments."""
    return {"sessions": [{"session_id": "S-001", "total_turns": sum(s["estimated_turns"] for s in segments),
                          "segments": list(segments)}]}


def test_a_conception_four_weeks_after_a_delivery_is_not_a_history():
    patient = {"mrn_no": "PT000449", "expected_event_timeline": [{"event_index": 9}, {"event_index": 10}]}
    events = [obstetric(9, "-10 months", "Incomplete miscarriage with haemorrhage",
                        "She is about 9 weeks' pregnant."),
              obstetric(10, "-13 months", "Primary postpartum haemorrhage from uterine atony")]
    assert drop_unsupportable_pregnancies(patient, events, None) == 1
    assert [event["metadata"]["event_index"] for event in events] == [10]
    assert patient["expected_event_timeline"] == [{"event_index": 10}]
    assert patient["expected_num_encounters"] == 1


def test_two_pregnancies_a_year_apart_are_both_kept():
    patient = {"mrn_no": "PT000366", "expected_event_timeline": []}
    events = [obstetric(2, "-14 months", "Puerperal sepsis with septic shock"),
              obstetric(4, "-10 months", "Ruptured tubal ectopic pregnancy")]
    assert drop_unsupportable_pregnancies(patient, events, None) == 0


def test_one_delivery_recorded_twice_is_one_pregnancy():
    """An eclamptic delivery and the haemorrhage that follows it are the same ending."""
    patient = {"mrn_no": "PT000048", "expected_event_timeline": []}
    events = [obstetric(8, "-2.6 years", "Eclampsia"), obstetric(9, "-2.6 years", "Obstructed labour")]
    assert drop_unsupportable_pregnancies(patient, events, None) == 0


def test_a_segment_whose_only_subject_was_the_dropped_visit_goes_with_it():
    patient = {"mrn_no": "PT000449", "expected_event_timeline": []}
    events = [obstetric(9, "-10 months", "Incomplete miscarriage with haemorrhage", "About 9 weeks' pregnant."),
              obstetric(10, "-13 months", "Primary postpartum haemorrhage from uterine atony")]
    seed = seeded(conversation([9], turns=8, position=1), conversation([10], turns=44, position=2))
    drop_unsupportable_pregnancies(patient, events, seed)
    session = seed["sessions"][0]
    assert [segment["segment_id"] for segment in session["segments"]] == ["SEG-02"]
    assert session["segments"][0]["when"]["segment_position"] == 1
    assert session["total_turns"] == 44


def test_a_segment_that_cited_the_visit_alongside_another_keeps_the_other():
    patient = {"mrn_no": "PT000449", "expected_event_timeline": []}
    events = [obstetric(9, "-10 months", "Incomplete miscarriage with haemorrhage", "About 9 weeks' pregnant."),
              obstetric(10, "-13 months", "Primary postpartum haemorrhage from uterine atony")]
    seed = seeded(conversation([9, 10], turns=44))
    drop_unsupportable_pregnancies(patient, events, seed)
    assert seed["sessions"][0]["segments"][0]["linked_emr_event_indices"] == [10]


def test_a_session_left_too_short_to_be_a_conversation_goes_entirely():
    patient = {"mrn_no": "PT000449", "expected_event_timeline": []}
    events = [obstetric(9, "-10 months", "Incomplete miscarriage with haemorrhage", "About 9 weeks' pregnant."),
              obstetric(10, "-13 months", "Primary postpartum haemorrhage from uterine atony")]
    seed = seeded(conversation([9], turns=30, position=1), conversation([10], turns=8, position=2))
    drop_unsupportable_pregnancies(patient, events, seed)
    assert seed["sessions"] == []


def test_a_patient_holding_no_conversations_is_no_trouble():
    patient = {"mrn_no": "PT000449", "expected_event_timeline": []}
    events = [obstetric(9, "-10 months", "Incomplete miscarriage with haemorrhage", "About 9 weeks' pregnant."),
              obstetric(10, "-13 months", "Primary postpartum haemorrhage from uterine atony")]
    assert drop_unsupportable_pregnancies(patient, events, {}) == 1


# ---- a gestation recalled from an earlier visit ----------------------------------------------------


def stating(text: str) -> dict:
    """An encounter whose note states that."""
    return {"metadata": {"mrn_no": "PT000449", "event_index": 2, "date_offset": "-1.2 years", "diagnoses": []},
            "note": {"note": {"subjective": text}}}


def test_a_gestation_recalled_from_an_earlier_visit_is_not_todays():
    event = stating("Her diabetes was reviewed at 10 weeks' gestation. She is now 33 weeks pregnant.")
    assert _narrated_weeks(event) == 33


def test_a_single_stated_gestation_is_todays():
    assert _narrated_weeks(stating("She is 33 weeks pregnant.")) == 33


def test_a_note_stating_no_gestation_states_none():
    assert _narrated_weeks(stating("She reports three days of cough.")) is None


def test_restating_a_gestation_leaves_the_recalled_figure_alone():
    text = "Her diabetes was reviewed at 10 weeks' gestation. She is now 22 weeks pregnant."
    assert _restate_gestation(text, 33) == (
        "Her diabetes was reviewed at 10 weeks' gestation. She is now 33 weeks pregnant.")


def test_restating_a_gestation_keeps_the_layout_it_found():
    text = "1. She is 22 weeks pregnant.\n2. Booked for antenatal care."
    assert _restate_gestation(text, 33) == "1. She is 33 weeks pregnant.\n2. Booked for antenatal care."


def test_a_delivery_dates_the_record_before_a_note_that_disagrees_with_it():
    """Endings come first, so a stated gestation cannot outvote the delivery it contradicts."""
    events = [obstetric(10, "-13 months", "Primary postpartum haemorrhage from uterine atony"),
              stating("She is 22 weeks pregnant.")]
    assert _anchors(events)[0] == pytest.approx(390 + 280, abs=2)


# ---- a note that states two gestations -------------------------------------------------------------


def dated_note(offset: str, index: int, text: str) -> dict:
    """An encounter whose subjective says that."""
    return {"metadata": {"mrn_no": "PT000353", "event_index": index, "date_offset": offset, "diagnoses": []},
            "note": {"note": {"subjective": text}}}


def test_a_note_stating_two_gestations_has_both_read():
    event = dated_note("-3 weeks", 12, "At 37 weeks gestation. Pregnant state, incidental, 23 weeks' gestation.")
    assert _stated_gestations(event) == [37, 23]


def test_a_recalled_gestation_is_not_one_of_them():
    event = dated_note("-3 weeks", 12, "Reviewed at 10 weeks' gestation last visit. She is 23 weeks pregnant.")
    assert _stated_gestations(event) == [23]


def test_both_figures_are_brought_onto_the_pregnancy_the_record_dates():
    """Reading only the first left the contradiction in place, because the first one was right."""
    events = [dated_note("-1 month", 11, "She is 22 weeks pregnant."),
              dated_note("-3 weeks", 12, "A 26-year-old at 37 weeks gestation. Incidental, 23 weeks' gestation.")]
    assert redate_narrated_gestations(events) == 1
    assert _stated_gestations(events[1]) == [23, 23]


def test_a_figure_a_few_days_out_is_how_dates_are_written():
    """Rewriting it would only chase the rounding from one pass to the next."""
    events = [dated_note("-30 days", 11, "She is 22 weeks pregnant."),
              dated_note("-28 days", 12, "She is 22 weeks pregnant.")]
    assert redate_narrated_gestations(events) == 0


def test_redating_twice_changes_nothing_more():
    events = [dated_note("-1 month", 11, "She is 22 weeks pregnant."),
              dated_note("-3 weeks", 12, "At 37 weeks gestation.")]
    redate_narrated_gestations(events)
    assert redate_narrated_gestations(events) == 0


def test_a_lone_figure_with_nothing_to_check_it_against_is_left_alone():
    events = [dated_note("-3 weeks", 12, "She is 37 weeks pregnant.")]
    assert redate_narrated_gestations(events) == 0


# ---- a summary that names a different diagnosis -----------------------------------------------------


def reviewed(diagnosis: str, summarised: str) -> tuple:
    """A patient and an encounter whose plan summary names `summarised` and whose record names `diagnosis`."""
    event = {"metadata": {"mrn_no": "PT000001", "event_index": 4, "date_offset": "-45 days",
                          "linked_condition": "Hypertension", "diagnoses": [{"name": diagnosis}]},
             "note": {"note": {"subjective": "Attends for review."}}}
    patient = {"mrn_no": "PT000001", "age": 60, "sex": "F", "expected_event_timeline": [
        {"event_index": 4, "encounter_summary": f"Seen in clinic. Diagnosed with {summarised}; treatment continued."}]}
    return patient, event


def test_a_summary_naming_another_diagnosis_is_brought_onto_the_record():
    patient, event = reviewed("Essential (primary) hypertension", "Hypertension")
    assert restate_diagnosis(patient, event) is True
    assert "Diagnosed with Essential (primary) hypertension;" in \
        patient["expected_event_timeline"][0]["encounter_summary"]


def test_the_rest_of_the_summary_survives():
    patient, event = reviewed("Essential (primary) hypertension", "Hypertension")
    restate_diagnosis(patient, event)
    summary = patient["expected_event_timeline"][0]["encounter_summary"]
    assert summary.startswith("Seen in clinic.") and summary.endswith("treatment continued.")


def test_a_summary_that_already_agrees_is_left_alone():
    patient, event = reviewed("Hypertension", "Hypertension")
    assert restate_diagnosis(patient, event) is False


def test_a_diagnosis_name_containing_a_backslash_group_is_written_literally():
    """A naive substitution would read `\\1` in the replacement as a capture group."""
    patient, event = reviewed(r"Hypertension \1 stage 2", "Hypertension")
    restate_diagnosis(patient, event)
    assert r"Diagnosed with Hypertension \1 stage 2;" in \
        patient["expected_event_timeline"][0]["encounter_summary"]


def test_a_visit_with_no_plan_item_is_no_trouble():
    patient, event = reviewed("Essential (primary) hypertension", "Hypertension")
    patient["expected_event_timeline"] = []
    assert restate_diagnosis(patient, event) is False


def test_restating_twice_changes_nothing_more():
    patient, event = reviewed("Essential (primary) hypertension", "Hypertension")
    restate_diagnosis(patient, event)
    assert restate_diagnosis(patient, event) is False
