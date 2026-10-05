"""The viewer checks that hold a diagnosis to the figures beside it."""

import semantic_checks as checks


def metric(name: str, written: str, unit: str = "") -> dict:
    return {"name": name, "observed_value": written, "unit": unit}


def panel(*metrics, name: str = "Full Blood Count", day: int | None = 1) -> dict:
    return {"panel_name": name, "day": day, "metrics": list(metrics)}


def encounter(*panels, diagnoses: tuple = (), days: float = -200.0, index: int = 1) -> checks.Encounter:
    return checks.Encounter(
        node=f"X{index}", index=index, days=days, age=44.0, setting="Emergency Department",
        acuity="Acute", severity="Severe", condition="", diagnoses=diagnoses, codes=(),
        note="", medications=(), weight_kg=None, author="", specialty="",
        label=f"X{index}", labs=tuple(panels))


def record(*encounters: checks.Encounter) -> checks.PatientRecord:
    return checks.PatientRecord(
        mrn="PT1", age=44.0, sex="M", nationality="", address="", household="",
        consultation="", conditions=(), encounters=tuple(encounters), segments=(),
        session_days=(), summaries=())


def findings(check, *encounters: checks.Encounter) -> list:
    return list(check(record(*encounters), checks.CohortContext()))


# ---- a coded bleed presenting with a normal haemoglobin -------------------------------------------

A_BLEED = ("Bleeding peptic ulcer",)


def test_a_bleed_presenting_with_a_normal_haemoglobin_is_flagged():
    found = findings(checks.check_presenting_count_against_diagnosis,
                     encounter(panel(metric("Hemoglobin", "13.1 g/dL")), diagnoses=A_BLEED))
    assert len(found) == 1


def test_a_bleed_presenting_anaemic_is_left_alone():
    assert not findings(checks.check_presenting_count_against_diagnosis,
                        encounter(panel(metric("Hemoglobin", "7.6 g/dL")), diagnoses=A_BLEED))


def test_a_bleed_coded_without_haemorrhage_is_not_a_bleed():
    """ICD-10 codes peptic ulcer both ways, and the negated form is the commoner one."""
    assert not findings(
        checks.check_presenting_count_against_diagnosis,
        encounter(panel(metric("Hemoglobin", "13.1 g/dL")),
                  diagnoses=("Chronic peptic ulcer disease, without hemorrhage or perforation",)))


def test_a_bleed_inside_the_skull_keeps_its_normal_haemoglobin():
    """The cranium is a closed space: that bleed kills without touching the haemoglobin."""
    assert not findings(checks.check_presenting_count_against_diagnosis,
                        encounter(panel(metric("Hemoglobin", "13.1 g/dL")),
                                  diagnoses=("Subarachnoid haemorrhage",)))


def test_only_the_first_draw_on_arrival_is_held_to_it():
    """A count rechecked after a transfusion the same day is not what the patient arrived with."""
    assert not findings(
        checks.check_presenting_count_against_diagnosis,
        encounter(panel(metric("Hemoglobin", "10.0 g/dL")),
                  panel(metric("Hemoglobin", "11.4 g/dL")), diagnoses=A_BLEED))


def test_a_draw_from_a_later_day_says_nothing_about_arrival():
    assert not findings(checks.check_presenting_count_against_diagnosis,
                        encounter(panel(metric("Hemoglobin", "13.1 g/dL"), day=3),
                                  diagnoses=A_BLEED))


def test_a_haemoglobin_written_per_litre_is_read_in_grams_per_decilitre():
    assert not findings(checks.check_presenting_count_against_diagnosis,
                        encounter(panel(metric("Hemoglobin", "76 g/L")), diagnoses=A_BLEED))


# ---- a coded sepsis presenting with a normal white count -----------------------------------------

A_SEPSIS = ("Sepsis without an identified source",)


def test_a_sepsis_presenting_with_a_normal_white_count_is_flagged():
    found = findings(checks.check_presenting_count_against_diagnosis,
                     encounter(panel(metric("White Blood Cell Count", "8.9 x10^9/L")),
                               diagnoses=A_SEPSIS))
    assert len(found) == 1


def test_a_sepsis_presenting_with_a_leucocytosis_is_left_alone():
    assert not findings(checks.check_presenting_count_against_diagnosis,
                        encounter(panel(metric("White Blood Cell Count", "18.6 x10^9/L")),
                                  diagnoses=A_SEPSIS))


def test_a_leucopenic_sepsis_is_reporting_a_finding_not_an_error():
    """Severe sepsis genuinely consumes the white cells."""
    assert not findings(checks.check_presenting_count_against_diagnosis,
                        encounter(panel(metric("White Blood Cell Count", "2.8 x10^9/L")),
                                  diagnoses=A_SEPSIS))


def test_a_white_count_from_another_fluid_is_not_the_blood_count():
    """A cerebrospinal count of 8 is a microscopy finding and says nothing about the blood."""
    assert not findings(
        checks.check_presenting_count_against_diagnosis,
        encounter(panel(metric("White Blood Cell Count", "23.8 x10^9/L")),
                  panel(metric("White cells", "8 cells/uL"), name="CSF Microscopy"),
                  diagnoses=A_SEPSIS))


def test_a_microscopy_count_inside_an_unnamed_panel_is_skipped_by_its_unit():
    assert not findings(
        checks.check_presenting_count_against_diagnosis,
        encounter(panel(metric("White cells", "8 cells/uL"),
                        metric("White Blood Cell Count", "23.8 x10^9/L")), diagnoses=A_SEPSIS))


def test_a_count_written_per_microlitre_is_read_in_cells_times_ten_to_the_nine():
    assert not findings(checks.check_presenting_count_against_diagnosis,
                        encounter(panel(metric("White Blood Cell Count", "18,600 /uL")),
                                  diagnoses=A_SEPSIS))


# ---- a kidney reading better than its coded stage ------------------------------------------------


def staged(stage: int, days: float = -600.0) -> checks.Encounter:
    return encounter(diagnoses=(f"Chronic kidney disease stage {stage}",), days=days, index=1)


def rated(rate: str, days: float) -> checks.Encounter:
    return encounter(panel(metric("Estimated Glomerular Filtration Rate", rate),
                           name="Electrolytes and Renal Function"), days=days, index=2)


def test_a_rate_better_than_the_stage_allows_is_flagged():
    found = findings(checks.check_kidney_against_its_stage, staged(4), rated("105", -300.0))
    assert len(found) == 1


def test_a_rate_the_stage_allows_is_left_alone():
    assert not findings(checks.check_kidney_against_its_stage, staged(4), rated("26", -300.0))


def test_a_dip_before_the_staging_visit_is_left_alone():
    """An acute injury on top of chronic disease really does fall and recover."""
    assert not findings(checks.check_kidney_against_its_stage, staged(4), rated("110", -900.0))


def test_a_transplanted_record_is_left_alone():
    """A transplant is the one thing that does bring a kidney back."""
    transplant = encounter(diagnoses=("Functioning renal transplant",), days=-400.0, index=3)
    assert not findings(checks.check_kidney_against_its_stage, staged(4), transplant,
                        rated("105", -300.0))


def test_a_record_coding_no_stage_commits_to_nothing():
    assert not findings(checks.check_kidney_against_its_stage,
                        encounter(diagnoses=("Hypertension",), days=-600.0), rated("105", -300.0))


def test_the_worst_stage_the_record_codes_is_the_one_applied():
    assert findings(checks.check_kidney_against_its_stage, staged(3, -900.0), staged(5, -600.0),
                    rated("40", -300.0))


def test_stage_three_allows_what_stage_four_does_not():
    assert not findings(checks.check_kidney_against_its_stage, staged(3), rated("40", -300.0))


# ---- a filtration rate no analyser reports -------------------------------------------------------


def test_a_rate_above_what_a_report_states_is_flagged():
    found = findings(checks.check_filtration_rate_reported, rated("10906", -300.0))
    assert len(found) == 1


def test_a_rate_a_report_could_state_is_left_alone():
    assert not findings(checks.check_filtration_rate_reported, rated("95", -300.0))


def test_a_visit_reporting_no_rate_has_nothing_to_check():
    assert not findings(checks.check_filtration_rate_reported,
                        encounter(panel(metric("Creatinine", "96 umol/L"))))


# ---- an illness recorded as though the patient had never had it -----------------------------------

TB = ("Bacteriologically confirmed drug-susceptible pulmonary tuberculosis",)
DENIES_IT = "She denies any previous treatment for tuberculosis. Start the intensive phase today."
LOOKS_BACK = "She completed a full course of tuberculosis treatment two years ago and is back now."
SAYS_NOTHING = "Sputum GeneXpert is positive. Start the four-drug regimen."


def visit(note: str, days: float, index: int, diagnoses: tuple = TB) -> checks.Encounter:
    standing = encounter(diagnoses=diagnoses, days=days, index=index)
    return checks.Encounter(**{**standing.__dict__, "note": note})


def repeats(*encounters: checks.Encounter) -> list:
    return findings(checks.check_repeated_first_episode, *encounters)


def test_a_second_course_denying_the_first_is_flagged():
    assert len(repeats(visit(DENIES_IT, -900.0, 1), visit(DENIES_IT, -300.0, 2))) == 1


def test_a_second_episode_silent_about_the_first_is_flagged():
    assert len(repeats(visit(SAYS_NOTHING, -900.0, 1), visit(SAYS_NOTHING, -300.0, 2))) == 1


def test_a_second_episode_that_looks_back_is_left_alone():
    assert not repeats(visit(SAYS_NOTHING, -900.0, 1), visit(LOOKS_BACK, -300.0, 2))


def test_the_first_episode_is_never_flagged():
    assert not repeats(visit(DENIES_IT, -900.0, 1))


def test_the_oldest_visit_is_the_one_left_alone_whatever_order_they_arrive_in():
    found = repeats(visit(SAYS_NOTHING, -300.0, 2), visit(SAYS_NOTHING, -900.0, 1))
    assert len(found) == 1 and "X2" in found[0].message


def test_a_third_silent_episode_counts_the_two_before_it():
    found = repeats(visit(SAYS_NOTHING, -900.0, 1), visit(SAYS_NOTHING, -600.0, 2),
                    visit(SAYS_NOTHING, -300.0, 3))
    assert len(found) == 2 and "2 earlier episodes" in found[-1].message


def test_a_different_illness_is_not_a_second_episode():
    assert not repeats(visit(SAYS_NOTHING, -900.0, 1),
                       visit(SAYS_NOTHING, -300.0, 2, diagnoses=("Severe malaria",)))


def test_a_second_dog_bite_silent_about_the_first_is_flagged():
    bite = ("Category III dog bite requiring rabies post-exposure prophylaxis",)
    assert len(repeats(visit("Bitten yesterday. Give immunoglobulin.", -56.0, 1, diagnoses=bite),
                       visit("Bitten yesterday. Give immunoglobulin.", -42.0, 2, diagnoses=bite))) == 1


# ---- a note quoting an observation the record contradicts -------------------------------------------

A_VITALS_LINE = "BP 90/57 mmHg, PR {pr} bpm, Temp {temp} °C, RR 26/min, SpO2 97% on room air."
A_CHILD_S_VITALS = {"BP": "90/57", "PR": 110, "Temp_celsius": 37.2, "RR": 26,
                    "oxygen_saturation_pct": 97}


def observed(note: str, vitals: dict | None = None, section: str = "objective") -> checks.Encounter:
    standing = encounter(diagnoses=("Persistent vomiting under evaluation",))
    return checks.Encounter(**{**standing.__dict__, "note": note, "sections": {section: note},
                               "vitals": dict(A_CHILD_S_VITALS if vitals is None else vitals)})


def contradictions(*encounters: checks.Encounter) -> list:
    return findings(checks.check_note_against_its_observations, *encounters)


def test_a_note_quoting_a_pulse_nobody_took_is_flagged():
    found = contradictions(observed(A_VITALS_LINE.format(pr=35, temp=37.2)))
    assert len(found) == 1 and "110" in found[0].message


def test_a_note_quoting_the_record_is_left_alone():
    assert not contradictions(observed(A_VITALS_LINE.format(pr=110, temp=37.2)))


def test_a_second_reading_during_the_visit_is_left_alone():
    note = A_VITALS_LINE.format(pr=110, temp=37.2) + " Pulse 148 bpm after the fluid bolus."
    assert not contradictions(observed(note))


def test_a_fetal_heart_rate_is_not_the_patient_s_pulse():
    note = A_VITALS_LINE.format(pr=110, temp=37.2) + " Fetal heart rate 148 bpm, reassuring."
    assert not contradictions(observed(note))


def test_a_temperature_a_tenth_out_is_flagged():
    assert len(contradictions(observed(A_VITALS_LINE.format(pr=110, temp=37.6)))) == 1


def test_an_observation_the_note_never_quotes_is_not_flagged():
    assert not contradictions(observed("Child alert, mildly dry mucous membranes."))


def test_a_ward_round_charting_a_falling_pulse_is_not_flagged():
    """Daily notes chart an admission; a pulse of 96 against 112 on arrival is the patient improving."""
    note = "Day 3 ward round: PR 96 bpm, afebrile, mobilising."
    assert not contradictions(observed(note, section="daily_notes"))


def test_an_observation_the_record_does_not_hold_is_not_flagged():
    note = A_VITALS_LINE.format(pr=35, temp=37.2)
    assert not contradictions(observed(note, vitals={**A_CHILD_S_VITALS, "PR": None}))


def test_a_differential_in_the_plan_s_label_is_not_a_diagnosis():
    """A plan headed "acute gastroenteritis/cholera" names a differential, not a recorded episode."""
    watery = ("Hypovolaemic shock from severe dehydration due to acute watery diarrhoea",)
    first, second = visit(SAYS_NOTHING, -270.0, 1, watery), visit(SAYS_NOTHING, -240.0, 2, watery)
    labelled = [checks.Encounter(**{**e.__dict__, "condition": "Acute gastroenteritis/cholera"})
                for e in (first, second)]
    assert not repeats(*labelled)


def test_a_ward_note_s_assessment_speaks_of_the_day_the_patient_left():
    """A ward note has an `assessment` too; its figures are not the arrival reading."""
    ward = checks.Encounter(**{**observed("").__dict__, "sections": {
        "daily_notes": "Day 1 - admitted.",
        "observations": "Admission vitals: BP 90/57 mmHg, PR 110 bpm.",
        "assessment": "Vitals have stabilised (PR 78 bpm, BP 138/84 mmHg)."}})
    assert not contradictions(ward)
