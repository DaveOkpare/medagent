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
