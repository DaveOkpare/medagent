"""Building complete, schema-valid encounters whose setting, author, weight and text fit the patient and severity."""

import pytest

from data.condition_profiles import ConditionKind
from data.encounter_clinical_library import template_for
from sampling.emr_encounter_builder import (
    ClinicianRoster,
    EncounterBuilder,
    PatientRecord,
    build_encounter,
    care_setting_for,
    clinician_request,
    comorbid_diagnoses,
    visit_patient,
    duration_phrase,
)
from schema.EMR import CareSetting, EMRTimelineEvent, EncounterPlanItem

CLINICIANS = {
    "Emergency Medicine": {"name": "Dr. Amina Bello", "sex": "F", "specialty": "Emergency Medicine", "facility_tier": "District/General Hospital"},
    "Family Medicine": {"name": "Dr. Chidi Eze", "sex": "M", "specialty": "Family Medicine"},
    "General Clinical Officer": {"name": "Musa Danladi", "sex": "M", "specialty": "General Clinical Officer"},
    "Psychiatry": {"name": "Dr. Ngozi Obi", "sex": "F", "specialty": "Psychiatry"},
    "General Surgery": {"name": "Dr. Tunde Ade", "sex": "M", "specialty": "General Surgery", "facility_tier": "Tertiary/Teaching Hospital"},
}


def _genuine_event(specialty, index):
    return {"metadata": {"event_index": index, "date_offset": "-1 year", "setting": "Outpatient Clinic", "linked_condition": "Hypertension"},
            "vitals": {"weight_kg": 70.0}, "note": {"author_role": CLINICIANS[specialty], "note": {"subjective": "Seen in clinic."}}}


@pytest.fixture(scope="module")
def roster():
    events = [_genuine_event(specialty, index) for index, specialty in enumerate(CLINICIANS, start=1)]
    return ClinicianRoster({"PT1": events}, {"PT1": "Nigerian"})


def _patient(age=45.0, consultation="Patient querying for self", conditions=("Hypertension",)):
    return {"mrn_no": "PT1", "name": "Ada Okafor", "sex": "F", "age": age, "weight_kg": 70.0, "height_cm": 165.0,
            "consultation_type": consultation, "nationality": "Nigerian", "medical_conditions": list(conditions)}


def _child():
    return {**_patient(age=4.0, consultation="Mother / Father querying for her child", conditions=()), "weight_kg": 16.0, "height_cm": 102.0}


def _build(roster, condition, severity, patient=None, diagnoses=()):
    metadata = {"event_index": 2, "date_offset": "-3 months", "severity": severity, "linked_condition": condition,
                "diagnoses": list(diagnoses)}
    event = build_encounter(metadata, PatientRecord(patient or _patient(), ()), roster)
    plan_item = event.pop("_plan_item")
    return event, plan_item


@pytest.mark.parametrize("severity", ["Mild", "Moderate", "Severe", "Life Threatening"])
def test_built_encounters_validate_against_the_emr_schema(roster, severity):
    event, plan_item = _build(roster, "Community-Acquired Pneumonia", severity)
    EMRTimelineEvent.model_validate(event)
    EncounterPlanItem.model_validate(plan_item)


@pytest.mark.parametrize("severity, setting", [
    ("Mild", CareSetting.OUTPATIENT), ("Moderate", CareSetting.OUTPATIENT), ("Severe", CareSetting.INPATIENT),
    ("Life Threatening", CareSetting.EMERGENCY),
])
def test_care_setting_follows_severity_for_an_acute_illness(severity, setting):
    assert care_setting_for(template_for("Community-Acquired Pneumonia"), severity, ConditionKind.ACUTE) == setting.value


def test_life_threatening_condition_needing_intensive_care_goes_to_icu():
    template = template_for("Severe Pneumonia with Respiratory Distress")
    assert care_setting_for(template, "Life Threatening", ConditionKind.EMERGENCY) == CareSetting.ICU.value


def test_moderate_emergency_is_seen_in_the_emergency_department():
    assert care_setting_for(template_for("Stroke / Cerebrovascular Accident (FAST criteria)"), "Moderate", ConditionKind.EMERGENCY) == CareSetting.EMERGENCY.value


def test_moderate_emergency_presentation_is_seen_in_the_emergency_department():
    assert care_setting_for(template_for("Chest pain triage (cardiac vs. non-cardiac)"), "Moderate", ConditionKind.ACUTE) == CareSetting.EMERGENCY.value


def test_severe_surgical_condition_goes_to_theatre():
    assert care_setting_for(template_for("Suspected acute appendicitis"), "Severe", ConditionKind.EMERGENCY) == CareSetting.SURGICAL.value


def test_proxy_history_names_the_parent(roster):
    child = _child()
    event, _ = _build(roster, "Pediatric malaria", "Mild", patient=child)
    assert "was brought in by a parent, who reports" in event["note"]["note"]["subjective"]


def test_severe_presentation_uses_severe_history_diagnosis_and_drugs(roster):
    event, _ = _build(roster, "Type 1 Diabetes Mellitus", "Severe")
    assert event["metadata"]["diagnoses"][0]["name"] == "Diabetic ketoacidosis in type 1 diabetes"
    assert "missed insulin doses" in event["note"]["note"]["hospital_course_narrative"]
    assert {medication["drug_name"] for medication in event["medications"]} == {"sodium chloride 0.9%", "insulin (soluble) infusion"}


def test_mild_presentation_keeps_base_negatives_but_severe_drops_contradicting_ones(roster):
    child = _child()
    mild, _ = _build(roster, "Pediatric malaria", "Mild", patient=child)
    severe, _ = _build(roster, "Pediatric malaria", "Severe", patient=child)
    assert "no lethargy" in mild["note"]["note"]["subjective"]
    assert "no lethargy" not in severe["note"]["note"]["hospital_course_narrative"]


def test_documented_fever_appears_in_the_vital_signs(roster):
    event, _ = _build(roster, "Uncomplicated Malaria", "Mild")
    assert event["vitals"]["Temp_celsius"] >= 38.0


def test_child_medications_are_weight_based(roster):
    child = _child()
    event, _ = _build(roster, "Pediatric malaria", "Mild", patient=child)
    doses = {medication["drug_name"]: medication["dosage"] for medication in event["medications"]}
    assert doses["artemether/lumefantrine"] < 80 and doses["paracetamol"] < 1000


def test_pediatric_only_orders_are_dropped_for_adults(roster):
    event, _ = _build(roster, "Acute gastroenteritis", "Mild")
    assert "zinc sulfate" not in {medication["drug_name"] for medication in event["medications"]}


def test_bmi_placeholder_is_filled_from_the_patient(roster):
    event, _ = _build(roster, "Type 2 Diabetes Mellitus", "Moderate")
    assert "BMI 25.7" in event["note"]["note"]["objective"]


def test_icu_note_is_written_by_acute_care_generalists(roster):
    event, _ = _build(roster, "Alcohol Use Disorder", "Life Threatening")
    assert event["note"]["author_role"]["specialty"] in {"Emergency Medicine", "Family Medicine"}


def test_surgical_note_is_written_by_a_surgeon(roster):
    event, _ = _build(roster, "Suspected acute appendicitis", "Severe")
    assert event["note"]["author_role"]["specialty"] == "General Surgery"


def test_clinician_request_for_psychiatric_outpatient_includes_psychiatry():
    visit = visit_patient(PatientRecord(_patient(), ()), 90.0)
    request = clinician_request(template_for("Generalized Anxiety Disorder"), CareSetting.OUTPATIENT.value, visit)
    assert "Psychiatry" in request.specialties


def test_comorbid_diagnoses_keep_recorded_background_conditions_only():
    visit = visit_patient(PatientRecord(_patient(conditions=("Hypertension", "Type 2 Diabetes Mellitus")), ()), 90.0)
    metadata = {"linked_condition": "Benign Prostatic Hyperplasia", "diagnoses": [
        {"name": "Benign Prostatic Hyperplasia", "icd10_code": "N40.1"},
        {"name": "Type 2 Diabetes Mellitus", "icd10_code": "E11.9"},
        {"name": "Recurrent Depressive Disorder", "icd10_code": "F33.1"},
    ]}
    assert comorbid_diagnoses(metadata, visit) == [{"name": "Type 2 Diabetes Mellitus", "icd10_code": "E11.9"}]


@pytest.mark.parametrize("duration, phrase", [
    ("5 days", " for 5 days"), ("a month", " for a month"), ("long-term", ", long-term"), ("single dose", ", single dose"),
])
def testduration_phrase_reads_naturally(duration, phrase):
    assert duration_phrase(duration) == phrase


def test_builder_builds_placeholders_and_queued_rebuilds_only(roster):
    class State:
        patient = _patient()
        events = [
            {"metadata": {"event_index": 1, "date_offset": "-6 months", "severity": "Mild", "linked_condition": "Hypertension", "placeholder": True}},
            _genuine_event("Family Medicine", 2),
        ]

    builder = EncounterBuilder(roster)
    builder.build_all(State, {})
    assert "placeholder" not in State.events[0]["metadata"]
    assert State.events[1]["note"]["note"] == {"subjective": "Seen in clinic."}
