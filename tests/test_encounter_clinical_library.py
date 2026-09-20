"""Authored clinical content: dosing, lab and imaging reports, severe presentations, and the template registry."""

import re

import pytest

from data.encounter_clinical_library import (
    CLINICAL_TEMPLATES,
    SPECIMENS,
    TEMPLATE_ALIASES,
    DrugOrder,
    ImagingStudy,
    VitalsPattern,
    clinical_reasoning,
    diagnosis_entry,
    has_template,
    lab,
    register,
    template_for,
)
from schema.EMR import DosageUnit, Frequency, Route

TEXT_FIELDS = ("diagnosis", "pertinent_negatives", "exam", "reasoning", "plan", "safety_net", "severe_negatives",
               "severe_exam", "severe_diagnosis", "severe_reasoning", "severe_plan", "hospital_course")
ALLOWED_PLACEHOLDER = "{bmi}"


@pytest.fixture(scope="module")
def templates():
    template_for("Uncomplicated Malaria")
    return CLINICAL_TEMPLATES


def test_adult_receives_the_adult_dose():
    order = DrugOrder("amoxicillin", 1000, "mg", "oral", "three times daily", "5 days", per_kg=30, dose_step=125)
    assert order.record(60.0, is_child=False)["dosage"] == 1000


def test_child_dose_is_weight_based_and_rounded_to_a_measurable_step():
    order = DrugOrder("amoxicillin", 1000, "mg", "oral", "three times daily", "5 days", per_kg=30, dose_step=125)
    assert order.record(12.0, is_child=True)["dosage"] == 375


def test_child_dose_never_exceeds_the_adult_dose():
    order = DrugOrder("paracetamol", 1000, "mg", "oral", "four times daily", "3 days", per_kg=15, dose_step=60)
    assert order.record(90.0, is_child=True)["dosage"] == 1000


def test_tiny_child_gets_at_least_one_dose_step():
    order = DrugOrder("paracetamol", 1000, "mg", "oral", "four times daily", "3 days", per_kg=15, dose_step=60)
    assert order.record(2.0, is_child=True)["dosage"] == 60


def test_stepped_dose_has_no_floating_point_residue():
    order = DrugOrder("ceftriaxone", 2, "g", "intravenous", "once daily", "7 days", per_kg=0.08, dose_step=0.05)
    assert order.record(18.1, is_child=True)["dosage"] == 1.45


def test_fixed_child_dose_is_used_when_no_per_kg_dose():
    order = DrugOrder("sertraline", 50, "mg", "oral", "once daily", "6 months", child_dose=25)
    assert order.record(40.0, is_child=True)["dosage"] == 25


def test_lab_report_flags_abnormal_values_and_strips_marker():
    panel = lab("Full Blood Count", "blood", ("Hemoglobin", "9.6 g/dL*", "6.4 g/dL*", "11.5-16.5 g/dL"))
    metric = panel.report(severe=True)["metrics"][0]
    assert metric == {"name": "Hemoglobin", "observed_value": "6.4 g/dL", "reference_range": "11.5-16.5 g/dL", "is_abnormal": True}


def test_lab_highlight_reports_normal_panel():
    panel = lab("Random Blood Glucose", "blood", ("Glucose", "5.4 mmol/L", "5.9 mmol/L", "3.9-7.8 mmol/L"))
    assert panel.highlight(severe=False) == "Random Blood Glucose: within normal limits"


def test_imaging_report_uses_severe_finding_only_when_severe():
    study = ImagingStudy("xray", "Chest", "PA", "Clear lungs", "Normal", "Bilateral consolidation")
    assert (study.report(False)["description"], study.report(True)["description"]) == ("Clear lungs", "Bilateral consolidation")


def test_vitals_pattern_stable_has_no_shift():
    assert set(VitalsPattern.FEBRILE.shifts(0).values()) == {0.0}


def test_register_refuses_duplicate_names(templates):
    with pytest.raises(KeyError):
        register({"Uncomplicated Malaria": templates["Uncomplicated Malaria"]})


def test_template_for_unknown_condition_raises():
    with pytest.raises(KeyError):
        template_for("Not a real condition")


def test_template_for_resolves_aliases(templates):
    assert template_for("Typhoid fever") is templates["Typhoid Fever"]


def test_every_alias_points_to_a_template(templates):
    assert {target for target in TEMPLATE_ALIASES.values()} <= set(templates)


def test_severe_diagnosis_and_reasoning_fall_back_to_base(templates):
    template = templates["Uncomplicated Malaria"]
    assert diagnosis_entry(template, True) == (template.diagnosis, template.icd10)
    assert clinical_reasoning(template, True) == template.reasoning


def test_severe_diagnosis_used_when_authored(templates):
    assert diagnosis_entry(templates["Type 1 Diabetes Mellitus"], True)[0] == "Diabetic ketoacidosis in type 1 diabetes"


def test_every_history_has_a_duration_slot(templates):
    missing = [name for name, template in templates.items()
               if "{duration}" not in template.history or (template.severe_history and "{duration}" not in template.severe_history)]
    assert missing == []


def test_text_fields_are_clauses_without_trailing_periods_or_stray_braces(templates):
    offenders = [(name, field) for name, template in templates.items() for field in TEXT_FIELDS
                 if (value := getattr(template, field)) and (value.rstrip().endswith(".") or "{" in value.replace(ALLOWED_PLACEHOLDER, ""))]
    assert offenders == []


def test_surgical_templates_have_operative_logs(templates):
    assert [name for name, template in templates.items() if template.surgical and not template.operative_log] == []


def test_every_drug_order_uses_schema_vocabularies(templates):
    orders = [order for template in templates.values() for order in template.drugs + template.severe_drugs]
    invalid = [order.drug for order in orders
               if order.unit not in {unit.value for unit in DosageUnit} or order.route not in {route.value for route in Route}
               or order.frequency not in {frequency.value for frequency in Frequency}]
    assert invalid == []


def test_examinations_carry_no_hard_coded_vital_signs(templates):
    vital_number = re.compile(r"SpO2 \d|saturation \d|BP \d+/\d+|pulse \d{2,3}\b|\d+(\.\d)?°C|\bBMI \d", re.I)
    assert [name for name, template in templates.items()
            if vital_number.search(template.exam) or vital_number.search(template.severe_exam or "")] == []


@pytest.mark.parametrize("variant, authored", [
    ("Urinary Tract Infection", "Urinary tract infection"),
    ("Acute Gastroenteritis", "Acute gastroenteritis"),
    ("Vitamin A deficiency (night blindness)", "Vitamin A deficiency night blindness"),
    ("Grief and Bereavement", "Grief and bereavement"),
])
def test_a_condition_spelled_differently_resolves_to_its_authored_template(templates, variant, authored):
    assert template_for(variant) is templates[authored]


def test_two_templates_may_not_differ_only_in_case(templates):
    with pytest.raises(KeyError):
        register({"uncomplicated malaria": templates["Uncomplicated Malaria"]})


def test_unknown_condition_still_has_no_template():
    assert not has_template("Not a real condition")


def test_every_lab_panel_uses_a_known_specimen(templates):
    panels = [panel for template in templates.values() for panel in template.labs]
    assert sorted({panel.specimen for panel in panels} - set(SPECIMENS)) == []
