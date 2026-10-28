"""The EMR content audit reads each thing against the right thing.

Covers the checks in `audit_emr_content` and the keyword tables in `sampling.conversation` they
read from. Five of them were faulting the corpus for being right: an ICD-10 chapter that exists,
a diagnosis read against the patient's age today rather than their age at the visit, a record
numbered with gaps, a condition of a reproductive organ read against the pregnancy window, and a
tokeniser that cannot see a label written as an abbreviation. Each is pinned here so the audit's
report stays worth reading.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.audit_emr_content import (
    _ICD10_RE, _THE_ANALYTES_A_FINDING_NAMES, _THE_DRUGS_A_CLASS_IS_WRITTEN_WITH, _tokens, age_at,
    check_coverage, check_icd10_format, check_key_highlights, diagnosis_demographic_issue,
    _the_members_a_class_names)
from sampling.conversation import _MATERNAL_KEYWORDS_UNCONDITIONAL, _PREGNANCY_KEYWORDS

THE_CHARTS = {"train": json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8")),
              "eval": json.loads((DATA_DIR / "emr_eval.json").read_text(encoding="utf-8"))}
THE_RECORDS = {"train": json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8")),
               "eval": json.loads((DATA_DIR / "patient_eval.json").read_text(encoding="utf-8"))}
A_DIAGNOSIS_WORTH_TRUSTING = {"train": 7000, "eval": 2000}


def the_diagnoses_of(cohort):
    """Every diagnosis in one chart, with the patient's age at the visit that made it."""
    by_record = {patient["mrn_no"]: patient for patient in THE_RECORDS[cohort]}
    for mrn, events in THE_CHARTS[cohort].items():
        patient = by_record.get(mrn)
        if patient is None:
            continue
        for event in events:
            age = age_at(event, float(patient.get("age") or 0))
            for diagnosis in (event["metadata"].get("diagnoses") or []):
                yield mrn, event["metadata"].get("event_index"), diagnosis, age, patient["sex"]


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_audit_reads_the_diagnoses_rather_than_finding_none(cohort):
    assert len(list(the_diagnoses_of(cohort))) >= A_DIAGNOSIS_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_diagnosis_carries_a_malformed_icd_ten_code(cohort):
    malformed = [(mrn, at, issue) for mrn, at, diagnosis, _, _ in the_diagnoses_of(cohort)
                 for issue in check_icd10_format([diagnosis])]
    assert malformed == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_diagnosis_is_implausible_for_the_patient_who_was_given_it(cohort):
    implausible = [(mrn, at, diagnosis["name"], round(age, 2), issue)
                   for mrn, at, diagnosis, age, sex in the_diagnoses_of(cohort)
                   for issue in [diagnosis_demographic_issue(diagnosis["name"], age, sex)] if issue]
    assert implausible == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_every_record_charts_the_visits_its_plan_names(cohort):
    chart = THE_CHARTS[cohort]
    adrift = [(patient["mrn_no"], issue) for patient in THE_RECORDS[cohort]
              for issue in [check_coverage(
                  patient.get("expected_num_encounters", 0), chart.get(patient["mrn_no"]) or [],
                  [entry["event_index"]
                   for entry in patient.get("expected_event_timeline") or []])]
              if issue and chart.get(patient["mrn_no"])]
    assert adrift == []


@pytest.mark.parametrize("code", ["U07.1", "A00", "J18.9", "N18.5", "Z89.5", "E11.9"])
def test_a_code_the_world_health_organization_assigns_is_well_formed(code):
    assert _ICD10_RE.match(code)


@pytest.mark.parametrize("code", ["", "007.1", "AB.1", "A0", "Not stated"])
def test_a_code_that_is_not_one_is_refused(code):
    assert not _ICD10_RE.match(code)


def test_a_neonatal_diagnosis_is_read_against_the_age_it_was_made_at():
    newborn = {"metadata": {"date_offset": "-4 weeks"}}
    assert age_at(newborn, 0.15) == pytest.approx(0.0734, abs=0.001)
    assert diagnosis_demographic_issue("Neonatal Fever", age_at(newborn, 0.15), "F") is None
    assert diagnosis_demographic_issue("Neonatal Fever", 0.15, "F") is not None


def test_a_visit_with_no_date_is_read_at_the_age_the_record_holds():
    assert age_at({"metadata": {}}, 44.0) == 44.0


def test_a_condition_of_a_reproductive_organ_is_not_read_against_the_pregnancy_window():
    for named in ("Squamous cell carcinoma of the cervix", "Menopause symptom management",
                  "Anemia from heavy menstrual bleeding"):
        assert diagnosis_demographic_issue(named, 69, "F") is None
        assert diagnosis_demographic_issue(named, 69, "M") is not None


def test_a_pregnancy_is_still_read_against_the_window():
    assert diagnosis_demographic_issue("Pre-eclampsia", 69, "F") is not None
    assert diagnosis_demographic_issue("Pre-eclampsia", 28, "F") is None


def test_an_infertility_is_not_a_womans_diagnosis_alone():
    assert diagnosis_demographic_issue("Infertility under evaluation", 34, "M") is None
    assert "infertility" not in _MATERNAL_KEYWORDS_UNCONDITIONAL


def test_every_pregnancy_keyword_is_one_of_the_maternal_ones():
    assert set(_PREGNANCY_KEYWORDS) <= set(_MATERNAL_KEYWORDS_UNCONDITIONAL)


def test_a_record_numbered_with_gaps_is_not_a_record_missing_visits():
    events = [{"metadata": {"event_index": 1}}, {"metadata": {"event_index": 4}}]
    assert check_coverage(2, events, [1, 4]) is None
    assert check_coverage(2, events, [1, 2]) is not None


def test_a_record_short_of_the_visits_it_expects_is_reported():
    events = [{"metadata": {"event_index": 1}}]
    assert "1 events against an expected 2" in check_coverage(2, events, [1])


def test_a_record_numbering_one_visit_twice_is_reported():
    events = [{"metadata": {"event_index": 1}}, {"metadata": {"event_index": 1}}]
    assert "duplicate event_index" in check_coverage(1, events, [1])


@pytest.mark.parametrize("label", ["HbA1c", "CRP", "INR", "BNP", "ABG", "CBC"])
def test_a_label_written_as_an_abbreviation_yields_a_word_to_match_on(label):
    assert _tokens(label)


def test_a_header_naming_a_panel_the_visit_measured_matches_it():
    event = {"metadata": {"diagnoses": []}, "lab_results": [
        {"panel_name": "Diabetes Monitoring",
         "metrics": [{"name": "HbA1c", "observed_value": "9.1 %"}]}]}
    assert check_key_highlights({"lab_highlights": ["HbA1c: elevated above target"]}, event, "") == []


def test_a_header_naming_a_panel_the_visit_did_not_measure_is_reported():
    event = {"metadata": {"diagnoses": []}, "lab_results": [
        {"panel_name": "Full Blood Count", "metrics": [{"name": "Hemoglobin"}]}]}
    assert check_key_highlights({"lab_highlights": ["HbA1c: elevated above target"]}, event, "")


@pytest.mark.parametrize("highlight", [
    "Chest X-ray only if the mechanism raises suspicion of a fracture",
    "Bone density (DEXA) not necessarily repeated at every visit",
    "Appropriate antibiotic per local resistance pattern",
    "Continue renoprotective therapy and management of the underlying cause",
    "Discontinue herbal thyroid preparation",
    "Symptomatic/supportive care; antibiotics not routinely indicated",
])
def test_a_highlight_that_promises_nothing_asks_nothing_of_the_record(highlight):
    event = {"metadata": {"diagnoses": []}, "lab_results": [], "imaging_results": [],
             "medications": []}
    for category in ("lab_highlights", "imaging_highlights", "medication_highlights"):
        assert check_key_highlights({category: [highlight]}, event, "") == []


@pytest.mark.parametrize("highlight, drug", [
    ("Intravenous loop diuretic", "furosemide"),
    ("NSAID analgesic prescribed", "ibuprofen"),
    ("Intravenous isotonic fluids", "0.9% Sodium Chloride (Normal Saline) IV"),
    ("Topical corticosteroid and antihistamine", "hydrocortisone 1% cream"),
    ("Proton-pump inhibitor", "omeprazole"),
    ("Intravenous rate-control agent", "diltiazem"),
    ("Pancreatic enzyme replacement", "pancrelipase"),
])
def test_a_class_is_met_by_the_drug_the_record_picked(highlight, drug):
    event = {"metadata": {"diagnoses": []}, "medications": [{"drug_name": drug}]}
    assert check_key_highlights({"medication_highlights": [highlight]}, event, "") == []


def test_a_class_the_record_did_not_prescribe_from_is_still_reported():
    event = {"metadata": {"diagnoses": []}, "medications": [{"drug_name": "paracetamol"}]}
    assert check_key_highlights({"medication_highlights": ["Intravenous loop diuretic"]},
                                event, "")


@pytest.mark.parametrize("highlight, metric", [
    ("HbA1c: elevated above target", "Hemoglobin A1c"),
    ("BUN elevated", "Urea"),
    ("Mild hypokalemia", "Potassium"),
    ("AST 210 U/L, ALT 90 U/L", "Aspartate Aminotransferase"),
    ("eGFR 23 mL/min/1.73m2 (decreased)", "Estimated Glomerular Filtration Rate"),
    ("WBC 18,000 with left shift", "White Blood Cell Count"),
    ("Urine microscopy: pyuria", "Leukocyte Esterase"),
    ("Elevated GGT", "Gamma-Glutamyl Transferase"),
])
def test_a_finding_is_met_by_the_analyte_that_measures_it(highlight, metric):
    event = {"metadata": {"diagnoses": []},
             "lab_results": [{"panel_name": "Panel", "metrics": [{"name": metric}]}]}
    assert check_key_highlights({"lab_highlights": [highlight]}, event, "") == []


def test_a_study_says_what_it_found_in_its_own_impression():
    event = {"metadata": {"diagnoses": []}, "imaging_results": [
        {"modality": "Ultrasonography (US)", "anatomical_site": "Abdomen",
         "description": "Small shrunken nodular liver and moderate ascites",
         "clinical_impression": "Cirrhosis with portal hypertension"}]}
    assert check_key_highlights({"imaging_highlights": ["Cirrhosis with portal hypertension"]},
                                event, "") == []


@pytest.mark.parametrize("highlight", ["ECG: ST-segment depression in lateral leads",
                                       "Echocardiogram"])
def test_a_trace_this_corpus_files_elsewhere_is_not_a_missing_study(highlight):
    event = {"metadata": {"diagnoses": []}, "imaging_results": [
        {"modality": "Digital Radiography (X-Ray)", "anatomical_site": "Chest",
         "description": "Clear lung fields"}]}
    assert check_key_highlights({"imaging_highlights": [highlight]}, event, "") == []


@pytest.mark.parametrize("highlight", ["Peak expiratory flow <40% predicted",
                                       "Urine output: <0.5 mL/kg/h", "CT Pulmonary Angiogram"])
def test_a_reading_no_laboratory_reports_is_not_a_missing_panel(highlight):
    event = {"metadata": {"diagnoses": []},
             "lab_results": [{"panel_name": "Full Blood Count", "metrics": [{"name": "Hemoglobin"}]}]}
    assert check_key_highlights({"lab_highlights": [highlight]}, event, "") == []


def test_a_comorbidity_is_read_against_the_whole_chart():
    """The visit codes the acute reason; the chronic problem is highlighted all the same."""
    event = {"metadata": {"diagnoses": [{"name": "Contusion of forearm"}]}}
    assert check_key_highlights({"diagnosis_highlights": ["Hyperlipidemia"]}, event,
                                "Hyperlipidemia, unspecified Essential (primary) hypertension") == []
    assert check_key_highlights({"diagnosis_highlights": ["Hyperlipidemia"]}, event,
                                "Contusion of forearm Essential (primary) hypertension")


@pytest.mark.parametrize("highlight, coded", [
    ("Dyslipidemia", "Hyperlipidemia, unspecified"),
    ("Minor Soft Tissue Injury", "Superficial abrasion of left forearm"),
    ("Minor Soft Tissue Injury", "Contusion and superficial laceration of left forearm"),
    ("Minor Fall-Related Injury", "Contusion of hip"),
    ("Urinary Tract Infection", "Acute cystitis (UTI)"),
    ("Thyroid storm (Graves' disease)", "Decompensated thyrotoxicosis (hyperthyroid crisis)"),
    ("Amputee rehabilitation need", "Acquired absence of lower limb, status post amputation"),
])
def test_a_diagnosis_class_is_read_through_the_condition_the_chart_codes(highlight, coded):
    """The plan names the class and the chart codes the member, so the two share no word."""
    event = {"metadata": {"diagnoses": [{"name": coded}]}}
    assert check_key_highlights({"diagnosis_highlights": [highlight]}, event, coded) == []


def test_a_diagnosis_class_does_not_excuse_a_condition_of_another_kind():
    event = {"metadata": {"diagnoses": [{"name": "Contusion of forearm"}]}}
    assert check_key_highlights({"diagnosis_highlights": ["Minor Soft Tissue Injury"]}, event,
                                "Pulmonary tuberculosis Essential (primary) hypertension")


@pytest.mark.parametrize("highlight", ["Chest Radiograph: repeated through the stay",
                                       "Chest X-ray: no consolidation", "Chest film on admission"])
def test_a_chest_film_is_read_as_the_record_files_it(highlight):
    """The record files one as Digital Radiography of the Thorax, which shares no word with it."""
    event = {"metadata": {"diagnoses": []},
             "imaging_results": [{"modality": "Digital Radiography (X-Ray)",
                                  "anatomical_site": "Thorax", "view": "PA",
                                  "description": "Clear lung fields",
                                  "clinical_impression": "Normal study"}]}
    assert check_key_highlights({"imaging_highlights": [highlight]}, event, "") == []


def test_a_chest_film_highlight_is_still_reported_where_no_film_was_taken():
    event = {"metadata": {"diagnoses": []},
             "imaging_results": [{"modality": "Computed Tomography (CT)",
                                  "anatomical_site": "Head", "view": "Axial",
                                  "description": "No haemorrhage", "clinical_impression": "Normal"}]}
    assert check_key_highlights({"imaging_highlights": ["Chest Radiograph: on admission"]},
                                event, "")


@pytest.mark.parametrize("highlight, panel, metric", [
    ("Platelets 61 x10^9/L", "Full Blood Count", "Platelet Count"),
    ("PT prolonged", "Coagulation Screen", "Prothrombin Time"),
])
def test_a_plural_and_a_two_letter_label_still_reach_their_own_panel(highlight, panel, metric):
    event = {"metadata": {"diagnoses": []},
             "lab_results": [{"panel_name": panel, "metrics": [{"name": metric}]}]}
    assert check_key_highlights({"lab_highlights": [highlight]}, event, "") == []


@pytest.mark.parametrize("highlight, ordered", [
    ("IV 0.9% saline bolus 1000 mL", "0.9% Sodium Chloride IV"),
    ("IV acetaminophen for fever", "paracetamol"),
    ("Topical antibiotic ointment", "mupirocin"),
])
def test_a_drug_the_plan_names_by_another_word_is_read_as_ordered(highlight, ordered):
    event = {"metadata": {"diagnoses": []}, "medications": [{"drug_name": ordered}]}
    assert check_key_highlights({"medication_highlights": [highlight]}, event, "") == []


def test_a_diagnosis_the_chart_has_nowhere_is_reported():
    event = {"metadata": {"diagnoses": [{"name": "Contusion of forearm"}]}}
    assert check_key_highlights({"diagnosis_highlights": ["Pulmonary tuberculosis"]}, event,
                                "Contusion of forearm Essential (primary) hypertension")


def test_a_class_key_is_read_inside_the_word_that_holds_it():
    """`hypokalemia` names potassium, and `hyperkalaemia` names it too."""
    assert "potassium" in _the_members_a_class_names("Mild hypokalemia",
                                                     _THE_ANALYTES_A_FINDING_NAMES)
    assert "potassium" in _the_members_a_class_names("Hyperkalaemia on admission",
                                                     _THE_ANALYTES_A_FINDING_NAMES)
    assert _the_members_a_class_names("Sodium 131 mmol/L",
                                      _THE_DRUGS_A_CLASS_IS_WRITTEN_WITH) == set()


@pytest.mark.parametrize("highlight, panel, metric", [
    ("pH 6.74", "Arterial Blood Gas", "pH"),
    ("pH 7.08 (severe acidosis)", "Arterial Blood Gas", "Base Excess"),
    ("Hb 6.2 g/dL", "Full Blood Count", "Hemoglobin"),
    ("CK markedly raised", "Muscle Enzymes", "CK"),
    ("Na 118 mmol/L", "Electrolytes and Renal Function", "Sodium"),
])
def test_a_short_label_reaches_the_panel_that_measures_it(highlight, panel, metric):
    """A token needs three letters, so "pH 6.74" yields no word for the panel to be matched on."""
    event = {"metadata": {"diagnoses": []},
             "lab_results": [{"panel_name": panel, "metrics": [{"name": metric}]}]}
    assert check_key_highlights({"lab_highlights": [highlight]}, event, "") == []


def test_a_short_label_is_not_read_inside_a_longer_word():
    """"CK" must not be met by a neck ultrasound, nor "pH" by a phosphate."""
    event = {"metadata": {"diagnoses": []},
             "lab_results": [{"panel_name": "Bone Profile", "metrics": [{"name": "Phosphate"}]}]}
    assert check_key_highlights({"lab_highlights": ["pH 7.08"]}, event, "")


def test_vitamin_k_is_not_met_by_a_potassium_order():
    """The one medication highlight writing a bare "K" means vitamin K, not the electrolyte."""
    event = {"metadata": {"diagnoses": []},
             "medications": [{"drug_name": "potassium chloride"}]}
    assert check_key_highlights({"medication_highlights": ["IV vitamin K"]}, event, "")


def test_a_preparation_for_a_transfusion_claims_nothing_was_given():
    event = {"metadata": {"diagnoses": []}, "medications": [{"drug_name": "artesunate"}]}
    assert check_key_highlights(
        {"medication_highlights": ["Preparation for packed red blood cell transfusion"]},
        event, "") == []


def test_a_film_filed_as_a_lab_panel_still_answers_its_own_highlight():
    """Forty-eight radiology reports are filed as lab panels, nineteen of them chest films."""
    event = {"metadata": {"diagnoses": []},
             "lab_results": [{"panel_name": "Chest X\u2011ray",
                              "metrics": [{"name": "Report"}]}],
             "imaging_results": [{"modality": "Computed Tomography (CT)",
                                  "anatomical_site": "Head", "view": "Axial",
                                  "description": "Normal", "clinical_impression": "Normal"}]}
    assert check_key_highlights(
        {"imaging_highlights": ["Chest X\u2011ray: repeated through the stay"]}, event, "") == []

