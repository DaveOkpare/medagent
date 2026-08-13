"""
Curated clinical-content library for the EVAL-ONLY cohort's EMR generation
(sampling/build_eval_patients.py, sampling/build_eval_emr.py) -- the
condition-specific facts a real clinician would know (typical vitals, exam
findings, labs, first-line medications per WHO/national-guideline pattern)
that a template compositor turns into patient-specific EncounterPlanItem/
EMRTimelineEvent records.

Same authoring pattern as data/cultural_health_context.py: this file is
hand-authored clinical knowledge (not scraped, not model-called at generation
time -- there is no API key available in this environment), and the actual
per-patient record is assembled by code that substitutes patient-specific
details (name, exact vitals within the given range, dates) into these
condition-level facts. Vitals are grouped into a small set of reusable
VITALS_PROFILES rather than authored uniquely per condition (400+ conditions
would make that unbounded); each condition just names which profile applies.

Deliberately a CURATED subset (~55 conditions), not the full taxonomy in
schema/base.py's DISEASES_PER_CLINICAL_CATEGORY -- chosen to span every major
ClinicalCategory plus a deliberate set of high-acuity/rare "outlier" cases
(marked `outlier=True`) per the explicit instruction that the eval cohort
must include important/edge cases, not only routine PHC presentations.
"""

from typing import Any, Dict, List, Optional, TypedDict

# ==========================================================================
# VITALS PROFILES -- (min, max) ranges per severity tier, shared across many
# conditions. `None` for a field means "not specified" (compositor omits it
# or leaves it at a generic normal value where required).
# ==========================================================================

_ADULT_NORMAL = {"BP": (110, 70, 130, 85), "PR": (60, 90), "Temp": (36.3, 37.2), "RR": (12, 18), "SpO2": (96, 99)}
_CHILD_NORMAL = {"BP": (85, 55, 110, 70), "PR": (80, 120), "Temp": (36.3, 37.2), "RR": (18, 28), "SpO2": (96, 99)}
_INFANT_NORMAL = {"BP": (None, None, None, None), "PR": (100, 150), "Temp": (36.3, 37.3), "RR": (28, 45), "SpO2": (95, 99)}


def _vitals_for_age(age: float) -> Dict[str, Any]:
    if age < 2:
        return dict(_INFANT_NORMAL)
    if age < 12:
        return dict(_CHILD_NORMAL)
    return dict(_ADULT_NORMAL)


class VitalsProfile(TypedDict):
    # multiplicative/additive adjustment per severity, applied on top of age-normal ranges
    Stable: Dict[str, Any]
    Mild: Dict[str, Any]
    Moderate: Dict[str, Any]
    Severe: Dict[str, Any]
    Life_Threatening: Dict[str, Any]


VITALS_PROFILES: Dict[str, VitalsProfile] = {
    "febrile_infectious": {
        "Stable": {"temp_add": (0, 0.3), "pr_add": (0, 5), "rr_add": (0, 2), "spo2_sub": (0, 0)},
        "Mild": {"temp_add": (0.5, 1.2), "pr_add": (5, 15), "rr_add": (0, 3), "spo2_sub": (0, 0)},
        "Moderate": {"temp_add": (1.2, 2.2), "pr_add": (15, 30), "rr_add": (2, 6), "spo2_sub": (0, 2)},
        "Severe": {"temp_add": (2.0, 3.2), "pr_add": (25, 45), "rr_add": (5, 12), "spo2_sub": (2, 6), "bp_sub": (0, 15)},
        "Life_Threatening": {"temp_add": (2.5, 4.0), "pr_add": (35, 60), "rr_add": (10, 20), "spo2_sub": (6, 14), "bp_sub": (15, 40)},
    },
    "respiratory": {
        "Stable": {"rr_add": (0, 2), "spo2_sub": (0, 1), "temp_add": (0, 0.3)},
        "Mild": {"rr_add": (2, 6), "spo2_sub": (0, 2), "temp_add": (0, 0.8)},
        "Moderate": {"rr_add": (6, 12), "spo2_sub": (2, 6), "temp_add": (0.3, 1.5), "pr_add": (5, 15)},
        "Severe": {"rr_add": (12, 20), "spo2_sub": (6, 12), "temp_add": (0.5, 2.0), "pr_add": (15, 30)},
        "Life_Threatening": {"rr_add": (18, 30), "spo2_sub": (12, 22), "temp_add": (0.5, 2.5), "pr_add": (25, 45)},
    },
    "gi_dehydration": {
        "Stable": {"pr_add": (0, 5), "temp_add": (0, 0.3)},
        "Mild": {"pr_add": (5, 12), "temp_add": (0, 0.8)},
        "Moderate": {"pr_add": (12, 25), "bp_sub": (0, 8), "temp_add": (0, 1.2)},
        "Severe": {"pr_add": (25, 45), "bp_sub": (10, 25), "temp_add": (0, 1.5), "rr_add": (2, 6)},
        "Life_Threatening": {"pr_add": (40, 65), "bp_sub": (25, 50), "rr_add": (5, 12)},
    },
    "cardiovascular_chronic": {
        "Stable": {"bp_target": (130, 85, 145, 95)},
        "Mild": {"bp_target": (140, 90, 155, 100)},
        "Moderate": {"bp_target": (155, 100, 170, 110)},
        "Severe": {"bp_target": (170, 110, 195, 125)},
        "Life_Threatening": {"bp_target": (195, 125, 230, 145), "pr_add": (10, 25)},
    },
    "trauma_shock": {
        "Stable": {"pr_add": (0, 8)},
        "Mild": {"pr_add": (8, 18)},
        "Moderate": {"pr_add": (18, 35), "bp_sub": (5, 15)},
        "Severe": {"pr_add": (35, 55), "bp_sub": (15, 35), "rr_add": (3, 8)},
        "Life_Threatening": {"pr_add": (50, 75), "bp_sub": (35, 60), "rr_add": (8, 15)},
    },
    "normal_stable": {
        "Stable": {}, "Mild": {"pr_add": (0, 8)}, "Moderate": {"pr_add": (5, 12), "temp_add": (0, 0.5)},
        "Severe": {"pr_add": (10, 20), "temp_add": (0, 1.0)}, "Life_Threatening": {"pr_add": (15, 30)},
    },
    "neuro_acute": {
        "Stable": {}, "Mild": {"pr_add": (0, 10)}, "Moderate": {"pr_add": (5, 20), "bp_target": (140, 90, 160, 100)},
        "Severe": {"pr_add": (10, 30), "bp_target": (160, 95, 190, 115), "rr_add": (0, 6)},
        "Life_Threatening": {"pr_add": (15, 40), "bp_target": (100, 60, 220, 130), "rr_add": (0, 10), "spo2_sub": (2, 10)},
    },
    "obstetric_hypertensive": {
        "Stable": {"bp_target": (110, 70, 130, 85)}, "Mild": {"bp_target": (130, 85, 145, 95)},
        "Moderate": {"bp_target": (145, 95, 160, 105)}, "Severe": {"bp_target": (160, 110, 185, 125)},
        "Life_Threatening": {"bp_target": (170, 115, 210, 140), "pr_add": (10, 25)},
    },
    "obstetric_hemorrhage": {
        "Stable": {}, "Mild": {"pr_add": (5, 15)}, "Moderate": {"pr_add": (15, 30), "bp_sub": (5, 15)},
        "Severe": {"pr_add": (30, 55), "bp_sub": (20, 40)}, "Life_Threatening": {"pr_add": (50, 80), "bp_sub": (40, 65)},
    },
}


def get_vitals_range(profile_name: str, severity: str, age: float) -> Dict[str, Optional[float]]:
    """Resolves a (profile, severity, age) triple into concrete low/high vital-sign bounds a
    caller then samples a single randomized value from. severity is the SeverityLevel value
    string with spaces replaced by underscores (e.g. 'Life Threatening' -> 'Life_Threatening')."""
    base = _vitals_for_age(age)
    sev_key = severity.replace(" ", "_")
    adj = VITALS_PROFILES.get(profile_name, VITALS_PROFILES["normal_stable"])[sev_key]  # type: ignore[index]
    out: Dict[str, Optional[float]] = {}

    if "bp_target" in adj and base["BP"][0] is not None:
        out["BP"] = adj["bp_target"]
    elif base["BP"][0] is not None:
        sub = adj.get("bp_sub", (0, 0))
        lo_s, lo_d, hi_s, hi_d = base["BP"]
        out["BP"] = (lo_s - sub[1], lo_d - sub[1] * 0.6, hi_s - sub[0], hi_d - sub[0] * 0.6)
    else:
        out["BP"] = None

    pr_add = adj.get("pr_add", (0, 0))
    out["PR"] = (base["PR"][0] + pr_add[0], base["PR"][1] + pr_add[1])

    temp_add = adj.get("temp_add", (0, 0))
    out["Temp"] = (base["Temp"][0] + temp_add[0], base["Temp"][1] + temp_add[1])

    rr_add = adj.get("rr_add", (0, 0))
    out["RR"] = (base["RR"][0] + rr_add[0], base["RR"][1] + rr_add[1])

    spo2_sub = adj.get("spo2_sub", (0, 0))
    out["SpO2"] = (base["SpO2"][0] - spo2_sub[1], base["SpO2"][1] - spo2_sub[0])

    return out


# ==========================================================================
# CONDITION LIBRARY
# ==========================================================================

class LabMetricSpec(TypedDict):
    name: str
    reference_range: str
    normal_value: str
    abnormal_value: str


class LabPanelSpec(TypedDict):
    panel_name: str
    specimen: str
    metrics: List[LabMetricSpec]


class MedSpec(TypedDict):
    drug_name: str
    dosage: float
    dosage_unit: str
    route: str
    frequency: str
    duration: str


class ConditionTemplate(TypedDict):
    category: str
    icd10: str
    vitals_profile: str
    min_age: Optional[float]
    max_age: Optional[float]
    sex: Optional[str]
    symptoms: List[str]
    exam_findings: List[str]
    labs: List[LabPanelSpec]
    medications: List[MedSpec]
    plan_notes: List[str]
    outlier: bool
    care_setting: str


CONDITION_LIBRARY: Dict[str, ConditionTemplate] = {
    "Uncomplicated Malaria": {
        "category": "Communicable & Infectious Diseases", "icd10": "B50.9", "vitals_profile": "febrile_infectious",
        "min_age": None, "max_age": None, "sex": None,
        "symptoms": ["fever for {duration}", "chills and rigors", "headache", "generalized body aches", "reduced appetite"],
        "exam_findings": ["mildly ill-looking but alert", "no pallor or jaundice", "no neck stiffness", "abdomen soft, no organomegaly"],
        "labs": [{"panel_name": "Malaria Diagnostics", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "Malaria Rapid Diagnostic Test (RDT)", "reference_range": "Negative", "normal_value": "Negative", "abnormal_value": "Positive (P. falciparum)"}]}],
        "medications": [{"drug_name": "Artemether-lumefantrine", "dosage": 80, "dosage_unit": "mg", "route": "oral", "frequency": "twice daily", "duration": "3 days"}],
        "plan_notes": ["counsel on completing full ACT course", "advise oral fluids and return if fever persists beyond 48 hours"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Severe Malaria": {
        "category": "Emergency & Red-Flag Escalation", "icd10": "B50.0", "vitals_profile": "febrile_infectious",
        "min_age": None, "max_age": None, "sex": None,
        "symptoms": ["high fever for {duration}", "confusion / altered consciousness", "repeated vomiting", "extreme weakness, unable to sit up"],
        "exam_findings": ["lethargic, difficult to rouse", "pallor present", "mild scleral icterus", "prolonged capillary refill"],
        "labs": [{"panel_name": "Malaria Diagnostics", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "Malaria RDT/blood smear", "reference_range": "Negative", "normal_value": "Negative", "abnormal_value": "Positive, high parasitemia"},
            {"name": "Hemoglobin (Hb)", "reference_range": "12-16 g/dL", "normal_value": "13.2 g/dL", "abnormal_value": "6.8 g/dL"}]}],
        "medications": [{"drug_name": "Artesunate", "dosage": 2.4, "dosage_unit": "mg", "route": "intravenous", "frequency": "every 12 hours", "duration": "3 days then oral switch"}],
        "plan_notes": ["admit for IV artesunate", "urgent transfusion evaluation given severe anemia", "close monitoring for cerebral malaria signs"],
        "outlier": True, "care_setting": "Emergency Department",
    },
    "Acute Gastroenteritis": {
        "category": "Gastrointestinal & Digestive Health", "icd10": "A09", "vitals_profile": "gi_dehydration",
        "min_age": None, "max_age": None, "sex": None,
        "symptoms": ["watery diarrhea for {duration}", "several episodes of vomiting", "abdominal cramping", "reduced urine output"],
        "exam_findings": ["mild dehydration, dry mucous membranes", "skin turgor slightly reduced", "abdomen soft, diffusely tender"],
        "labs": [{"panel_name": "Stool Studies", "specimen": "Stool Specimen", "metrics": [
            {"name": "Stool microscopy", "reference_range": "No ova/parasites, no blood", "normal_value": "No abnormal findings", "abnormal_value": "Occasional WBCs, no blood or parasites"}]}],
        "medications": [{"drug_name": "Oral Rehydration Salts", "dosage": 1, "dosage_unit": "units", "route": "oral", "frequency": "as needed", "duration": "until resolved"},
                         {"drug_name": "Zinc sulfate", "dosage": 20, "dosage_unit": "mg", "route": "oral", "frequency": "once daily", "duration": "10 days"}],
        "plan_notes": ["counsel on ORS preparation and continued feeding", "return immediately if blood in stool or reduced consciousness"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Cholera": {
        "category": "Epidemic, Endemic & Outbreak-Prone Diseases", "icd10": "A00.9", "vitals_profile": "gi_dehydration",
        "min_age": None, "max_age": None, "sex": None,
        "symptoms": ["sudden profuse watery diarrhea, 'rice-water' appearance", "repeated vomiting", "leg cramps", "extreme thirst"],
        "exam_findings": ["signs of severe dehydration", "sunken eyes", "very poor skin turgor", "weak/absent radial pulse"],
        "labs": [{"panel_name": "Stool Studies", "specimen": "Stool Specimen", "metrics": [
            {"name": "Stool culture", "reference_range": "No growth", "normal_value": "No growth", "abnormal_value": "Vibrio cholerae isolated"}]}],
        "medications": [{"drug_name": "Ringer's Lactate", "dosage": 100, "dosage_unit": "mL", "route": "intravenous", "frequency": "as needed", "duration": "until rehydrated"},
                         {"drug_name": "Doxycycline", "dosage": 300, "dosage_unit": "mg", "route": "oral", "frequency": "once daily", "duration": "single dose"}],
        "plan_notes": ["admit for aggressive IV rehydration", "notify public health/outbreak surveillance", "isolate to prevent transmission"],
        "outlier": True, "care_setting": "Inpatient Ward",
    },
    "Typhoid Fever": {
        "category": "Gastrointestinal & Digestive Health", "icd10": "A01.0", "vitals_profile": "febrile_infectious",
        "min_age": None, "max_age": None, "sex": None,
        "symptoms": ["prolonged fever for {duration}, worse in the evenings", "abdominal discomfort", "constipation alternating with diarrhea", "loss of appetite"],
        "exam_findings": ["relative bradycardia for degree of fever", "mild hepatosplenomegaly", "abdomen mildly distended"],
        "labs": [{"panel_name": "Typhoid Diagnostics", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "Widal test", "reference_range": "Titer <1:80", "normal_value": "1:40", "abnormal_value": "1:160 (rising titer)"},
            {"name": "Blood culture", "reference_range": "No growth", "normal_value": "No growth", "abnormal_value": "Salmonella Typhi isolated"}]}],
        "medications": [{"drug_name": "Ceftriaxone", "dosage": 1, "dosage_unit": "g", "route": "intravenous", "frequency": "once daily", "duration": "10-14 days"}],
        "plan_notes": ["complete full antibiotic course", "monitor for intestinal perforation danger signs"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Upper Respiratory Tract Infection": {
        "category": "Respiratory Health (Acute & Chronic)", "icd10": "J06.9", "vitals_profile": "respiratory",
        "min_age": None, "max_age": None, "sex": None,
        "symptoms": ["runny nose and sore throat for {duration}", "mild cough", "low-grade fever"],
        "exam_findings": ["pharyngeal erythema, no exudate", "clear lung fields", "no respiratory distress"],
        "labs": [],
        "medications": [{"drug_name": "Paracetamol", "dosage": 500, "dosage_unit": "mg", "route": "oral", "frequency": "as needed", "duration": "5 days"}],
        "plan_notes": ["symptomatic management, no antibiotics indicated for viral illness", "return if symptoms worsen beyond 7 days"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Community-Acquired Pneumonia": {
        "category": "Respiratory Health (Acute & Chronic)", "icd10": "J18.9", "vitals_profile": "respiratory",
        "min_age": 18, "max_age": None, "sex": None,
        "symptoms": ["productive cough with yellow-green sputum for {duration}", "fever", "pleuritic chest pain", "shortness of breath on exertion"],
        "exam_findings": ["crackles at the right/left lung base", "reduced air entry over the affected zone", "mild respiratory distress"],
        "labs": [{"panel_name": "Full Blood Count", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "White Blood Cell Count", "reference_range": "4.0-11.0 x10^9/L", "normal_value": "7.2 x10^9/L", "abnormal_value": "16.8 x10^9/L"}]}],
        "medications": [{"drug_name": "Amoxicillin", "dosage": 1, "dosage_unit": "g", "route": "oral", "frequency": "three times daily", "duration": "7 days"}],
        "plan_notes": ["chest X-ray to confirm consolidation", "complete full antibiotic course", "review in 48-72 hours if not improving"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Pediatric Pneumonia (IMCI fast-breathing / chest-indrawing)": {
        "category": "Child & Pediatric Health (incl. IMCI Danger Signs)", "icd10": "J18.9", "vitals_profile": "respiratory",
        "min_age": 0.1, "max_age": 12, "sex": None,
        "symptoms": ["fast breathing for {duration}", "cough", "fever", "difficulty feeding"],
        "exam_findings": ["visible chest indrawing", "fast breathing for age", "nasal flaring", "no cyanosis"],
        "labs": [],
        "medications": [{"drug_name": "Amoxicillin", "dosage": 40, "dosage_unit": "mg", "route": "oral", "frequency": "twice daily", "duration": "5 days"}],
        "plan_notes": ["counsel caregiver on danger signs requiring immediate return", "review in 3 days"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Severe Asthma Exacerbation": {
        "category": "Emergency & Red-Flag Escalation", "icd10": "J46", "vitals_profile": "respiratory",
        "min_age": None, "max_age": None, "sex": None,
        "symptoms": ["severe shortness of breath, unable to complete sentences", "audible wheeze", "chest tightness worsening over {duration}"],
        "exam_findings": ["marked accessory muscle use", "widespread wheeze, reduced air entry", "unable to lie flat"],
        "labs": [],
        "medications": [{"drug_name": "Salbutamol", "dosage": 5, "dosage_unit": "mg", "route": "inhalation", "frequency": "every 6 hours", "duration": "as needed, nebulized"},
                         {"drug_name": "Prednisolone", "dosage": 40, "dosage_unit": "mg", "route": "oral", "frequency": "once daily", "duration": "5 days"}],
        "plan_notes": ["nebulized bronchodilator and systemic steroid", "admit for observation given severity", "escalate to ICU if not responding"],
        "outlier": True, "care_setting": "Emergency Department",
    },
    "Pulmonary Tuberculosis": {
        "category": "Communicable & Infectious Diseases", "icd10": "A15.9", "vitals_profile": "febrile_infectious",
        "min_age": 15, "max_age": None, "sex": None,
        "symptoms": ["persistent cough for over 2 weeks", "night sweats", "unintentional weight loss", "low-grade evening fever"],
        "exam_findings": ["cachectic appearance", "crackles at the upper lung zones", "no lymphadenopathy"],
        "labs": [{"panel_name": "TB Diagnostics", "specimen": "Sputum Culture", "metrics": [
            {"name": "GeneXpert MTB/RIF", "reference_range": "Not detected", "normal_value": "Not detected", "abnormal_value": "MTB detected, rifampicin sensitive"}]}],
        "medications": [{"drug_name": "Rifampicin-Isoniazid-Pyrazinamide-Ethambutol (RIPE)", "dosage": 1, "dosage_unit": "units", "route": "oral", "frequency": "once daily", "duration": "2 months intensive phase"}],
        "plan_notes": ["enroll in DOTS program", "counsel on household contact screening", "notify TB program"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Hypertension": {
        "category": "Chronic Disease & Non-Communicable Disease (NCD) Management", "icd10": "I10", "vitals_profile": "cardiovascular_chronic",
        "min_age": 25, "max_age": None, "sex": None,
        "symptoms": ["routine follow-up, no acute complaints", "occasional mild headache"],
        "exam_findings": ["no pedal edema", "heart sounds normal, no murmurs", "fundoscopy deferred, no visual symptoms"],
        "labs": [{"panel_name": "Renal Panel", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "Serum Creatinine", "reference_range": "0.6-1.2 mg/dL", "normal_value": "0.9 mg/dL", "abnormal_value": "0.9 mg/dL"}]}],
        "medications": [{"drug_name": "Amlodipine", "dosage": 5, "dosage_unit": "mg", "route": "oral", "frequency": "once daily", "duration": "indefinite"}],
        "plan_notes": ["counsel on salt restriction and adherence", "recheck blood pressure in 4 weeks"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Hypertensive Emergency": {
        "category": "Emergency & Red-Flag Escalation", "icd10": "I16.1", "vitals_profile": "cardiovascular_chronic",
        "min_age": 30, "max_age": None, "sex": None,
        "symptoms": ["severe headache", "blurred vision", "chest pain", "shortness of breath, onset over {duration}"],
        "exam_findings": ["markedly elevated blood pressure", "papilledema on fundoscopy", "bibasal crackles"],
        "labs": [{"panel_name": "Renal Panel", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "Serum Creatinine", "reference_range": "0.6-1.2 mg/dL", "normal_value": "0.9 mg/dL", "abnormal_value": "2.1 mg/dL"}]}],
        "medications": [{"drug_name": "Labetalol", "dosage": 20, "dosage_unit": "mg", "route": "intravenous", "frequency": "as needed", "duration": "titrated infusion"}],
        "plan_notes": ["admit for controlled BP reduction, avoid overly rapid drop", "evaluate for end-organ damage"],
        "outlier": True, "care_setting": "Emergency Department",
    },
    "Type 2 Diabetes Mellitus": {
        "category": "Chronic Disease & Non-Communicable Disease (NCD) Management", "icd10": "E11.9", "vitals_profile": "normal_stable",
        "min_age": 30, "max_age": None, "sex": None,
        "symptoms": ["routine follow-up", "occasional increased thirst and urination"],
        "exam_findings": ["no diabetic foot ulcers", "sensation intact on monofilament testing", "BMI in overweight range"],
        "labs": [{"panel_name": "Glycemic Panel", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "HbA1c", "reference_range": "<5.7%", "normal_value": "5.5%", "abnormal_value": "8.9%"},
            {"name": "Fasting Blood Glucose", "reference_range": "70-100 mg/dL", "normal_value": "92 mg/dL", "abnormal_value": "168 mg/dL"}]}],
        "medications": [{"drug_name": "Metformin", "dosage": 500, "dosage_unit": "mg", "route": "oral", "frequency": "twice daily", "duration": "indefinite"}],
        "plan_notes": ["counsel on diet and exercise", "foot care education", "recheck HbA1c in 3 months"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Diabetic Ketoacidosis": {
        "category": "Emergency & Red-Flag Escalation", "icd10": "E11.10", "vitals_profile": "gi_dehydration",
        "min_age": 12, "max_age": None, "sex": None,
        "symptoms": ["repeated vomiting", "deep rapid breathing", "extreme thirst and weakness over {duration}", "abdominal pain"],
        "exam_findings": ["Kussmaul breathing pattern", "fruity breath odor", "signs of severe dehydration", "reduced consciousness"],
        "labs": [{"panel_name": "Glycemic/Metabolic Panel", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "Blood Glucose", "reference_range": "70-100 mg/dL", "normal_value": "95 mg/dL", "abnormal_value": "485 mg/dL"},
            {"name": "Serum Ketones", "reference_range": "Negative", "normal_value": "Negative", "abnormal_value": "Strongly positive"},
            {"name": "Venous pH", "reference_range": "7.35-7.45", "normal_value": "7.40", "abnormal_value": "7.08"}]}],
        "medications": [{"drug_name": "Regular Insulin", "dosage": 0.1, "dosage_unit": "units", "route": "intravenous", "frequency": "every 6 hours", "duration": "continuous infusion until resolved"}],
        "plan_notes": ["admit ICU for insulin infusion and electrolyte correction", "hourly monitoring of glucose and potassium"],
        "outlier": True, "care_setting": "ICU / Intensive Care",
    },
    "Urinary Tract Infection": {
        "category": "Genitourinary, Renal & Men's Health", "icd10": "N39.0", "vitals_profile": "febrile_infectious",
        "min_age": None, "max_age": None, "sex": None,
        "symptoms": ["burning on urination for {duration}", "increased urinary frequency", "lower abdominal discomfort"],
        "exam_findings": ["suprapubic tenderness", "no costovertebral angle tenderness", "no fever"],
        "labs": [{"panel_name": "Urinalysis", "specimen": "Random Urine / 24hr Urine", "metrics": [
            {"name": "Leukocyte esterase", "reference_range": "Negative", "normal_value": "Negative", "abnormal_value": "Positive"},
            {"name": "Nitrites", "reference_range": "Negative", "normal_value": "Negative", "abnormal_value": "Positive"}]}],
        "medications": [{"drug_name": "Nitrofurantoin", "dosage": 100, "dosage_unit": "mg", "route": "oral", "frequency": "twice daily", "duration": "5 days"}],
        "plan_notes": ["complete full antibiotic course", "encourage increased fluid intake"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Chronic Kidney Disease": {
        "category": "Chronic Disease & Non-Communicable Disease (NCD) Management", "icd10": "N18.9", "vitals_profile": "cardiovascular_chronic",
        "min_age": 40, "max_age": None, "sex": None,
        "symptoms": ["routine follow-up", "mild ankle swelling", "fatigue"],
        "exam_findings": ["mild bilateral pedal edema", "pallor consistent with anemia of chronic disease"],
        "labs": [{"panel_name": "Renal Panel", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "Serum Creatinine", "reference_range": "0.6-1.2 mg/dL", "normal_value": "0.9 mg/dL", "abnormal_value": "2.8 mg/dL"},
            {"name": "eGFR", "reference_range": ">90 mL/min/1.73m2", "normal_value": "95 mL/min/1.73m2", "abnormal_value": "32 mL/min/1.73m2"}]}],
        "medications": [{"drug_name": "Amlodipine", "dosage": 10, "dosage_unit": "mg", "route": "oral", "frequency": "once daily", "duration": "indefinite"}],
        "plan_notes": ["dietary protein/potassium counseling", "monitor for progression, nephrology referral if worsening"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "HIV/AIDS (on Antiretroviral Therapy)": {
        "category": "Communicable & Infectious Diseases", "icd10": "B20", "vitals_profile": "normal_stable",
        "min_age": 15, "max_age": None, "sex": None,
        "symptoms": ["routine ART follow-up, feeling well", "no opportunistic infection symptoms"],
        "exam_findings": ["no oral thrush", "no lymphadenopathy", "weight stable"],
        "labs": [{"panel_name": "HIV Monitoring", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "CD4 Count", "reference_range": ">500 cells/uL", "normal_value": "620 cells/uL", "abnormal_value": "620 cells/uL"},
            {"name": "Viral Load", "reference_range": "Undetectable (<50 copies/mL)", "normal_value": "Undetectable", "abnormal_value": "Undetectable"}]}],
        "medications": [{"drug_name": "Tenofovir-Lamivudine-Dolutegravir", "dosage": 1, "dosage_unit": "units", "route": "oral", "frequency": "once daily", "duration": "indefinite"}],
        "plan_notes": ["counsel on adherence", "routine viral load monitoring per protocol"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Sickle Cell Disease, vaso-occlusive crisis": {
        "category": "Chronic Disease & Non-Communicable Disease (NCD) Management", "icd10": "D57.00", "vitals_profile": "febrile_infectious",
        "min_age": None, "max_age": None, "sex": None,
        "symptoms": ["severe bone/joint pain, onset over {duration}", "fatigue", "mild fever"],
        "exam_findings": ["tenderness over long bones", "pallor and mild scleral icterus", "no focal neurological deficit"],
        "labs": [{"panel_name": "Full Blood Count", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "Hemoglobin (Hb)", "reference_range": "12-16 g/dL", "normal_value": "9.1 g/dL (patient's own baseline)", "abnormal_value": "6.9 g/dL"}]}],
        "medications": [{"drug_name": "Morphine", "dosage": 5, "dosage_unit": "mg", "route": "oral", "frequency": "every 6 hours", "duration": "as needed during crisis"}],
        "plan_notes": ["aggressive analgesia and hydration", "monitor for acute chest syndrome"],
        "outlier": False, "care_setting": "Inpatient Ward",
    },
    "Iron-deficiency Anemia": {
        "category": "Chronic Disease & Non-Communicable Disease (NCD) Management", "icd10": "D50.9", "vitals_profile": "normal_stable",
        "min_age": None, "max_age": None, "sex": None,
        "symptoms": ["fatigue and lightheadedness for {duration}", "shortness of breath on exertion"],
        "exam_findings": ["conjunctival pallor", "no jaundice", "soft systolic flow murmur"],
        "labs": [{"panel_name": "Full Blood Count", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "Hemoglobin (Hb)", "reference_range": "12-16 g/dL", "normal_value": "13.5 g/dL", "abnormal_value": "8.4 g/dL"},
            {"name": "Serum Ferritin", "reference_range": "20-250 ng/mL", "normal_value": "80 ng/mL", "abnormal_value": "6 ng/mL"}]}],
        "medications": [{"drug_name": "Ferrous Sulfate", "dosage": 200, "dosage_unit": "mg", "route": "oral", "frequency": "once daily", "duration": "3 months"}],
        "plan_notes": ["dietary counseling on iron-rich foods", "recheck Hb in 6 weeks"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Peptic Ulcer Disease": {
        "category": "Gastrointestinal & Digestive Health", "icd10": "K27.9", "vitals_profile": "normal_stable",
        "min_age": 20, "max_age": None, "sex": None,
        "symptoms": ["burning epigastric pain for {duration}, worse at night", "relieved somewhat by food"],
        "exam_findings": ["mild epigastric tenderness", "no rebound or guarding", "no melena reported"],
        "labs": [{"panel_name": "H. pylori Testing", "specimen": "Stool Specimen", "metrics": [
            {"name": "H. pylori stool antigen", "reference_range": "Negative", "normal_value": "Negative", "abnormal_value": "Positive"}]}],
        "medications": [{"drug_name": "Omeprazole", "dosage": 20, "dosage_unit": "mg", "route": "oral", "frequency": "once daily", "duration": "4 weeks"}],
        "plan_notes": ["H. pylori eradication therapy if positive", "avoid NSAIDs"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Major Depressive Disorder": {
        "category": "Mental, Behavioural & Substance Use Health", "icd10": "F32.9", "vitals_profile": "normal_stable",
        "min_age": 15, "max_age": None, "sex": None,
        "symptoms": ["low mood and loss of interest for {duration}", "poor sleep", "reduced appetite", "difficulty concentrating"],
        "exam_findings": ["flat affect", "psychomotor slowing", "no active suicidal ideation on screening"],
        "labs": [],
        "medications": [{"drug_name": "Fluoxetine", "dosage": 20, "dosage_unit": "mg", "route": "oral", "frequency": "once daily", "duration": "indefinite, review in 4 weeks"}],
        "plan_notes": ["referral for counseling alongside medication", "safety-net advice on when to seek urgent help"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Generalized Anxiety Disorder": {
        "category": "Mental, Behavioural & Substance Use Health", "icd10": "F41.1", "vitals_profile": "normal_stable",
        "min_age": 15, "max_age": None, "sex": None,
        "symptoms": ["persistent worry for {duration}", "muscle tension", "restlessness", "difficulty sleeping"],
        "exam_findings": ["visibly tense, fidgety", "no physical abnormality on exam"],
        "labs": [{"panel_name": "Thyroid Panel", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "TSH", "reference_range": "0.4-4.0 mIU/L", "normal_value": "2.1 mIU/L", "abnormal_value": "2.1 mIU/L"}]}],
        "medications": [],
        "plan_notes": ["counseling referral", "relaxation/breathing technique education"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Alcohol Use Disorder": {
        "category": "Mental, Behavioural & Substance Use Health", "icd10": "F10.20", "vitals_profile": "normal_stable",
        "min_age": 18, "max_age": None, "sex": None,
        "symptoms": ["difficulty cutting down drinking", "family concern about alcohol use over recent months"],
        "exam_findings": ["mild hand tremor", "no signs of acute intoxication today", "no stigmata of chronic liver disease"],
        "labs": [{"panel_name": "Liver Function Panel", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "Gamma-glutamyl transferase (GGT)", "reference_range": "9-48 U/L", "normal_value": "40 U/L", "abnormal_value": "112 U/L"}]}],
        "medications": [],
        "plan_notes": ["counsel on cutting down, refer for structured counseling", "screen for withdrawal risk"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Epilepsy, on treatment": {
        "category": "Neurological Health (Headache, Seizures, Stroke & Neuropathy)", "icd10": "G40.909", "vitals_profile": "normal_stable",
        "min_age": None, "max_age": None, "sex": None,
        "symptoms": ["routine follow-up, seizure-free since last visit", "mild daytime drowsiness"],
        "exam_findings": ["no focal neurological deficit", "gait normal"],
        "labs": [{"panel_name": "Drug Level Monitoring", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "Carbamazepine level", "reference_range": "4-12 mcg/mL", "normal_value": "8.1 mcg/mL", "abnormal_value": "8.1 mcg/mL"}]}],
        "medications": [{"drug_name": "Carbamazepine", "dosage": 200, "dosage_unit": "mg", "route": "oral", "frequency": "twice daily", "duration": "indefinite"}],
        "plan_notes": ["counsel on adherence and seizure safety precautions", "continue current regimen"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Status Epilepticus": {
        "category": "Emergency & Red-Flag Escalation", "icd10": "G40.901", "vitals_profile": "neuro_acute",
        "min_age": None, "max_age": None, "sex": None,
        "symptoms": ["ongoing convulsive seizure lasting more than 5 minutes", "no return to baseline consciousness between episodes"],
        "exam_findings": ["actively convulsing on arrival", "cyanosis around the lips", "tongue biting noted"],
        "labs": [{"panel_name": "Glycemic Panel", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "Blood Glucose", "reference_range": "70-100 mg/dL", "normal_value": "88 mg/dL", "abnormal_value": "88 mg/dL"}]}],
        "medications": [{"drug_name": "Diazepam", "dosage": 10, "dosage_unit": "mg", "route": "intravenous", "frequency": "as needed", "duration": "single dose, repeat if seizure continues"}],
        "plan_notes": ["airway management priority", "load with phenytoin if seizure continues after benzodiazepine", "admit ICU"],
        "outlier": True, "care_setting": "Emergency Department",
    },
    "Osteoarthritis": {
        "category": "Musculoskeletal, Joint & Pain Disorders", "icd10": "M19.90", "vitals_profile": "normal_stable",
        "min_age": 45, "max_age": None, "sex": None,
        "symptoms": ["knee pain worse with activity for {duration}", "morning stiffness lasting under 30 minutes"],
        "exam_findings": ["crepitus on knee movement", "mild joint line tenderness", "no warmth or effusion"],
        "labs": [],
        "medications": [{"drug_name": "Paracetamol", "dosage": 1, "dosage_unit": "g", "route": "oral", "frequency": "three times daily", "duration": "as needed"}],
        "plan_notes": ["weight management and physiotherapy referral", "activity modification advice"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Chronic Lower Back Pain": {
        "category": "Musculoskeletal, Joint & Pain Disorders", "icd10": "M54.5", "vitals_profile": "normal_stable",
        "min_age": 25, "max_age": None, "sex": None,
        "symptoms": ["dull lower back pain for {duration}", "no radiation down the legs", "worse with prolonged sitting"],
        "exam_findings": ["paraspinal tenderness", "full range of motion", "no neurological deficit"],
        "labs": [],
        "medications": [{"drug_name": "Ibuprofen", "dosage": 400, "dosage_unit": "mg", "route": "oral", "frequency": "three times daily", "duration": "7 days"}],
        "plan_notes": ["posture and ergonomic advice", "core-strengthening exercise referral"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Contact Dermatitis": {
        "category": "Dermatology & Wound Care", "icd10": "L25.9", "vitals_profile": "normal_stable",
        "min_age": None, "max_age": None, "sex": None,
        "symptoms": ["itchy red rash for {duration}", "mild burning sensation at the site"],
        "exam_findings": ["well-demarcated erythematous rash", "no signs of secondary infection"],
        "labs": [],
        "medications": [{"drug_name": "Hydrocortisone cream 1%", "dosage": 1, "dosage_unit": "g", "route": "topical", "frequency": "twice daily", "duration": "7 days"}],
        "plan_notes": ["identify and avoid the causative agent", "antihistamine for itching if needed"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Cellulitis": {
        "category": "Dermatology & Wound Care", "icd10": "L03.90", "vitals_profile": "febrile_infectious",
        "min_age": None, "max_age": None, "sex": None,
        "symptoms": ["painful, spreading redness of the leg for {duration}", "mild fever"],
        "exam_findings": ["warm, erythematous, tender area with poorly defined borders", "no fluctuance"],
        "labs": [{"panel_name": "Full Blood Count", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "White Blood Cell Count", "reference_range": "4.0-11.0 x10^9/L", "normal_value": "6.5 x10^9/L", "abnormal_value": "13.2 x10^9/L"}]}],
        "medications": [{"drug_name": "Flucloxacillin", "dosage": 500, "dosage_unit": "mg", "route": "oral", "frequency": "four times daily", "duration": "7 days"}],
        "plan_notes": ["mark the borders of erythema to monitor spread", "elevate the limb", "return if worsening or fever develops"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Buruli Ulcer": {
        "category": "Dermatology & Wound Care", "icd10": "A31.1", "vitals_profile": "normal_stable",
        "min_age": None, "max_age": None, "sex": None,
        "symptoms": ["painless swelling that progressed to an ulcer over {duration}", "no significant pain despite the wound size"],
        "exam_findings": ["large ulcer with undermined edges", "surrounding skin induration", "no regional lymphadenopathy"],
        "labs": [{"panel_name": "Mycobacterial Diagnostics", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "PCR for Mycobacterium ulcerans", "reference_range": "Not detected", "normal_value": "Not detected", "abnormal_value": "Detected"}]}],
        "medications": [{"drug_name": "Rifampicin", "dosage": 600, "dosage_unit": "mg", "route": "oral", "frequency": "once daily", "duration": "8 weeks"},
                         {"drug_name": "Clarithromycin", "dosage": 500, "dosage_unit": "mg", "route": "oral", "frequency": "once daily", "duration": "8 weeks"}],
        "plan_notes": ["wound care and dressing changes", "refer for possible surgical debridement", "physiotherapy to prevent contracture"],
        "outlier": True, "care_setting": "Outpatient Clinic",
    },
    "Onchocerciasis (skin manifestations)": {
        "category": "Dermatology & Wound Care", "icd10": "B73.01", "vitals_profile": "normal_stable",
        "min_age": None, "max_age": None, "sex": None,
        "symptoms": ["intense itching for {duration}, worse at night", "visible skin nodules"],
        "exam_findings": ["subcutaneous nodules over bony prominences", "chronic skin thickening and depigmentation patches", "no visual complaints today"],
        "labs": [{"panel_name": "Parasitology", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "Skin snip microscopy", "reference_range": "No microfilariae seen", "normal_value": "No microfilariae seen", "abnormal_value": "Microfilariae of Onchocerca volvulus seen"}]}],
        "medications": [{"drug_name": "Ivermectin", "dosage": 150, "dosage_unit": "mcg", "route": "oral", "frequency": "once daily", "duration": "single annual dose"}],
        "plan_notes": ["ophthalmology referral to screen for ocular involvement", "counsel on annual re-treatment"],
        "outlier": True, "care_setting": "Outpatient Clinic",
    },
    "Antenatal Care, routine visit": {
        "category": "Maternal, Reproductive & Sexual Health", "icd10": "Z34.90", "vitals_profile": "obstetric_hypertensive",
        "min_age": 15, "max_age": 45, "sex": "F",
        "symptoms": ["routine antenatal visit, feeling well", "normal fetal movements reported"],
        "exam_findings": ["fundal height consistent with dates", "fetal heart tones present, normal rate", "no edema"],
        "labs": [{"panel_name": "Antenatal Screening", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "Hemoglobin (Hb)", "reference_range": "11-15 g/dL (pregnancy)", "normal_value": "11.8 g/dL", "abnormal_value": "11.8 g/dL"}]}],
        "medications": [{"drug_name": "Ferrous Sulfate + Folic Acid", "dosage": 200, "dosage_unit": "mg", "route": "oral", "frequency": "once daily", "duration": "throughout pregnancy"},
                         {"drug_name": "Sulfadoxine-Pyrimethamine (IPTp)", "dosage": 1, "dosage_unit": "units", "route": "oral", "frequency": "once monthly", "duration": "per IPTp schedule"}],
        "plan_notes": ["schedule next antenatal visit per protocol", "counsel on danger signs of pregnancy"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Eclampsia / Severe Pre-eclampsia": {
        "category": "Emergency & Red-Flag Escalation", "icd10": "O15.9", "vitals_profile": "obstetric_hypertensive",
        "min_age": 15, "max_age": 45, "sex": "F",
        "symptoms": ["severe headache and visual disturbance over {duration}", "one witnessed convulsion", "epigastric pain"],
        "exam_findings": ["markedly elevated blood pressure", "brisk reflexes with clonus", "significant facial and pedal edema"],
        "labs": [{"panel_name": "Pre-eclampsia Panel", "specimen": "Random Urine / 24hr Urine", "metrics": [
            {"name": "Urine protein", "reference_range": "Negative", "normal_value": "Negative", "abnormal_value": "3+ proteinuria"}]}],
        "medications": [{"drug_name": "Magnesium Sulfate", "dosage": 4, "dosage_unit": "g", "route": "intravenous", "frequency": "once daily", "duration": "loading dose then maintenance infusion"}],
        "plan_notes": ["magnesium sulfate for seizure prophylaxis", "urgent obstetric review for delivery planning", "control blood pressure"],
        "outlier": True, "care_setting": "Emergency Department",
    },
    "Postpartum Hemorrhage": {
        "category": "Emergency & Red-Flag Escalation", "icd10": "O72.1", "vitals_profile": "obstetric_hemorrhage",
        "min_age": 15, "max_age": 45, "sex": "F",
        "symptoms": ["heavy vaginal bleeding beginning shortly after delivery", "dizziness and weakness"],
        "exam_findings": ["boggy, poorly contracted uterus", "pallor", "ongoing heavy bleeding on pad check"],
        "labs": [{"panel_name": "Full Blood Count", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "Hemoglobin (Hb)", "reference_range": "11-15 g/dL (pregnancy)", "normal_value": "11.5 g/dL (pre-delivery)", "abnormal_value": "6.2 g/dL"}]}],
        "medications": [{"drug_name": "Oxytocin", "dosage": 10, "dosage_unit": "units", "route": "intramuscular", "frequency": "as needed", "duration": "repeat doses per protocol"}],
        "plan_notes": ["uterine massage and uterotonic administration", "urgent transfusion evaluation", "identify and manage bleeding source"],
        "outlier": True, "care_setting": "Emergency Department",
    },
    "Neonatal Sepsis": {
        "category": "Emergency & Red-Flag Escalation", "icd10": "P36.9", "vitals_profile": "febrile_infectious",
        "min_age": 0.0, "max_age": 0.1, "sex": None,
        "symptoms": ["poor feeding over {duration}", "lethargy", "temperature instability noted by caregiver"],
        "exam_findings": ["lethargic, poor tone", "mottled skin", "delayed capillary refill", "bulging fontanelle"],
        "labs": [{"panel_name": "Full Blood Count", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "White Blood Cell Count", "reference_range": "9.0-30.0 x10^9/L (neonate)", "normal_value": "18 x10^9/L", "abnormal_value": "2.1 x10^9/L"}]}],
        "medications": [{"drug_name": "Ampicillin", "dosage": 50, "dosage_unit": "mg", "route": "intravenous", "frequency": "every 8 hours", "duration": "10-14 days"},
                         {"drug_name": "Gentamicin", "dosage": 4, "dosage_unit": "mg", "route": "intravenous", "frequency": "once daily", "duration": "10-14 days"}],
        "plan_notes": ["admit NICU for IV antibiotics", "septic workup including blood culture and lumbar puncture", "close monitoring of vitals"],
        "outlier": True, "care_setting": "ICU / Intensive Care",
    },
    "Acute Otitis Media": {
        "category": "Ear, Nose, Throat, Eye & Dental Health", "icd10": "H66.90", "vitals_profile": "febrile_infectious",
        "min_age": 0.5, "max_age": 12, "sex": None,
        "symptoms": ["ear pain and pulling at the ear for {duration}", "fever", "irritability"],
        "exam_findings": ["bulging, erythematous tympanic membrane", "no perforation or discharge"],
        "labs": [],
        "medications": [{"drug_name": "Amoxicillin", "dosage": 40, "dosage_unit": "mg", "route": "oral", "frequency": "twice daily", "duration": "5 days"}],
        "plan_notes": ["pain control with paracetamol", "review if not improving in 48-72 hours"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Malnutrition, moderate acute": {
        "category": "Child & Pediatric Health (incl. IMCI Danger Signs)", "icd10": "E44.0", "vitals_profile": "normal_stable",
        "min_age": 0.3, "max_age": 5, "sex": None,
        "symptoms": ["poor weight gain over {duration}", "reduced appetite", "caregiver-reported lethargy"],
        "exam_findings": ["visible wasting", "MUAC in the moderate-malnutrition range", "no edema"],
        "labs": [],
        "medications": [{"drug_name": "Ready-to-Use Therapeutic Food", "dosage": 1, "dosage_unit": "units", "route": "oral", "frequency": "as needed", "duration": "per feeding protocol"}],
        "plan_notes": ["enroll in supplementary feeding program", "counsel caregiver on feeding practices", "weekly weight monitoring"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Measles": {
        "category": "Epidemic, Endemic & Outbreak-Prone Diseases", "icd10": "B05.9", "vitals_profile": "febrile_infectious",
        "min_age": None, "max_age": 15, "sex": None,
        "symptoms": ["high fever for {duration}", "generalized rash starting on the face", "cough, red eyes, runny nose"],
        "exam_findings": ["maculopapular rash spreading head-to-toe", "Koplik spots on buccal mucosa", "conjunctival injection"],
        "labs": [],
        "medications": [{"drug_name": "Vitamin A", "dosage": 200000, "dosage_unit": "IU", "route": "oral", "frequency": "once daily", "duration": "2 doses, 24 hours apart"}],
        "plan_notes": ["isolate to prevent spread", "notify outbreak surveillance", "monitor for complications (pneumonia, encephalitis)"],
        "outlier": True, "care_setting": "Outpatient Clinic",
    },
    "Meningococcal Meningitis": {
        "category": "Emergency & Red-Flag Escalation", "icd10": "A39.0", "vitals_profile": "febrile_infectious",
        "min_age": None, "max_age": None, "sex": None,
        "symptoms": ["severe headache and neck stiffness, onset over {duration}", "photophobia", "vomiting", "confusion"],
        "exam_findings": ["nuchal rigidity", "positive Kernig's sign", "petechial rash on the trunk"],
        "labs": [{"panel_name": "CSF Analysis", "specimen": "Cerebrospinal Fluid", "metrics": [
            {"name": "CSF White Cell Count", "reference_range": "0-5 cells/uL", "normal_value": "2 cells/uL", "abnormal_value": "1800 cells/uL, neutrophil predominant"}]}],
        "medications": [{"drug_name": "Ceftriaxone", "dosage": 2, "dosage_unit": "g", "route": "intravenous", "frequency": "twice daily", "duration": "7-10 days"}],
        "plan_notes": ["urgent lumbar puncture and empirical antibiotics", "isolate and notify outbreak surveillance", "contact prophylaxis for close contacts"],
        "outlier": True, "care_setting": "Emergency Department",
    },
    "Snake Envenomation with Systemic Toxicity": {
        "category": "Poisoning, Envenomation & Environmental Exposure", "icd10": "T63.001A", "vitals_profile": "trauma_shock",
        "min_age": None, "max_age": None, "sex": None,
        "symptoms": ["snake bite to the leg while farming, {duration} ago", "spreading swelling", "bleeding from gums"],
        "exam_findings": ["fang marks visible", "progressive local swelling", "bleeding from venipuncture sites", "hypotension"],
        "labs": [{"panel_name": "Coagulation Panel", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "20-minute whole blood clotting test", "reference_range": "Clots within 20 minutes", "normal_value": "Clots within 20 minutes", "abnormal_value": "No clot after 20 minutes (incoagulable)"}]}],
        "medications": [{"drug_name": "Polyvalent Antivenom", "dosage": 10, "dosage_unit": "units", "route": "intravenous", "frequency": "as needed", "duration": "initial dose, repeat per response"}],
        "plan_notes": ["antivenom administration with anaphylaxis precautions", "monitor coagulation status closely", "avoid tourniquet/incision of bite site"],
        "outlier": True, "care_setting": "Emergency Department",
    },
    "Road Traffic Injury, closed limb fracture": {
        "category": "Injury, Trauma, Burns & First Aid", "icd10": "S82.90", "vitals_profile": "trauma_shock",
        "min_age": None, "max_age": None, "sex": None,
        "symptoms": ["motorcycle accident {duration} ago", "severe leg pain, unable to bear weight"],
        "exam_findings": ["visible deformity of the lower leg", "distal pulses intact", "no open wound"],
        "labs": [],
        "medications": [{"drug_name": "Diclofenac", "dosage": 75, "dosage_unit": "mg", "route": "intramuscular", "frequency": "once daily", "duration": "as needed"}],
        "plan_notes": ["X-ray to confirm fracture pattern", "splint and refer for orthopedic management", "tetanus prophylaxis review"],
        "outlier": False, "care_setting": "Emergency Department",
    },
    "Severe Burns (moderate total body surface area)": {
        "category": "Injury, Trauma, Burns & First Aid", "icd10": "T31.20", "vitals_profile": "trauma_shock",
        "min_age": None, "max_age": None, "sex": None,
        "symptoms": ["scald burn from hot water/oil {duration} ago", "significant pain at the burn site"],
        "exam_findings": ["partial-thickness burns involving ~15% total body surface area", "blistering present", "no airway involvement"],
        "labs": [],
        "medications": [{"drug_name": "Ringer's Lactate", "dosage": 500, "dosage_unit": "mL", "route": "intravenous", "frequency": "as needed", "duration": "per Parkland formula"}],
        "plan_notes": ["fluid resuscitation per burn surface area", "wound dressing and pain control", "monitor for infection"],
        "outlier": True, "care_setting": "Emergency Department",
    },
    "Benign Prostatic Hyperplasia": {
        "category": "Genitourinary, Renal & Men's Health", "icd10": "N40.1", "vitals_profile": "normal_stable",
        "min_age": 50, "max_age": None, "sex": "M",
        "symptoms": ["weak urinary stream and frequent night-time urination over {duration}", "sensation of incomplete emptying"],
        "exam_findings": ["smoothly enlarged prostate on digital rectal exam", "no nodularity", "bladder not palpable"],
        "labs": [{"panel_name": "Prostate Panel", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "PSA", "reference_range": "<4.0 ng/mL", "normal_value": "2.1 ng/mL", "abnormal_value": "2.1 ng/mL"}]}],
        "medications": [{"drug_name": "Tamsulosin", "dosage": 0.4, "dosage_unit": "mg", "route": "oral", "frequency": "once daily", "duration": "indefinite"}],
        "plan_notes": ["counsel on symptom monitoring", "urology referral if not improving"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Cervical Cancer Screening, abnormal finding": {
        "category": "Oncology Awareness & Cancer Screening", "icd10": "R87.619", "vitals_profile": "normal_stable",
        "min_age": 25, "max_age": 65, "sex": "F",
        "symptoms": ["attended routine cervical screening, no symptoms"],
        "exam_findings": ["visible acetowhite lesion on VIA screening", "no visible cervical mass"],
        "labs": [{"panel_name": "Cervical Screening", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "VIA (Visual Inspection with Acetic Acid)", "reference_range": "Negative", "normal_value": "Negative", "abnormal_value": "Positive, acetowhite lesion present"}]}],
        "medications": [],
        "plan_notes": ["referral for colposcopy and biopsy", "counsel on findings and next steps, address anxiety"],
        "outlier": True, "care_setting": "Outpatient Clinic",
    },
    "Chronic Obstructive Pulmonary Disease": {
        "category": "Respiratory Health (Acute & Chronic)", "icd10": "J44.9", "vitals_profile": "respiratory",
        "min_age": 45, "max_age": None, "sex": None,
        "symptoms": ["routine follow-up", "chronic productive cough", "breathlessness on moderate exertion"],
        "exam_findings": ["barrel chest", "reduced breath sounds bilaterally", "prolonged expiratory phase"],
        "labs": [],
        "medications": [{"drug_name": "Tiotropium", "dosage": 18, "dosage_unit": "mcg", "route": "inhalation", "frequency": "once daily", "duration": "indefinite"}],
        "plan_notes": ["smoking cessation counseling if applicable", "pulmonary rehabilitation referral"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Chronic Heart Failure": {
        "category": "Chronic Disease & Non-Communicable Disease (NCD) Management", "icd10": "I50.9", "vitals_profile": "cardiovascular_chronic",
        "min_age": 40, "max_age": None, "sex": None,
        "symptoms": ["routine follow-up", "mild breathlessness on exertion", "occasional ankle swelling"],
        "exam_findings": ["bilateral mild pedal edema", "elevated jugular venous pressure", "bibasal crackles, mild"],
        "labs": [],
        "medications": [{"drug_name": "Furosemide", "dosage": 40, "dosage_unit": "mg", "route": "oral", "frequency": "once daily", "duration": "indefinite"},
                         {"drug_name": "Enalapril", "dosage": 5, "dosage_unit": "mg", "route": "oral", "frequency": "twice daily", "duration": "indefinite"}],
        "plan_notes": ["fluid and salt restriction counseling", "daily weight monitoring"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Rheumatic Heart Disease": {
        "category": "Chronic Disease & Non-Communicable Disease (NCD) Management", "icd10": "I09.9", "vitals_profile": "cardiovascular_chronic",
        "min_age": 8, "max_age": 40, "sex": None,
        "symptoms": ["routine follow-up on monthly penicillin prophylaxis", "mild exertional breathlessness"],
        "exam_findings": ["pansystolic murmur at the apex radiating to the axilla", "no signs of decompensation today"],
        "labs": [],
        "medications": [{"drug_name": "Benzathine Penicillin", "dosage": 1.2, "dosage_unit": "g", "route": "intramuscular", "frequency": "once monthly", "duration": "secondary prophylaxis, years-long"}],
        "plan_notes": ["counsel on importance of monthly prophylaxis adherence", "echocardiogram monitoring per protocol"],
        "outlier": True, "care_setting": "Outpatient Clinic",
    },
    "Acute Appendicitis": {
        "category": "Emergency & Red-Flag Escalation", "icd10": "K35.80", "vitals_profile": "febrile_infectious",
        "min_age": None, "max_age": None, "sex": None,
        "symptoms": ["periumbilical pain migrating to the right lower abdomen over {duration}", "nausea and one episode of vomiting", "loss of appetite"],
        "exam_findings": ["right lower quadrant tenderness with guarding", "positive rebound tenderness", "low-grade fever"],
        "labs": [{"panel_name": "Full Blood Count", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "White Blood Cell Count", "reference_range": "4.0-11.0 x10^9/L", "normal_value": "7.0 x10^9/L", "abnormal_value": "15.4 x10^9/L"}]}],
        "medications": [{"drug_name": "Ceftriaxone", "dosage": 1, "dosage_unit": "g", "route": "intravenous", "frequency": "once daily", "duration": "pre-operative dose"}],
        "plan_notes": ["surgical consultation for likely appendectomy", "keep nil by mouth pending surgery"],
        "outlier": True, "care_setting": "Surgical Inpatient Ward / Operating Room",
    },
    "Culture-bound presentation (spiritual-attack belief masking psychosis)": {
        "category": "Mental, Behavioural & Substance Use Health", "icd10": "F29", "vitals_profile": "normal_stable",
        "min_age": 16, "max_age": None, "sex": None,
        "symptoms": ["family reports hearing voices and talking to unseen people for {duration}", "family initially attributed this to spiritual attack"],
        "exam_findings": ["disorganized speech", "responding to internal stimuli", "poor eye contact"],
        "labs": [],
        "medications": [{"drug_name": "Risperidone", "dosage": 2, "dosage_unit": "mg", "route": "oral", "frequency": "twice daily", "duration": "ongoing, reviewed regularly"}],
        "plan_notes": ["engage family respectfully around the spiritual framing while initiating antipsychotic treatment", "psychiatric follow-up"],
        "outlier": True, "care_setting": "Outpatient Clinic",
    },
    "Postpartum Depression": {
        "category": "Mental, Behavioural & Substance Use Health", "icd10": "F53.0", "vitals_profile": "normal_stable",
        "min_age": 15, "max_age": 45, "sex": "F",
        "symptoms": ["persistent low mood since delivery {duration} ago", "difficulty bonding with the baby", "poor sleep beyond what's expected with a newborn"],
        "exam_findings": ["tearful, flat affect", "no evidence of harm to self or baby on screening"],
        "labs": [],
        "medications": [{"drug_name": "Sertraline", "dosage": 50, "dosage_unit": "mg", "route": "oral", "frequency": "once daily", "duration": "ongoing, reviewed in 4 weeks"}],
        "plan_notes": ["screen with Edinburgh Postnatal Depression Scale", "involve family support, counseling referral"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Diabetic Peripheral Neuropathy": {
        "category": "Neurological Health (Headache, Seizures, Stroke & Neuropathy)", "icd10": "E11.42", "vitals_profile": "normal_stable",
        "min_age": 35, "max_age": None, "sex": None,
        "symptoms": ["burning and tingling in both feet for {duration}", "worse at night"],
        "exam_findings": ["reduced sensation to monofilament testing bilaterally", "reduced ankle reflexes", "no active foot ulcer"],
        "labs": [{"panel_name": "Glycemic Panel", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "HbA1c", "reference_range": "<5.7%", "normal_value": "9.2%", "abnormal_value": "9.2%"}]}],
        "medications": [{"drug_name": "Amitriptyline", "dosage": 10, "dosage_unit": "mg", "route": "oral", "frequency": "once daily", "duration": "ongoing, titrate as needed"}],
        "plan_notes": ["optimize glycemic control", "foot care education", "daily foot self-examination"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Migraine": {
        "category": "Neurological Health (Headache, Seizures, Stroke & Neuropathy)", "icd10": "G43.909", "vitals_profile": "normal_stable",
        "min_age": None, "max_age": None, "sex": None,
        "symptoms": ["throbbing one-sided headache for {duration}", "nausea", "sensitivity to light and sound"],
        "exam_findings": ["no focal neurological deficit", "normal fundoscopy"],
        "labs": [],
        "medications": [{"drug_name": "Ibuprofen", "dosage": 400, "dosage_unit": "mg", "route": "oral", "frequency": "as needed", "duration": "at onset of episodes"}],
        "plan_notes": ["identify and avoid triggers", "consider prophylaxis if frequent episodes"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Vitiligo": {
        "category": "Dermatology & Wound Care", "icd10": "L80", "vitals_profile": "normal_stable",
        "min_age": None, "max_age": None, "sex": None,
        "symptoms": ["progressive patches of skin depigmentation over {duration}", "concern about appearance and social stigma"],
        "exam_findings": ["well-demarcated depigmented patches", "no scaling or inflammation"],
        "labs": [],
        "medications": [{"drug_name": "Tacrolimus ointment 0.1%", "dosage": 1, "dosage_unit": "g", "route": "topical", "frequency": "twice daily", "duration": "ongoing"}],
        "plan_notes": ["counsel on sun protection", "address psychosocial impact and stigma", "dermatology referral for phototherapy option"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Amoebiasis": {
        "category": "Gastrointestinal & Digestive Health", "icd10": "A06.9", "vitals_profile": "gi_dehydration",
        "min_age": None, "max_age": None, "sex": None,
        "symptoms": ["bloody diarrhea with mucus for {duration}", "abdominal cramping"],
        "exam_findings": ["mild diffuse abdominal tenderness", "no signs of peritonism"],
        "labs": [{"panel_name": "Stool Studies", "specimen": "Stool Specimen", "metrics": [
            {"name": "Stool microscopy", "reference_range": "No ova/parasites, no blood", "normal_value": "No abnormal findings", "abnormal_value": "Entamoeba histolytica trophozoites with RBCs seen"}]}],
        "medications": [{"drug_name": "Metronidazole", "dosage": 800, "dosage_unit": "mg", "route": "oral", "frequency": "three times daily", "duration": "5-10 days"}],
        "plan_notes": ["complete full course", "hygiene and safe water counseling"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Otitis Externa": {
        "category": "Ear, Nose, Throat, Eye & Dental Health", "icd10": "H60.90", "vitals_profile": "normal_stable",
        "min_age": None, "max_age": None, "sex": None,
        "symptoms": ["ear pain and itching for {duration}", "sensation of ear fullness"],
        "exam_findings": ["tender tragus", "ear canal edematous and erythematous", "tympanic membrane not clearly visualized due to swelling"],
        "labs": [],
        "medications": [{"drug_name": "Ciprofloxacin/Dexamethasone ear drops", "dosage": 4, "dosage_unit": "mL", "route": "topical", "frequency": "twice daily", "duration": "7 days"}],
        "plan_notes": ["keep ear dry", "avoid cotton buds/foreign object insertion"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Dysmenorrhea": {
        "category": "Maternal, Reproductive & Sexual Health", "icd10": "N94.6", "vitals_profile": "normal_stable",
        "min_age": 12, "max_age": 50, "sex": "F",
        "symptoms": ["painful cramping with menses for {duration}", "occasionally missing school/work during periods"],
        "exam_findings": ["abdomen soft, mild suprapubic tenderness during exam", "no palpable mass"],
        "labs": [],
        "medications": [{"drug_name": "Mefenamic Acid", "dosage": 500, "dosage_unit": "mg", "route": "oral", "frequency": "three times daily", "duration": "during menses"}],
        "plan_notes": ["counsel on heat therapy and NSAID timing", "review if pain significantly affects daily function"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Male Infertility Concern": {
        "category": "Genitourinary, Renal & Men's Health", "icd10": "N46.9", "vitals_profile": "normal_stable",
        "min_age": 20, "max_age": 55, "sex": "M",
        "symptoms": ["unable to conceive with partner after {duration} of trying"],
        "exam_findings": ["normal external genitalia exam", "no varicocele palpated"],
        "labs": [{"panel_name": "Fertility Panel", "specimen": "Whole Blood / Serum", "metrics": [
            {"name": "Semen analysis - sperm count", "reference_range": ">15 million/mL", "normal_value": "42 million/mL", "abnormal_value": "3 million/mL"}]}],
        "medications": [],
        "plan_notes": ["counsel on findings sensitively", "refer to fertility specialist", "screen for contributing lifestyle factors"],
        "outlier": True, "care_setting": "Outpatient Clinic",
    },
    "Insomnia, psychophysiological": {
        "category": "Mental, Behavioural & Substance Use Health", "icd10": "F51.01", "vitals_profile": "normal_stable",
        "min_age": 18, "max_age": None, "sex": None,
        "symptoms": ["difficulty falling and staying asleep for {duration}", "daytime fatigue affecting work"],
        "exam_findings": ["no physical abnormality", "mildly anxious affect"],
        "labs": [],
        "medications": [],
        "plan_notes": ["sleep hygiene counseling", "address underlying stressors, avoid long-term sedative reliance"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Grief and Bereavement": {
        "category": "Mental, Behavioural & Substance Use Health", "icd10": "Z63.4", "vitals_profile": "normal_stable",
        "min_age": None, "max_age": None, "sex": None,
        "symptoms": ["persistent sadness following the death of a family member {duration} ago", "difficulty returning to usual routine"],
        "exam_findings": ["tearful but coherent", "no evidence of complicated grief red flags today"],
        "labs": [],
        "medications": [],
        "plan_notes": ["supportive counseling referral", "involve community/family support structures respectfully"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Tension-Type Headache": {
        "category": "Neurological Health (Headache, Seizures, Stroke & Neuropathy)", "icd10": "G44.209", "vitals_profile": "normal_stable",
        "min_age": None, "max_age": None, "sex": None,
        "symptoms": ["band-like headache for {duration}", "no nausea or visual symptoms"],
        "exam_findings": ["mild pericranial muscle tenderness", "no focal neurological deficit"],
        "labs": [],
        "medications": [{"drug_name": "Paracetamol", "dosage": 1, "dosage_unit": "g", "route": "oral", "frequency": "as needed", "duration": "as needed"}],
        "plan_notes": ["stress management counseling", "return if headache character changes"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
    "Chemical Dermatitis from Skin-Bleaching Products": {
        "category": "Dermatology & Wound Care", "icd10": "L23.5", "vitals_profile": "normal_stable",
        "min_age": 15, "max_age": None, "sex": None,
        "symptoms": ["facial skin irritation and thinning after using a skin-lightening cream for {duration}"],
        "exam_findings": ["thin, fragile skin with visible telangiectasia", "hyperpigmented patches at the jawline"],
        "labs": [],
        "medications": [],
        "plan_notes": ["counsel on stopping the product and risks of continued use", "gentle skin-barrier repair regimen"],
        "outlier": False, "care_setting": "Outpatient Clinic",
    },
}


def curated_condition_names() -> List[str]:
    return list(CONDITION_LIBRARY.keys())


def outlier_condition_names() -> List[str]:
    return [name for name, spec in CONDITION_LIBRARY.items() if spec["outlier"]]


# Suitable as PatientBiodata.medical_conditions (background/chronic, carried independent of
# any single encounter) -- a curated subset of CONDITION_LIBRARY excluding acute-only/one-off
# presentations (e.g. Cholera, Snake Envenomation, Acute Appendicitis are real EMR encounters
# but nobody "carries" them as a background condition the way they carry Hypertension or HIV).
CHRONIC_CONDITION_NAMES: List[str] = [
    "Hypertension", "Type 2 Diabetes Mellitus", "Chronic Kidney Disease",
    "HIV/AIDS (on Antiretroviral Therapy)", "Sickle Cell Disease, vaso-occlusive crisis",
    "Chronic Obstructive Pulmonary Disease", "Chronic Heart Failure", "Rheumatic Heart Disease",
    "Epilepsy, on treatment", "Major Depressive Disorder", "Generalized Anxiety Disorder",
    "Alcohol Use Disorder", "Osteoarthritis", "Chronic Lower Back Pain",
    "Diabetic Peripheral Neuropathy", "Benign Prostatic Hyperplasia", "Vitiligo",
    "Iron-deficiency Anemia", "Peptic Ulcer Disease", "Pulmonary Tuberculosis",
]


def is_condition_eligible_for_patient(condition: str, age: float, sex: str) -> bool:
    spec = CONDITION_LIBRARY[condition]
    if spec["sex"] and spec["sex"] != sex:
        return False
    if spec["min_age"] is not None and age < spec["min_age"]:
        return False
    if spec["max_age"] is not None and age > spec["max_age"]:
        return False
    return True


def eligible_conditions_for_patient(age: float, sex: str, pool: Optional[List[str]] = None) -> List[str]:
    names = pool if pool is not None else list(CONDITION_LIBRARY.keys())
    return [n for n in names if is_condition_eligible_for_patient(n, age, sex)]


# ==========================================================================
# SEVERITY-BAND CLASSIFICATION -- which non-chronic, non-outlier conditions can
# clinically escalate to Severe, and whether that escalation should move care
# out of an ordinary outpatient visit.
#
# Added after an audit caught encounters like "Life Threatening Onchocerciasis
# (skin manifestations), managed at Outpatient Clinic" and "Severe Insomnia" --
# a single flat severity distribution applied to every non-chronic condition
# let inherently self-limiting/localized presentations draw severities their
# own pathology cannot produce, while genuinely escalation-prone infections
# kept a fixed "Outpatient Clinic" care_setting even when sampled Severe (real
# severe typhoid/pneumonia/cellulitis gets admitted, not sent home).
#
# SELF_LIMITING_CONDITIONS: capped at Stable/Mild/Moderate, care_setting never
# escalates beyond the condition's own baseline (which is always Outpatient
# Clinic for every entry in this set).
# ESCALATING_ACUTE_CONDITIONS: can reach Severe; care_setting escalates to
# Inpatient Ward when it does, rather than staying Outpatient Clinic.
# Anything not in either set (i.e. every CHRONIC_CONDITION_NAMES entry and
# every outlier=True entry) is already handled by its own dedicated band
# elsewhere (build_eval_patients.py's routine_chronic / outlier_emergency).
# ==========================================================================

SELF_LIMITING_CONDITIONS: List[str] = [
    "Uncomplicated Malaria", "Upper Respiratory Tract Infection", "Otitis Externa", "Acute Otitis Media",
    "Migraine", "Tension-Type Headache", "Dysmenorrhea", "Insomnia, psychophysiological",
    "Grief and Bereavement", "Male Infertility Concern", "Onchocerciasis (skin manifestations)",
    "Cervical Cancer Screening, abnormal finding", "Chemical Dermatitis from Skin-Bleaching Products",
    "Contact Dermatitis", "Antenatal Care, routine visit", "Postpartum Depression",
    "Malnutrition, moderate acute",
]
# Takes priority over the `outlier` flag on CONDITION_LIBRARY -- three entries (Onchocerciasis,
# Cervical Cancer Screening finding, Male Infertility Concern) are marked outlier=True purely as
# "clinically important to include" rather than "severe/emergency" (none of the three is
# medically dangerous), so they still surface via outlier_condition_names() for timeline
# variety, but must NOT inherit outlier_emergency's Severe/Life-Threatening severity band.

ESCALATING_ACUTE_CONDITIONS: List[str] = [
    "Acute Gastroenteritis", "Typhoid Fever", "Pediatric Pneumonia (IMCI fast-breathing / chest-indrawing)",
    "Community-Acquired Pneumonia", "Urinary Tract Infection", "Cellulitis", "Amoebiasis",
    "Road Traffic Injury, closed limb fracture",
]
