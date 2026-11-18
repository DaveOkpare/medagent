"""
Audits data/emr.json (the actual generated encounter notes -- 2,837 events across
383 patients with EMR history) against data/patients.json (persona + the
expected_event_timeline plan each encounter was expanded from) for the cross-field/
cross-record inconsistencies per-field Pydantic validation can't catch. Same category
of audit as audit_session_seeds.py, one layer lower: that script checks chat-session
segments built ON TOP of the EMR; this checks the raw clinical content itself.

Checks (each documented at its own function below):
1. Coverage -- every patient with expected_num_encounters > 0 has exactly that many
   EMR events, event_index 1..N, no gaps/duplicates.
2. Metadata-vs-plan drift -- MetadataEvent.setting/severity/acuity/is_condition_related/
   linked_condition/date_offset are supposed to be assembled PROGRAMMATICALLY from the
   matching EncounterPlanItem (schema/EMR.py's MetadataEvent docstring: "NOT generated
   by the event_timeline model call"), never independent model output -- so any
   difference here is a pipeline bug, not a modeling choice, and the plan is
   authoritative. Auto-fixed.
3. Plan monotonicity -- planned_date_offset must be strictly increasing (older ->
   most recent) across a patient's own expected_event_timeline, per
   EncounterPlanItem's own docstring. Flagged, not fixed: this is a patients.json
   issue, and safely reordering it needs knowing which entry has the wrong date, not
   something to guess at from emr.json.
4. Diagnosis / linked_condition demographic plausibility -- reuses
   sampling.conversation's keyword + explicit-name-allowlist rule (the same one
   audit_session_seeds.py already trusts for session segments), applied here
   category-independently since an EMR diagnosis has no "category" field the way a
   session segment does.
5. Vitals physiologic plausibility -- coarse, generous bounds (NOT a WHO growth-chart
   percentile check -- see backfill_patient_anthropometrics.py for why that's out of
   scope here too), catching only unambiguously impossible values.
6. Note shape vs note_type, and note_type vs care_setting -- note.note's populated
   keys must match what note_type's Pydantic model (SOAP / Inpatient_ICU / Discharge)
   requires, and note_type must be one of the pairings EMR_ENCOUNTER_NOTE_PROMPT's own
   Requirement 1 (prompts.py) documents as valid for that care_setting.
7. ICD-10 code format -- coarse regex shape check, catching placeholder/garbage codes,
   not clinical correctness (no ICD-10 catalog available to validate against).
8. key_highlights follow-through -- when an EncounterPlanItem's key_highlights names
   something the record should hold, the matching GeneratedEncounterNote category must
   account for it. A plan is written in the vocabulary of planning and a record in the
   vocabulary of what was done, so matching the two on words alone reported 2,423
   highlights of which thirty-nine were real. Three readings separate them: a highlight
   that promises nothing ("Chest X-ray only if pneumonia cannot be clinically excluded",
   "Bone density (DEXA) not necessarily repeated at every visit") claims nothing to
   follow through; a highlight naming a class, an abbreviation or a finding is met by the
   member, the spelling or the analyte the record writes ("Intravenous loop diuretic" by
   furosemide, "HbA1c" by Hemoglobin A1c, "Mild hypokalemia" by Potassium, "Minor Soft
   Tissue Injury" by a superficial abrasion of the left forearm, "Chest Radiograph" by
   Digital Radiography of the Thorax); and a diagnosis is read against the patient's
   whole chart, because a chronic problem highlighted at a visit coded for the acute
   reason is how a comorbidity is documented. What is left -- a result or an order the
   visit has no record of -- is flagged, not fixed: the value has to be chosen for that
   patient's own case, which `let_the_record_hold_what_its_plan_highlights` does by hand.

Fix policy: only (2) has one unambiguous, mechanically correct value (the plan) and
is auto-fixed when the audit is run with --fix, and left alone otherwise. Everything else needs
clinical/narrative judgment to correct -- not simply overwritten -- so it's flagged with counts and full detail (--report) for a
follow-up qualitative pass instead of guessed at here.

Usage:
    python src/sampling/audit_emr_content.py [--fix] [--report PATH] [--examples N]
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.emr_store import load_emr, save_emr
from data.patients_store import load_patients
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.conversation import (
    _condition_name_demographic_issue as _explicit_name_demographic_issue,
    _MALE_ONLY_KEYWORDS,
    _MATERNAL_KEYWORDS_UNCONDITIONAL,
    _MATERNAL_PLAUSIBLE_AGE_RANGE,
    _PREGNANCY_KEYWORDS,
)

# Chapter XXII, U00-U85, "codes for special purposes", was unused when this pattern was written
# and is not now: U07.1 is the WHO code for COVID-19, which nineteen diagnoses here carry.
_ICD10_RE = re.compile(r"^[A-Z][0-9][0-9AB](\.[0-9A-TV-Z]{1,4})?$", re.IGNORECASE)
_DAYS_PER_YEAR = 365.25

_SOAP_KEYS = {"subjective", "objective", "assessment", "plan"}
_INPATIENT_ICU_KEYS = {"reason", "daily_notes", "assessment", "observations"}  # operative_log optional
_DISCHARGE_KEYS = {"admission_diagnosis", "discharge_diagnosis", "hospital_course_narrative",
                    "discharge_condition", "post_discharge_plan"}

_NOTE_TYPE_EXPECTED_KEYS = {
    "Outpatient SOAP Note (Fresh/Outpatient visits)": _SOAP_KEYS,
    "Inpatient Note": _INPATIENT_ICU_KEYS,
    "ICU Daily Progress Note": _INPATIENT_ICU_KEYS,
    "Surgical / Operative Procedure Note": _INPATIENT_ICU_KEYS,
    "Hospital Discharge Summary": _DISCHARGE_KEYS,
}

# care_setting -> note_types that are outright wrong for it (EMR_ENCOUNTER_NOTE_PROMPT's
# own Requirement 1: Outpatient/ED-discharge -> SOAP; Inpatient -> Inpatient Note (unless
# this entry IS the discharge); ICU -> ICU note; Surgical -> Surgical note; a Discharge
# Summary is valid under ANY setting since it's the closing entry of a stay, so it's
# deliberately never listed as implausible below).
_IMPLAUSIBLE_NOTE_TYPES_FOR_SETTING = {
    "Outpatient Clinic": {"Inpatient Note", "ICU Daily Progress Note", "Surgical / Operative Procedure Note"},
    # An Inpatient Note is deliberately absent here. Requirement 1's "ED-discharge -> SOAP" is
    # about a patient sent home from the Emergency Department; fifty-one of these are three and
    # four day stays, charted over days one to four, of patients who arrived there and were
    # admitted, and an Inpatient Note is the shape that stay is written in.
    "Emergency Department": {"ICU Daily Progress Note", "Surgical / Operative Procedure Note"},
    "Inpatient Ward": {"ICU Daily Progress Note", "Surgical / Operative Procedure Note"},
    "ICU / Intensive Care": {"Inpatient Note", "Surgical / Operative Procedure Note"},
    "Surgical Inpatient Ward / Operating Room": {"Inpatient Note", "ICU Daily Progress Note"},
}

_VITALS_BOUNDS = {  # (min, max), deliberately generous -- catches only physiologically impossible values
    "PR": (20, 250),
    "RR": (4, 100),
    "Temp_celsius": (25.0, 44.0),
    "oxygen_saturation_pct": (40, 100),
    "weight_kg": (0.3, 300),
    "height_cm": (25, 250),
    "muac_cm": (3, 60),
    "head_cm": (20, 70),
}

_METADATA_PLAN_FIELDS = [
    ("setting", "care_setting"),
    ("severity", "severity"),
    ("acuity", "acuity"),
    ("is_condition_related", "is_condition_related"),
    ("linked_condition", "linked_condition"),
    ("date_offset", "planned_date_offset"),
]


def diagnosis_demographic_issue(name: str, age: float, sex: str) -> Optional[str]:
    """Category-independent demographic plausibility for one diagnosis/condition name.
    An EMR diagnosis has no 'category' the way a session segment does, so this applies
    sampling.conversation's keyword + explicit-name rules directly and unconditionally
    -- exactly the gap that module's own comments describe finding real bugs from
    (a condition filed under an unrelated category silently skipping the category-gated
    keyword check)."""
    lname = name.lower()
    if any(k in lname for k in _MATERNAL_KEYWORDS_UNCONDITIONAL) and sex != "F":
        return f"maternal/reproductive-health-specific diagnosis on a {sex} patient"
    if any(k in lname for k in _PREGNANCY_KEYWORDS) and sex == "F" and not (
            _MATERNAL_PLAUSIBLE_AGE_RANGE[0] <= age <= _MATERNAL_PLAUSIBLE_AGE_RANGE[1]):
        return f"maternal/pregnancy-specific diagnosis implausible at age {age}"
    if any(k in lname for k in _MALE_ONLY_KEYWORDS) and sex != "M":
        return f"male-specific diagnosis on a {sex} patient"
    return _explicit_name_demographic_issue(name, age, sex)


def check_coverage(expected_n: int, events: List[Dict[str, Any]],
                   planned: Iterable[int]) -> Optional[str]:
    """Whether a record holds the visits it says it holds, numbered as its plan numbers them.

    Against the plan's own numbering rather than one to N. Three hundred and ninety-three records
    number their visits with gaps -- a repair pass that removed a visit left the rest numbered as
    they were -- and every one of them holds exactly as many events as it expects. A gap is how
    this corpus records a visit that went away, so what is worth checking is that the chart and
    the plan name the same visits, and that there are as many of them as the record says.

    Args:
        expected_n: How many encounters the record says it has.
        events: The record's whole chart.
        planned: The event indices its plan's timeline names.

    Returns:
        What disagrees, or `None` when nothing does.
    """
    indices = [e["metadata"]["event_index"] for e in events]
    actual, expected = set(indices), set(planned)
    problems = []
    if len(indices) != len(actual):
        problems.append("duplicate event_index values present")
    if len(actual) != expected_n:
        problems.append(f"{len(actual)} events against an expected {expected_n}")
    missing, extra = sorted(expected - actual), sorted(actual - expected)
    if missing:
        problems.append(f"event_index {missing} planned but not charted")
    if extra:
        problems.append(f"event_index {extra} charted but not planned")
    return "; ".join(problems) if problems else None


def check_plan_monotonic(timeline: List[Dict[str, Any]]) -> Optional[str]:
    days = sorted(
        ((item["event_index"], parse_date_offset_days_ago(item["planned_date_offset"])) for item in timeline),
        key=lambda x: x[0],
    )
    days = [(idx, d) for idx, d in days if d is not None]
    for (idx1, d1), (idx2, d2) in zip(days, days[1:]):
        if d2 > d1:
            return (f"event_index {idx2} ({d2:.0f}d ago) is further in the past than "
                     f"event_index {idx1} ({d1:.0f}d ago) despite a higher index")
    return None


def check_metadata_drift(meta: Dict[str, Any], plan_item: Dict[str, Any]) -> List[tuple]:
    """Returns (field, wrong_value, correct_value) for every MetadataEvent field that
    drifted from the EncounterPlanItem it should have been assembled from verbatim."""
    return [
        (meta_field, meta.get(meta_field), plan_item.get(plan_field))
        for meta_field, plan_field in _METADATA_PLAN_FIELDS
        if meta.get(meta_field) != plan_item.get(plan_field)
    ]


def age_at(event: Dict[str, Any], age_now: float) -> float:
    """The patient's age on the day of one visit, which for an infant is not their age now.

    A neonatal diagnosis is read against the age it was made at. PT000019 is fifty-five days old
    today and was twenty-five days old at the visit that diagnosed a neonatal fever; nine
    diagnoses in five infants were flagged for being older than they were.

    Args:
        event: One visit, read for how long ago it was.
        age_now: The patient's age as the record holds it.

    Returns:
        The age at that visit, never below zero.
    """
    days_ago = parse_date_offset_days_ago(event["metadata"].get("date_offset") or "") or 0.0
    return max(0.0, age_now - days_ago / _DAYS_PER_YEAR)


def check_diagnoses_demographics(diagnoses: List[Dict[str, Any]], linked_condition: Optional[str],
                                  age: float, sex: str) -> List[str]:
    issues = [
        f"diagnosis '{dx['name']}': {issue}"
        for dx in diagnoses
        if (issue := diagnosis_demographic_issue(dx["name"], age, sex))
    ]
    if linked_condition and (issue := diagnosis_demographic_issue(linked_condition, age, sex)):
        issues.append(f"linked_condition '{linked_condition}': {issue}")
    return issues


def check_vitals(vitals: Optional[Dict[str, Any]]) -> List[str]:
    if not vitals:
        return []
    issues = [
        f"{field}={vitals[field]} outside plausible [{lo}, {hi}]"
        for field, (lo, hi) in _VITALS_BOUNDS.items()
        if vitals.get(field) is not None and not (lo <= vitals[field] <= hi)
    ]
    bp = vitals.get("BP")
    if bp:
        m = re.match(r"^\s*(\d+)\s*/\s*(\d+)\s*$", bp)
        if not m:
            issues.append(f"BP='{bp}' not in 'SYS/DIA' format")
        elif not (40 <= int(m.group(1)) <= 300 and 20 <= int(m.group(2)) <= 200 and int(m.group(2)) < int(m.group(1))):
            issues.append(f"BP='{bp}' physiologically implausible")
    return issues


def check_note_shape(note_type: str, note_body: Dict[str, Any], care_setting: str) -> List[str]:
    issues = []
    expected_keys = _NOTE_TYPE_EXPECTED_KEYS.get(note_type)
    if expected_keys is None:
        issues.append(f"unrecognized note_type '{note_type}'")
    else:
        missing = expected_keys - {k for k, v in note_body.items() if v not in (None, "")}
        if missing:
            issues.append(f"note_type '{note_type}' missing expected field(s) {sorted(missing)}")
    if note_type == "Surgical / Operative Procedure Note" and not note_body.get("operative_log"):
        issues.append("Surgical note_type but operative_log is empty")
    if note_type in _IMPLAUSIBLE_NOTE_TYPES_FOR_SETTING.get(care_setting, set()):
        issues.append(f"note_type '{note_type}' implausible for care_setting '{care_setting}'")
    return issues


def check_icd10_format(diagnoses: List[Dict[str, Any]]) -> List[str]:
    return [
        f"diagnosis '{dx['name']}' has malformed ICD-10 code '{dx.get('icd10_code')}'"
        for dx in diagnoses if not _ICD10_RE.match(dx.get("icd10_code") or "")
    ]


# A word a highlight and a result can be matched on. Letters only, four or more, loses every label
# this corpus writes as an abbreviation with a digit in it or without one: HbA1c, CRP, INR, BNP,
# ABG, CBC. Three hundred and seventy-one headers naming an HbA1c were reported as having no
# matching panel beside a panel that measures one, because "HbA1c" yields no token at all.
_A_WORD_WORTH_MATCHING = re.compile(r"[a-z][a-z0-9]{2,}")
# Where a study says what it found. Reading only the site and the description missed eleven
# highlights whose exact words were the study's own clinical_impression.
_WHAT_A_STUDY_IS_WRITTEN_WITH = ("modality", "anatomical_site", "view", "description",
                                 "clinical_impression", "impression", "result", "indication")


def _tokens(text: str) -> set:
    """Every word of a label that a highlight and a result can be matched on."""
    return set(_A_WORD_WORTH_MATCHING.findall(text.lower()))


# A highlight stating a condition, an alternative or a piece of advice does not claim the thing
# was done, so a chart without it is not drift. Three in four reported highlights read this way:
# "Chest X-ray only if pneumonia cannot be clinically excluded", "Bone density (DEXA) not
# necessarily repeated at every visit", "antibiotic per local resistance pattern".
_A_HIGHLIGHT_THAT_PROMISES_NOTHING = re.compile(
    r"\b(?:if|unless|whether|consider\w*|should|may|might|would|optional|option|advis\w*|"
    r"counsel\w*|discuss\w*|educat\w*|arrange\w*|refer\w*|review\w*|monitor\w*|await\w*|"
    r"pending|prn|needed|required|indicated|necessarily|routinely|appropriate|per|e\.g\.|"
    r"continue|continued|ongoing|previously|established|maintain\w*|titrat\w*|avoid\w*|"
    r"identification|hold|stop|withhold|discontinu\w*|cease\w*|consult\w*|possible|"
    r"prepar\w*|not)\b", re.I)

# What the plan writes where the note names the member it picked. A highlight names a CLASS --
# "Intravenous loop diuretic" -- and the chart names furosemide, so matching on words alone
# reports every one of them. Each family is keyed on the words a highlight spells the class with,
# all of which must be present, and holds the stems the corpus's own drug names use for it.
_THE_DRUGS_A_CLASS_IS_WRITTEN_WITH: Dict[tuple, tuple] = {
    ("loop", "diuretic"): ("furosemide", "bumetanide", "torasemide", "torsemide"),
    ("diuretic",): ("furosemide", "hydrochlorothiazide", "spironolactone", "indapamide"),
    ("nsaid",): ("ibuprofen", "diclofenac", "naproxen", "aspirin", "indomethacin"),
    ("analgesi",): ("paracetamol", "acetaminophen", "ibuprofen", "diclofenac", "morphine",
                    "tramadol", "codeine", "naproxen", "aspirin"),
    ("antipyretic",): ("paracetamol", "acetaminophen", "ibuprofen"),
    ("crystalloid",): ("sodium chloride", "saline", "ringer", "hartmann"),
    ("isotonic",): ("sodium chloride", "saline", "ringer", "hartmann"),
    ("fluid",): ("sodium chloride", "saline", "ringer", "hartmann", "dextrose",
                 "rehydration", "oxygen"),
    ("topical", "corticosteroid"): ("hydrocortisone", "betamethasone", "clobetasol",
                                    "mometasone", "tacrolimus"),
    ("corticosteroid",): ("prednisolone", "prednisone", "dexamethasone", "hydrocortisone",
                          "methylprednisolone", "betamethasone", "beclometasone"),
    ("steroid",): ("prednisolone", "prednisone", "dexamethasone", "hydrocortisone",
                   "methylprednisolone", "betamethasone", "beclometasone"),
    ("antihistamine",): ("cetirizine", "loratadine", "chlorphenamine", "promethazine",
                         "hydroxyzine"),
    ("proton",): ("omeprazole", "pantoprazole", "lansoprazole", "esomeprazole"),
    ("blocker",): ("ranitidine", "famotidine", "cimetidine", "metoprolol", "bisoprolol",
                   "carvedilol", "propranolol", "atenolol", "labetalol", "diltiazem",
                   "verapamil", "amlodipine", "nifedipine", "losartan", "valsartan",
                   "tamsulosin"),
    ("antihypertensive",): ("amlodipine", "nifedipine", "lisinopril", "enalapril", "captopril",
                            "ramipril", "losartan", "valsartan", "labetalol", "hydralazine",
                            "methyldopa", "bisoprolol", "carvedilol", "propranolol",
                            "metoprolol", "hydrochlorothiazide", "nitrate", "glyceryl"),
    ("rate", "control"): ("metoprolol", "bisoprolol", "carvedilol", "propranolol", "atenolol",
                          "diltiazem", "verapamil", "digoxin"),
    ("renoprotective",): ("lisinopril", "enalapril", "captopril", "ramipril", "losartan",
                          "valsartan"),
    ("inhibitor",): ("lisinopril", "enalapril", "captopril", "ramipril", "omeprazole",
                     "pantoprazole", "dolutegravir", "atorvastatin", "simvastatin"),
    ("antibiotic",): ("cillin", "cef", "ceph", "cycline", "mycin", "oxacin", "metronidazole",
                      "cotrimoxazole", "chloramphenicol", "nitrofurantoin", "gentamicin",
                      "meropenem", "clindamycin", "linezolid", "vancomycin", "mupirocin"),
    ("antimicrobial",): ("cillin", "cef", "ceph", "cycline", "mycin", "oxacin",
                         "metronidazole", "cotrimoxazole", "nitrofurantoin", "mupirocin"),
    ("antiretroviral",): ("tenofovir", "lamivudine", "dolutegravir", "efavirenz",
                          "emtricitabine", "abacavir", "zidovudine", "nevirapine",
                          "atazanavir", "lopinavir", "ritonavir"),
    ("antimalarial",): ("artemether", "lumefantrine", "artesunate", "quinine",
                        "dihydroartemisinin"),
    ("anticonvulsant",): ("carbamazepine", "levetiracetam", "phenytoin", "valproate",
                          "lamotrigine", "diazepam", "lorazepam", "phenobarbital",
                          "midazolam", "topiramate"),
    ("antiepileptic",): ("carbamazepine", "levetiracetam", "phenytoin", "valproate",
                         "lamotrigine", "phenobarbital", "topiramate"),
    ("benzodiazepine",): ("diazepam", "lorazepam", "midazolam", "chlordiazepoxide"),
    ("bronchodilator",): ("salbutamol", "ipratropium", "formoterol", "salmeterol",
                          "aminophylline"),
    ("anticoagul",): ("warfarin", "enoxaparin", "heparin", "apixaban", "rivaroxaban",
                      "dabigatran"),
    ("antiplatelet",): ("aspirin", "clopidogrel", "ticagrelor"),
    ("statin",): ("atorvastatin", "simvastatin", "rosuvastatin", "pravastatin"),
    ("lipid",): ("atorvastatin", "simvastatin", "rosuvastatin", "fenofibrate"),
    ("hypoglycemic",): ("metformin", "glibenclamide", "gliclazide", "glimepiride", "insulin",
                        "empagliflozin", "sitagliptin"),
    ("hypoglycaemic",): ("metformin", "glibenclamide", "gliclazide", "glimepiride", "insulin"),
    ("antiemetic",): ("ondansetron", "metoclopramide", "promethazine", "domperidone"),
    ("enzyme", "replacement"): ("pancrelipase", "pancreatin"),
    ("iron",): ("ferrous", "iron"),
    ("laxative",): ("lactulose", "bisacodyl", "senna", "polyethylene"),
    ("antifungal",): ("fluconazole", "nystatin", "clotrimazole", "amphotericin", "griseofulvin"),
    ("antiviral",): ("aciclovir", "acyclovir", "oseltamivir", "sofosbuvir", "daclatasvir",
                     "tenofovir", "entecavir"),
    ("vaccin",): ("toxoid", "vaccine"),
    ("transfus",): ("red blood cells", "platelet", "plasma", "whole blood"),
    ("glucocorticoid",): ("prednisolone", "prednisone", "dexamethasone", "hydrocortisone",
                          "methylprednisolone"),
    ("seizure",): ("carbamazepine", "levetiracetam", "phenytoin", "valproate", "lamotrigine",
                   "diazepam", "lorazepam", "phenobarbital", "midazolam", "topiramate"),
    ("tmp",): ("cotrimoxazole", "trimethoprim", "sulfamethoxazole"),
    ("ivig",): ("immunoglobulin",),
    ("saline",): ("sodium chloride", "saline", "nacl"),
    ("acetaminophen",): ("paracetamol", "acetaminophen"),
    ("paracetamol",): ("paracetamol", "acetaminophen"),
}

# A highlight naming a procedure, a device or a whole course of care does not name a drug, so the
# medications list is the wrong place to look for it: oxygen, dialysis, ventilation, nebulisation
# and "supportive care" account for eighty-five of the reported medication highlights.
_AN_INTERVENTION_RATHER_THAN_A_DRUG = re.compile(
    r"\b(?:oxygen|dialysis|haemodialysis|hemodialysis|ventilation|bipap|cpap|intubat\w*|"
    r"nebulisation|nebulization|catheter\w*|cannula|drain\w*|surg\w*|operat\w*|"
    r"physiotherapy|rehabilitat\w*|testing|screening|care|therapy|nebuli\w*|"
    r"guideline-directed|supportive|symptomatic)\b", re.I)

# What this corpus never files as an imaging study. Its three thousand two hundred and forty-five
# studies are radiographs, ultrasound, CT, MRI and endoscopy only, so a highlight naming a trace
# or an echocardiogram is in the wrong category rather than missing from the record.
_A_STUDY_THE_CORPUS_FILES_ELSEWHERE = re.compile(
    r"\b(?:ecg|ekg|electrocardiogra\w*|echocardiogra\w*|echo|spirometry|"
    r"peak expiratory flow)\b", re.I)
# What a lab panel does not measure. A bedside reading and a radiology study are both results, but
# neither is a specimen sent to a laboratory, so lab_results is the wrong place to look for them.
_A_RESULT_NO_LABORATORY_REPORTS = re.compile(
    r"\b(?:peak expiratory flow|urine output|ecg|ekg|electrocardiogra\w*|echocardiogra\w*|"
    r"radiograph\w*|angiogra\w*|ultrasound|ultrasonogra\w*|tomogra\w*|"
    r"x[\u2010\u2011-]?ray|mri|\bct\b|endoscopy|biopsy)\b", re.I)

# What a finding named in prose is measured by. A lab highlight may state the result rather than
# the test -- "CRP markedly elevated", "Metabolic acidosis (anion gap elevated)" -- and the panel
# names the analyte, so the two share no word at all.
_THE_ANALYTES_A_FINDING_NAMES: Dict[tuple, tuple] = {
    ("crp",): ("c-reactive", "crp", "reactive protein"),
    ("ammonia",): ("ammonia", "nh3"),
    ("anion", "gap"): ("bicarbonate", "chloride", "sodium", "anion", "hco3"),
    ("metabolic", "acidosis"): ("bicarbonate", "hco3", "ph", "base excess", "lactate"),
    ("renal", "function"): ("creatinine", "urea", "egfr", "filtration"),
    ("electrolyte",): ("sodium", "potassium", "chloride", "bicarbonate", "magnesium",
                       "calcium", "phosphate"),
    ("liver", "function"): ("alt", "ast", "bilirubin", "alkaline", "albumin",
                            "transaminase", "ggt"),
    ("inflammatory", "marker"): ("c-reactive", "crp", "esr", "procalcitonin", "sedimentation"),
    ("blood", "count"): ("haemoglobin", "hemoglobin", "white", "platelet", "neutrophil",
                         "lymphocyte", "haematocrit", "hematocrit", "red blood"),
    ("glycaemic",): ("glucose", "hba1c", "glycated"),
    ("glycemic",): ("glucose", "hba1c", "glycated"),
    ("thyroid",): ("tsh", "thyroxine", "triiodothyronine", "free t4", "free t3"),
    ("coagulation",): ("inr", "prothrombin", "aptt", "fibrinogen", "platelet"),
    ("acidosis",): ("bicarbonate", "hco3", "ph", "base excess", "lactate"),
    ("viral", "load"): ("hiv rna", "viral load", "rna"),
    ("culture",): ("culture", "sensitivity", "gram", "growth"),
    ("urinalysis",): ("urine", "dipstick", "protein", "leukocyte", "nitrite"),
    ("microscopy",): ("urine", "microscopy", "leukocyte", "leucocyte", "pus"),
    ("pyuria",): ("urine", "leukocyte", "leucocyte", "pus", "nitrite"),
    ("hba1c",): ("hba1c", "hemoglobin a1c", "haemoglobin a1c", "glycated"),
    ("bun",): ("urea", "bun", "nitrogen"),
    ("inr",): ("inr", "prothrombin", "coagulation"),
    ("tsh",): ("tsh", "thyroid", "thyrotropin", "thyroid-stimulating"),
    ("cbc",): ("full blood count", "complete blood count", "haemoglobin", "hemoglobin",
               "platelet", "white"),
    ("hemoglobin",): ("haemoglobin", "hemoglobin"),
    ("haemoglobin",): ("haemoglobin", "hemoglobin"),
    ("anemia",): ("haemoglobin", "hemoglobin", "haematocrit", "hematocrit"),
    ("anaemia",): ("haemoglobin", "hemoglobin", "haematocrit", "hematocrit"),
    ("leukocytosis",): ("white", "leukocyte", "leucocyte", "neutrophil"),
    ("leucocytosis",): ("white", "leukocyte", "leucocyte", "neutrophil"),
    ("neutrophilia",): ("neutrophil", "white"),
    ("thrombocytopenia",): ("platelet",),
    ("thrombocytopaenia",): ("platelet",),
    ("kalemia",): ("potassium",),
    ("kalaemia",): ("potassium",),
    ("natremia",): ("sodium",),
    ("natraemia",): ("sodium",),
    ("calcemia",): ("calcium",),
    ("calcaemia",): ("calcium",),
    ("glycemia",): ("glucose",),
    ("glycaemia",): ("glucose",),
    ("uremia",): ("urea", "creatinine"),
    ("uraemia",): ("urea", "creatinine"),
    ("dimer",): ("dimer",),
    ("troponin",): ("troponin", "cardiac"),
    ("transaminitis",): ("alt", "ast", "transaminase"),
    ("hyperbilirubinemia",): ("bilirubin",),
    ("hyperbilirubinaemia",): ("bilirubin",),
    ("parasitaemia",): ("parasite", "malaria", "film", "smear"),
    ("parasitemia",): ("parasite", "malaria", "film", "smear"),
    ("ast",): ("aspartate", "transaminase", "aminotransferase"),
    ("alt",): ("alanine", "transaminase", "aminotransferase"),
    ("ggt",): ("gamma", "glutamyl"),
    ("alp",): ("alkaline", "phosphatase"),
    ("ldh",): ("lactate dehydrogenase",),
    ("transaminase",): ("aspartate", "alanine", "aminotransferase"),
    ("enzyme",): ("aspartate", "alanine", "aminotransferase", "alkaline", "phosphatase",
                  "bilirubin", "albumin"),
    ("egfr",): ("glomerular", "filtration"),
    ("wbc",): ("white", "leukocyte", "leucocyte", "neutrophil"),
    ("lymphopenia",): ("lymphocyte",),
    ("lymphopaenia",): ("lymphocyte",),
    ("leukopenia",): ("white", "leukocyte", "leucocyte"),
    ("leucopenia",): ("white", "leukocyte", "leucocyte"),
    ("proteinuria",): ("protein", "urine", "albumin"),
    ("hydroxybutyrate",): ("ketone", "hydroxybutyrate"),
    ("ketonuria",): ("ketone", "urine"),
    ("igra",): ("igra", "interferon", "quantiferon", "tuberculosis"),
    ("crossmatch",): ("blood group", "crossmatch", "grouping"),
    ("drug", "screen"): ("drug screen", "toxicology", "urine"),
    ("metabolic", "panel"): ("sodium", "potassium", "chloride", "bicarbonate", "urea",
                             "creatinine", "glucose"),
    ("platelet",): ("platelet",),
}

# The short labels the word pattern above cannot see. A token needs three letters, so "pH 6.74"
# yields no word at all and "PT prolonged" yields only "prolonged", leaving the blood gas and the
# coagulation screen beside them unread -- 122 highlights write a measurement this way. Each is
# keyed on the label as the plan writes it and holds the words the record names the measurement
# with, matched whole so that "CK" is not read inside "neck". "K" is deliberately absent: the one
# medication highlight writing it means vitamin K, which potassium would wrongly excuse.
_WHAT_A_SHORT_LABEL_IS_MEASURED_BY: Dict[str, tuple] = {
    "ph": ("blood gas", "base excess", "urinalysis", "dipstick"),
    "pt": ("prothrombin", "coagulation"),
    "hb": ("haemoglobin", "hemoglobin"),
    "ck": ("ck", "creatine kinase"),
    "na": ("sodium",),
    "cl": ("chloride",),
}

# What a study highlight may name instead of the words the record writes the study with. The
# record files a chest film as Digital Radiography of the Thorax, so the two share no word at all.
_THE_STUDIES_A_CLASS_IS_WRITTEN_WITH: Dict[tuple, tuple] = {
    ("chest", "radiograph"): ("thorax", "chest"),
    ("chest", "ray"): ("thorax", "chest"),
    ("chest", "film"): ("thorax", "chest"),
}
_WHAT_A_STUDY_HIGHLIGHT_MAY_NAME = {**_THE_ANALYTES_A_FINDING_NAMES,
                                    **_THE_STUDIES_A_CLASS_IS_WRITTEN_WITH}

# What the plan writes where the chart codes the condition it picked. A highlight names a CLASS --
# "Minor Soft Tissue Injury" -- and the chart codes a superficial abrasion of the left forearm, so
# the two share no word. Keyed like the drug classes, on the words the highlight spells the class
# with, and holding the stems the corpus's own diagnoses use for it.
_THE_DIAGNOSES_A_CLASS_IS_WRITTEN_WITH: Dict[tuple, tuple] = {
    ("soft", "tissue"): ("abrasion", "contusion", "laceration", "bruis", "sprain", "strain",
                         "haematoma", "hematoma", "wound"),
    ("fall", "injury"): ("abrasion", "contusion", "laceration", "fracture", "bruis", "wound",
                         "head injury"),
    ("dyslipid",): ("hyperlipid", "cholesterol", "triglyceride", "lipid"),
    ("urinary", "tract", "infection"): ("cystitis", "pyelonephritis", "urethritis", "uti",
                                        "bacteriuria"),
    ("thyroid", "storm"): ("thyrotoxicosis", "hyperthyroid", "graves"),
    ("amputee",): ("amputation", "absence of lower limb", "stump"),
}


def _the_members_a_class_names(highlight: str, families: Dict[tuple, tuple]) -> set:
    """Every recorded name the classes a highlight uses can be written with."""
    words = _tokens(highlight)
    named = set()
    for key, members in families.items():
        if all(any(part in word for word in words) for part in key):
            named.update(members)
    return named


def _the_chart_records_it(highlight: str, recorded: str, families: Dict[tuple, tuple]) -> bool:
    """Whether what a highlight names is in the text the record writes it with.

    Args:
        highlight: One `key_highlights` entry.
        recorded: The names the chart gives the things of that category.
        families: The classes a highlight may name instead of a member, by the words it uses.

    Returns:
        Whether the record holds the thing, by its own name or as a member of a class named.
    """
    written = recorded.lower()
    if _tokens(highlight) & _tokens(recorded):
        return True
    if _a_short_label_is_measured_in(highlight, written):
        return True
    return any(member in written for member in _the_members_a_class_names(highlight, families))


def _a_short_label_is_measured_in(highlight: str, written: str) -> bool:
    """Whether a highlight's one- or two-letter label names something the record measures.

    Args:
        highlight: One `key_highlights` entry.
        written: The names the record gives the things of that category, lowercased.

    Returns:
        Whether the record measures what a short label in the highlight names.
    """
    for label, measured in _WHAT_A_SHORT_LABEL_IS_MEASURED_BY.items():
        if not re.search(rf"\b{label}\b", highlight, re.I):
            continue
        if any(re.search(rf"\b{re.escape(name)}\b", written) for name in measured):
            return True
    return False


def _the_diagnoses_the_chart_has_nowhere(key_highlights: Dict[str, List[str]],
                                         chart_diagnoses: str) -> List[str]:
    """Every highlighted diagnosis the patient's whole chart does not name.

    A chronic problem highlighted at a visit coded for the acute reason is how this corpus
    documents a comorbidity, so one visit's coded list is the wrong thing to read it against.
    """
    return [f"diagnosis_highlight '{hl}' names a diagnosis the chart has nowhere"
            for hl in key_highlights.get("diagnosis_highlights", [])
            if not _the_chart_records_it(hl, chart_diagnoses,
                                         _THE_DIAGNOSES_A_CLASS_IS_WRITTEN_WITH)]


def _the_drugs_the_visit_did_not_order(key_highlights: Dict[str, List[str]],
                                       event: Dict[str, Any]) -> List[str]:
    """Every highlighted drug the visit has no order for, by its name or by its class."""
    drugs = " ".join(m["drug_name"] for m in event.get("medications", []))
    return [f"medication_highlight '{hl}' has no matching medications entry"
            for hl in key_highlights.get("medication_highlights", [])
            if not _A_HIGHLIGHT_THAT_PROMISES_NOTHING.search(hl)
            and not _AN_INTERVENTION_RATHER_THAN_A_DRUG.search(hl)
            and not _the_chart_records_it(hl, drugs, _THE_DRUGS_A_CLASS_IS_WRITTEN_WITH)]


def _the_panels_the_visit_did_not_run(key_highlights: Dict[str, List[str]],
                                      event: Dict[str, Any]) -> List[str]:
    """Every highlighted result no panel of the visit measures."""
    labs = " ".join(r["panel_name"] + " " + " ".join(m["name"] for m in r["metrics"])
                    for r in event.get("lab_results", []))
    return [f"lab_highlight '{hl}' has no matching lab_results entry"
            for hl in key_highlights.get("lab_highlights", [])
            if not _A_HIGHLIGHT_THAT_PROMISES_NOTHING.search(hl)
            and not _A_RESULT_NO_LABORATORY_REPORTS.search(hl)
            and not _the_chart_records_it(hl, labs, _THE_ANALYTES_A_FINDING_NAMES)]


def _the_studies_a_visit_is_written_with(event: Dict[str, Any]) -> str:
    """Every study one visit records, wherever it files them.

    Forty-eight radiology reports are filed as lab panels rather than imaging records -- nineteen
    of them named "Chest X-ray" -- so reading the imaging block alone misses the film the highlight
    is asking after.

    Args:
        event: One visit.

    Returns:
        The names and findings of its studies, in one string.
    """
    written = [" ".join(str(study.get(field) or "") for field in _WHAT_A_STUDY_IS_WRITTEN_WITH)
               for study in event.get("imaging_results", [])]
    written += [panel["panel_name"] for panel in event.get("lab_results", [])
                if _A_RESULT_NO_LABORATORY_REPORTS.search(panel["panel_name"])]
    return " ".join(written)


def _the_studies_the_visit_did_not_take(key_highlights: Dict[str, List[str]],
                                        event: Dict[str, Any]) -> List[str]:
    """Every highlighted study the visit has no imaging record of."""
    imaging = _the_studies_a_visit_is_written_with(event)
    return [f"imaging_highlight '{hl}' has no matching imaging_results entry"
            for hl in key_highlights.get("imaging_highlights", [])
            if not _A_HIGHLIGHT_THAT_PROMISES_NOTHING.search(hl)
            and not _A_STUDY_THE_CORPUS_FILES_ELSEWHERE.search(hl)
            and not _the_chart_records_it(hl, imaging, _WHAT_A_STUDY_HIGHLIGHT_MAY_NAME)]


def check_key_highlights(key_highlights: Dict[str, List[str]], event: Dict[str, Any],
                         chart_diagnoses: str) -> List[str]:
    """Every `key_highlights` entry naming something the record has nowhere.

    Args:
        key_highlights: The plan item's highlights.
        event: The visit the plan item was expanded into.
        chart_diagnoses: Every diagnosis the patient's chart names, in one string.

    Returns:
        One message per highlight the record cannot account for.
    """
    issues = _the_diagnoses_the_chart_has_nowhere(key_highlights, chart_diagnoses)
    if key_highlights.get("vitals_highlights") and not event.get("vitals"):
        issues.append("vitals_highlights non-empty but vitals is null")
    return (issues + _the_panels_the_visit_did_not_run(key_highlights, event)
            + _the_studies_the_visit_did_not_take(key_highlights, event)
            + _the_drugs_the_visit_did_not_order(key_highlights, event))


def audit_and_fix(patients: List[Dict[str, Any]], emr_by_mrn: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    counts: Counter = Counter()
    changelog: List[str] = []
    flagged: Dict[str, List[str]] = defaultdict(list)

    for patient in patients:
        mrn_no = patient["mrn_no"]
        age, sex = patient["age"], patient["sex"]
        timeline_by_index = {item["event_index"]: item for item in patient.get("expected_event_timeline", [])}
        events = emr_by_mrn.get(mrn_no, [])
        chart_diagnoses = " ".join(dx["name"] for event in events
                                   for dx in event["metadata"]["diagnoses"])

        cov_issue = check_coverage(patient.get("expected_num_encounters", 0), events,
                                   timeline_by_index)
        if cov_issue:
            counts["coverage_mismatch"] += 1
            flagged[mrn_no].append(f"coverage: {cov_issue}")

        mono_issue = check_plan_monotonic(patient.get("expected_event_timeline", []))
        if mono_issue:
            counts["plan_not_monotonic"] += 1
            flagged[mrn_no].append(f"plan monotonicity: {mono_issue}")

        for event in events:
            meta = event["metadata"]
            idx = meta["event_index"]
            loc = f"{mrn_no}#{idx}"
            plan_item = timeline_by_index.get(idx)

            if plan_item is not None:
                for field, wrong, correct in check_metadata_drift(meta, plan_item):
                    changelog.append(f"{loc}: metadata.{field} {wrong!r} -> {correct!r} (plan is authoritative)")
                    meta[field] = correct
                    counts["metadata_drift_fixed"] += 1
            else:
                counts["event_with_no_plan_item"] += 1
                flagged[mrn_no].append(f"{loc}: no matching expected_event_timeline entry for event_index {idx}")

            for issue in check_diagnoses_demographics(
                    meta["diagnoses"], meta.get("linked_condition"), age_at(event, age), sex):
                counts["demographic_implausible_diagnosis"] += 1
                flagged[mrn_no].append(f"{loc}: {issue}")

            for issue in check_vitals(event.get("vitals")):
                counts["vitals_implausible"] += 1
                flagged[mrn_no].append(f"{loc}: vitals {issue}")

            note = event["note"]
            for issue in check_note_shape(note["note_type"], note["note"], meta["setting"]):
                counts["note_shape_issue"] += 1
                flagged[mrn_no].append(f"{loc}: {issue}")

            for issue in check_icd10_format(meta["diagnoses"]):
                counts["icd10_malformed"] += 1
                flagged[mrn_no].append(f"{loc}: {issue}")

            if plan_item is not None:
                for issue in check_key_highlights(plan_item.get("key_highlights", {}), event,
                                                  chart_diagnoses):
                    counts["key_highlight_drift"] += 1
                    flagged[mrn_no].append(f"{loc}: {issue}")

    return {"counts": counts, "changelog": changelog, "flagged": flagged}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fix", action="store_true",
                        help="write the metadata-drift fixes to emr.json; without it the audit only reads")
    parser.add_argument("--dry-run", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--report", type=str, default=None, help="write full flagged-issue detail as JSON to this path")
    parser.add_argument("--examples", type=int, default=8, help="how many example flagged patients to print per category")
    args = parser.parse_args()

    patients = load_patients()
    emr_by_mrn = load_emr()

    n_events = sum(len(v) for v in emr_by_mrn.values())
    print(f"Auditing {len(patients)} patients / {n_events} EMR events...")

    result = audit_and_fix(patients, emr_by_mrn)
    print("\nIssue counts:")
    for k, v in result["counts"].most_common():
        print(f"  {k}: {v}")

    n_flagged_patients = len(result["flagged"])
    n_flagged_items = sum(len(v) for v in result["flagged"].values())
    print(f"\n{n_flagged_patients}/{len(patients)} patients have >=1 flagged (unfixed) issue; {n_flagged_items} flagged items total.")
    print(f"Auto-fixed (metadata-vs-plan drift): {len(result['changelog'])} field(s).")

    if args.examples:
        print(f"\nExample flagged patients (first {args.examples}):")
        for mrn_no, issues in list(result["flagged"].items())[:args.examples]:
            print(f"  {mrn_no}:")
            for line in issues[:5]:
                print(f"    - {line}")
            if len(issues) > 5:
                print(f"    ... and {len(issues) - 5} more")

    if args.report:
        Path(args.report).write_text(json.dumps({
            "counts": dict(result["counts"]),
            "changelog": result["changelog"],
            "flagged": result["flagged"],
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nFull report written to {args.report}")

    if args.dry_run or not args.fix:
        print("\nNot writing data/emr.json; pass --fix to write the drift fixes.")
        return

    if result["changelog"]:
        save_emr(emr_by_mrn)
        print("\nWrote metadata-drift fixes to data/emr.json.")
    else:
        print("\nNo metadata-drift fixes needed -- data/emr.json not rewritten.")


if __name__ == "__main__":
    main()
