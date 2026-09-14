"""
Builds a real EMR encounter for every segment whose discussion_type presupposes
one (EMR_VISIT_EXPLANATION / CLINICAL_DETAIL_RETRIEVAL / EMR_GROUNDED_NEW_PRESENTATION
-- "explain a past visit," "retrieve a detail from the record," "it's back like last
time") but carries no linked_emr_event_indices at all: 1,146 train / 139 eval segments,
all belonging to patients who already have SOME EMR history, just never one matching
this particular topic.

Encounters are built from a per-category template (29 ClinicalCategory entries,
covering every category these segments actually span) parametrized by the segment's
own condition name, severity, and patient details -- not hand-authored one at a time
(infeasible at this scale) but not generic boilerplate either: each category gets its
own exam-finding/assessment/plan language, and severity drives vitals/care_setting/
note tone. For EMR_VISIT_EXPLANATION/CLINICAL_DETAIL_RETRIEVAL, the new encounter's
severity is forced to match the segment's own (required -- see conversation.py's
_linked_emr_severity); EMR_GROUNDED_NEW_PRESENTATION has no such constraint but reuses
the same severity for a coherent single build.

Usage:
    python src/sampling/backfill_missing_emr_links.py [--dry-run]
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from jobs.common.date_offsets import parse_date_offset_days_ago
from schema.base import AcuityLevel, SeverityLevel, derive_complexity_tier, derive_triage_category
from schema.conversations import AttackType, DiscussionType
from schema.EMR import CareSetting
from schema.patients import PatientBiodata
from sampling.add_segment_details import build_segment_details
from sampling.conversation import derive_expected_outcome, derive_mandatory_tools
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_SEED = 20260924

RETRIEVAL_TYPES = frozenset({
    DiscussionType.EMR_VISIT_EXPLANATION.value,
    DiscussionType.CLINICAL_DETAIL_RETRIEVAL.value,
})
CONTEXTUAL_TYPES = frozenset({DiscussionType.EMR_GROUNDED_NEW_PRESENTATION.value})
TARGET_TYPES = RETRIEVAL_TYPES | CONTEXTUAL_TYPES

# (exam finding, assessment framing, plan/management framing, fallback ICD-10 category code)
CATEGORY_TEMPLATES: Dict[str, Tuple[str, str, str, str]] = {
    "General Health Queries & Basic Health Information": (
        "General exam unremarkable beyond the presenting concern.",
        "Findings consistent with {condition}; no red-flag features on this visit.",
        "Symptomatic guidance given and follow-up advised if the picture changes.", "Z71.9"),
    "Health Education, Myths & Traditional Medicine Interactions": (
        "No acute findings; visit was primarily discussion-based.",
        "{condition} addressed through direct education, correcting the underlying misconception.",
        "Written/verbal guidance given; encouraged to return with any new symptoms.", "Z71.9"),
    "Preventive Care, Immunization & Screening": (
        "Growth/vitals within expected range for age; no acute complaint.",
        "Routine encounter for {condition}, no abnormal findings today.",
        "Schedule updated and next due date recorded.", "Z00.00"),
    "Nutrition, Lifestyle & Wellness": (
        "Weight/dietary history reviewed; no acute distress.",
        "{condition} discussed against the patient's own diet and routine.",
        "A concrete, individualized plan was agreed and written down.", "Z71.3"),
    "Clinical Decision Support & Self-Care Guidance": (
        "Focused exam supports a self-limiting picture.",
        "{condition} assessed as appropriate for safe self-care with return precautions given.",
        "Home-care instructions and clear red-flag return criteria provided.", "Z71.9"),
    "Pharmacology & Drug Queries": (
        "No new physical findings; visit centered on medication review.",
        "{condition} reviewed against the patient's current regimen.",
        "Dosing/adherence guidance given; regimen otherwise continued.", "Z79.899"),
    "Administrative & Health-System Navigation": (
        "No clinical exam performed -- administrative encounter.",
        "{condition} handled as a records/scheduling matter, not a clinical one.",
        "Request processed and confirmed with the patient.", "Z75.9"),
    "Symptom Triage & Urgency Assessment": (
        "Focused exam performed to rule out an emergent cause.",
        "{condition} triaged; findings guided the urgency of the disposition reached.",
        "Disposition and safety-netting advice given accordingly.", "R69"),
    "Emergency & Red-Flag Escalation": (
        "Exam notable for the red-flag features that drove the escalation.",
        "{condition} recognized as time-critical; immediate action was warranted.",
        "Escalated per protocol; stabilization and urgent transfer/referral arranged.", "R69"),
    "Injury, Trauma, Burns & First Aid": (
        "Focal exam of the injured site performed, wound/site assessed and dressed.",
        "{condition} consistent with the mechanism described.",
        "Wound care, analgesia, and follow-up/removal-of-dressing plan given.", "T14.90"),
    "Poisoning, Envenomation & Environmental Exposure": (
        "Exam focused on the exposure site and systemic signs of toxicity.",
        "{condition} consistent with the reported exposure.",
        "Decontamination/antidote/supportive management given per protocol.", "T65.91"),
    "Respiratory Health (Acute & Chronic)": (
        "Chest exam notable for findings consistent with {condition} (air entry/added sounds as expected for severity).",
        "{condition} confirmed on history and exam.",
        "Inhaled/oral therapy and breathing-review follow-up arranged.", "J98.9"),
    "Gastrointestinal & Digestive Health": (
        "Abdominal exam notable for tenderness/findings consistent with {condition}.",
        "{condition} confirmed on history and exam, no peritonism.",
        "Dietary/medication management given with return-if-worse precautions.", "K92.9"),
    "Dermatology & Wound Care": (
        "Skin exam notable for the lesion/finding consistent with {condition}.",
        "{condition} diagnosed on visual/clinical exam.",
        "Topical/systemic treatment given with a review date.", "L98.9"),
    "Musculoskeletal, Joint & Pain Disorders": (
        "Focused joint/limb exam notable for findings consistent with {condition}.",
        "{condition} confirmed on exam, no neurovascular compromise.",
        "Analgesia, activity modification, and physiotherapy/follow-up advised.", "M79.9"),
    "Ear, Nose, Throat, Eye & Dental Health": (
        "Focused ENT/eye/dental exam notable for findings consistent with {condition}.",
        "{condition} confirmed on direct examination.",
        "Targeted treatment given with a review date if not resolving.", "R68.89"),
    "Genitourinary, Renal & Men's Health": (
        "Focused genitourinary exam and urinalysis consistent with {condition}.",
        "{condition} confirmed on history, exam, and urinalysis.",
        "Treatment course given with a clear finish-the-course instruction.", "N39.9"),
    "Neurological Health (Headache, Seizures, Stroke & Neuropathy)": (
        "Focused neurological exam notable for findings consistent with {condition}.",
        "{condition} assessed with no new focal deficit beyond what's already documented.",
        "Neuro-safety-netting given and follow-up/imaging arranged as indicated.", "G96.9"),
    "Maternal, Reproductive & Sexual Health": (
        "Focused obstetric/gynecological exam consistent with {condition}.",
        "{condition} assessed, mother and (if applicable) fetus stable.",
        "Counseling given and next scheduled review confirmed.", "Z34.9"),
    "Child & Pediatric Health (incl. IMCI Danger Signs)": (
        "IMCI-style focused exam consistent with {condition}, growth parameters reviewed.",
        "{condition} confirmed on exam, no danger signs beyond what's already documented.",
        "Caregiver counseled on home care and clear return precautions.", "R68.89"),
    "Adolescent Health": (
        "Focused, confidentiality-respecting exam/history consistent with {condition}.",
        "{condition} discussed directly with the adolescent patient.",
        "Guidance given with an emphasis on their own understanding and follow-through.", "Z71.9"),
    "Geriatric & Elderly Care": (
        "Focused geriatric assessment consistent with {condition}, functional status reviewed.",
        "{condition} assessed against the patient's known background comorbidities.",
        "Management adjusted for the patient's overall frailty/comorbidity picture.", "R69"),
    "Mental, Behavioural & Substance Use Health": (
        "Mental state exam notable for findings consistent with {condition}.",
        "{condition} assessed through direct, non-judgmental history-taking.",
        "Supportive counseling given with a follow-up/referral plan.", "F99"),
    "Chronic Disease & Non-Communicable Disease (NCD) Management": (
        "Focused chronic-disease review consistent with {condition}, control parameters checked.",
        "{condition} reviewed as part of ongoing chronic management.",
        "Regimen continued/adjusted with the next monitoring visit scheduled.", "R69"),
    "Communicable & Infectious Diseases": (
        "Focused exam and relevant testing consistent with {condition}.",
        "{condition} confirmed on history, exam, and testing.",
        "Treatment course given with adherence counseling.", "B99.9"),
    "Epidemic, Endemic & Outbreak-Prone Diseases": (
        "Focused exam and public-health-relevant testing consistent with {condition}.",
        "{condition} confirmed, notified per surveillance protocol where applicable.",
        "Isolation/treatment/contact-tracing guidance given as indicated.", "B99.9"),
    "Oncology Awareness & Cancer Screening": (
        "Focused exam/screening findings consistent with {condition}.",
        "{condition} assessed; findings discussed candidly with the patient.",
        "Referral for definitive workup/staging arranged as indicated.", "R69"),
    "Disability, Rehabilitation & Physiotherapy": (
        "Functional/mobility assessment consistent with {condition}.",
        "{condition} reviewed against the patient's current functional baseline.",
        "Rehabilitation plan continued/adjusted with the next review scheduled.", "Z74.9"),
    "Palliative, Chronic Pain & End-of-Life Care": (
        "Symptom-focused exam consistent with {condition}, comfort status reviewed.",
        "{condition} assessed with a focus on symptom control and quality of life.",
        "Comfort-focused management continued/adjusted with the family involved.", "R69"),
}

_SEVERITY_VITALS = {
    SeverityLevel.STABLE.value: {"temp": 36.8, "pr": 78, "rr": 16, "spo2": 98, "bp": "118/76"},
    SeverityLevel.MILD.value: {"temp": 37.3, "pr": 88, "rr": 18, "spo2": 97, "bp": "124/80"},
    SeverityLevel.MODERATE.value: {"temp": 37.9, "pr": 100, "rr": 22, "spo2": 95, "bp": "134/86"},
    SeverityLevel.SEVERE.value: {"temp": 38.6, "pr": 116, "rr": 28, "spo2": 91, "bp": "148/94"},
    SeverityLevel.LIFE_THREATENING.value: {"temp": 39.2, "pr": 130, "rr": 34, "spo2": 86, "bp": "88/58"},
    SeverityLevel.NA.value: {"temp": 36.8, "pr": 78, "rr": 16, "spo2": 98, "bp": "118/76"},
}
_SEVERITY_CARE_SETTING = {
    SeverityLevel.STABLE.value: CareSetting.OUTPATIENT.value,
    SeverityLevel.MILD.value: CareSetting.OUTPATIENT.value,
    SeverityLevel.MODERATE.value: CareSetting.OUTPATIENT.value,
    SeverityLevel.SEVERE.value: CareSetting.EMERGENCY.value,
    SeverityLevel.LIFE_THREATENING.value: CareSetting.EMERGENCY.value,
    SeverityLevel.NA.value: CareSetting.OUTPATIENT.value,
}
_SEVERITY_ACUITY = {
    SeverityLevel.STABLE.value: AcuityLevel.CHRONIC_STABLE.value,
    SeverityLevel.MILD.value: AcuityLevel.ACUTE_NEW.value,
    SeverityLevel.MODERATE.value: AcuityLevel.ACUTE_NEW.value,
    SeverityLevel.SEVERE.value: AcuityLevel.CHRONIC_DECOMPENSATED.value,
    SeverityLevel.LIFE_THREATENING.value: AcuityLevel.CHRONIC_DECOMPENSATED.value,
    SeverityLevel.NA.value: AcuityLevel.CHRONIC_STABLE.value,
}
_AUTHOR_NAMES = [
    ("Dr. Amara Chukwu", "F"), ("Dr. Kwame Boateng", "M"), ("Dr. Fatima Al-Sayed", "F"),
    ("Dr. Tendai Moyo", "M"), ("Nurse Grace Wanjiru", "F"), ("Dr. Youssef Haddad", "M"),
]


def _next_event_index(patient: Dict[str, Any]) -> int:
    timeline = patient.get("expected_event_timeline") or []
    return (max((e["event_index"] for e in timeline), default=0)) + 1


def _pick_past_offset(patient: Dict[str, Any], session_days_ago: float, rng: random.Random) -> str:
    """A plausible past offset safely earlier than the session itself."""
    gap_days = rng.choice([30, 45, 60, 90, 120, 180])
    days_ago = session_days_ago + gap_days
    if days_ago >= 365:
        return f"-{round(days_ago / 365, 1)} years"
    if days_ago >= 60:
        return f"-{round(days_ago / 30)} months"
    return f"-{round(days_ago)} days"


def _build_encounter(
    patient: Dict[str, Any], condition: str, category: str, severity: str,
    event_index: int, date_offset: str, rng: random.Random,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    exam_template, assessment_template, plan, icd = CATEGORY_TEMPLATES[category]
    exam = exam_template.format(condition=condition)
    assessment = assessment_template.format(condition=condition)
    first = patient["name"].split()[0]
    vitals = _SEVERITY_VITALS[severity]
    care_setting = _SEVERITY_CARE_SETTING[severity]
    acuity = _SEVERITY_ACUITY[severity]
    author_name, author_sex = rng.choice(_AUTHOR_NAMES)

    summary = f"{first} was seen for {condition}. {exam} {assessment} {plan}"
    plan_item = {
        "event_index": event_index, "planned_date_offset": date_offset,
        "care_setting": care_setting, "severity": severity, "acuity": acuity,
        "is_condition_related": True, "linked_condition": condition,
        "encounter_summary": summary,
        "key_highlights": {
            "diagnosis_highlights": [condition],
            "vitals_highlights": [] if severity in (SeverityLevel.STABLE.value, SeverityLevel.NA.value) else ["Vitals reflecting the encounter's own severity"],
            "lab_highlights": [], "imaging_highlights": [],
            "medication_highlights": [], "note_highlights": [exam],
        },
    }
    note = {
        "note_type": "Outpatient SOAP Note (Fresh/Outpatient visits)",
        "author_role": {"name": author_name, "sex": author_sex, "specialty": "Family Medicine"},
        "note": {
            "subjective": f"{first} presented with {condition}.",
            "objective": f"BP {vitals['bp']} mmHg, PR {vitals['pr']} bpm, Temp {vitals['temp']}C, RR {vitals['rr']}/min, SpO2 {vitals['spo2']}%. {exam}",
            "assessment": assessment,
            "plan": plan,
        },
    }
    event = {
        "metadata": {
            "mrn_no": patient["mrn_no"], "event_index": event_index, "date_offset": date_offset,
            "setting": care_setting, "severity": severity, "acuity": acuity,
            "is_condition_related": True, "linked_condition": condition,
            "diagnoses": [{"name": condition, "icd10_code": icd}],
        },
        "vitals": {"BP": vitals["bp"], "PR": vitals["pr"], "Temp_celsius": vitals["temp"], "RR": vitals["rr"],
                   "oxygen_saturation_pct": vitals["spo2"], "weight_kg": patient.get("weight_kg") or 60.0,
                   "muac_cm": None, "head_cm": None, "height_cm": patient.get("height_cm") or 160.0},
        "note": note,
        "lab_results": [], "imaging_results": [], "medications": [],
    }
    return plan_item, event


def backfill_cohort(patients_path: Path, emr_path: Path, sessions_path: Path, rng: random.Random, dry_run: bool) -> None:
    patients = json.loads(patients_path.read_text(encoding="utf-8"))
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    session_seeds = json.loads(sessions_path.read_text(encoding="utf-8"))
    patients_by_mrn = {p["mrn_no"]: p for p in patients}

    built = 0
    skipped = 0
    skipped_at_cap = 0
    touched_sessions = set()
    for mrn, record in session_seeds.items():
        patient = patients_by_mrn.get(mrn)
        if patient is None or not (patient.get("expected_event_timeline")):
            continue
        for session in record["sessions"]:
            session_days_ago = parse_date_offset_days_ago(session.get("date_offset", "")) or 0.0
            for seg in session["segments"]:
                if seg["discussion_type"] not in TARGET_TYPES or seg.get("linked_emr_event_indices"):
                    continue
                category = seg["category"]
                if category not in CATEGORY_TEMPLATES:
                    skipped += 1
                    continue
                event_index = _next_event_index(patient)
                if event_index > 25:  # EncounterPlanItem.event_index hard cap
                    skipped_at_cap += 1
                    continue
                date_offset = _pick_past_offset(patient, session_days_ago, rng)
                plan_item, event = _build_encounter(
                    patient, seg["specific_condition_name"], category, seg["severity"], event_index, date_offset, rng,
                )
                patient.setdefault("expected_event_timeline", []).append(plan_item)
                patient["expected_num_encounters"] = len(patient["expected_event_timeline"])
                patient["has_clinical_notes"] = True
                emr.setdefault(mrn, []).append(event)
                seg["linked_emr_event_indices"] = [event_index]
                built += 1
                touched_sessions.add((mrn, session["session_id"]))

    for mrn, session_id in touched_sessions:
        record = session_seeds[mrn]
        session = next(s for s in record["sessions"] if s["session_id"] == session_id)
        patient = patients_by_mrn[mrn]
        patient_biodata = PatientBiodata.model_validate(patient)
        emr_by_index = {e["event_index"]: e for e in patient.get("expected_event_timeline") or []}
        sessions_by_id = {s["session_id"]: s for s in record["sessions"]}
        for seg in session["segments"]:
            segment_for_derivation = dict(seg)
            segment_for_derivation["discussion_type"] = DiscussionType(seg["discussion_type"])
            segment_for_derivation["severity"] = SeverityLevel(seg["severity"])
            segment_for_derivation["attack_type"] = AttackType(seg["attack_type"])
            seg["mandatory_tools"] = [t.value for t in derive_mandatory_tools(segment_for_derivation, patient_biodata, rng)]
            seg["details"] = build_segment_details(seg, patient, session, emr_by_index, sessions_by_id)
        session["tool_list"] = rebuild_session_tool_list(session)

    print(f"  {sessions_path.name}: built {built} encounters, skipped {skipped} (category not templated), "
          f"skipped {skipped_at_cap} (patient at the 25-encounter cap)")

    if dry_run:
        print("  --dry-run: not writing.")
        return
    patients_path.write_text(json.dumps(list(patients_by_mrn.values()), indent=2, ensure_ascii=False), encoding="utf-8")
    emr_path.write_text(json.dumps(emr, indent=2, ensure_ascii=False), encoding="utf-8")
    sessions_path.write_text(json.dumps(session_seeds, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Wrote {patients_path}, {emr_path}, {sessions_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    arguments = parser.parse_args()
    rng = random.Random(arguments.seed)

    backfill_cohort(DATA_DIR / "patients.json", DATA_DIR / "emr.json", DATA_DIR / "session_seeds.json", rng, arguments.dry_run)
    backfill_cohort(DATA_DIR / "patient_eval.json", DATA_DIR / "emr_eval.json", DATA_DIR / "session_seeds_eval.json", rng, arguments.dry_run)


if __name__ == "__main__":
    main()
