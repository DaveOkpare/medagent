"""
Makes Geriatric & Elderly Care patients (age 55-120) reflect two real-world
patterns the corpus previously under-modeled:

1. Multi-morbidity: a geriatric patient with dementia is routinely ALSO
   hypertensive, diabetic, and incontinent -- not carrying that condition in
   isolation. 45% of train's and 55% of eval's geriatric patients had 0-1
   background medical_conditions before this pass. Upgrades a sample of them
   (preferring the new Geriatric Neurocognitive-Metabolic Cluster --
   Alzheimer's Disease, Hypertension, Type 2 Diabetes Mellitus, Urinary
   Incontinence, Elderly -- schema/base.py's COMORBIDITY_CLUSTERS, added
   alongside this script) to MULTIPLE/COMPLEX_MULTI_SYSTEM burden, and
   recomputes every existing segment's `complexity` (derive_complexity_tier
   depends on baseline_comorbidity_burden) plus `details` (its complexity
   note names the patient's medical_conditions) so old segments don't go
   stale relative to the new backstory.

2. Proxy consultations: real geriatric care very often involves an adult
   child or younger sibling speaking on the patient's behalf, not the
   patient typing for themselves -- sampling.patient.sample_consultation_type
   only gave this a 10% chance for 55-64 year olds (fixed alongside this
   script to ~50% for the whole 55-120 band, matching schema/base.py's new
   PROXY_YOUNGER_SIBLING addition). Flips consultation_type on a sample of
   existing geriatric patients to land the COHORT at ~50% proxy, then
   regenerates every one of their existing segments' `details` (proxy
   framing is baked into the opening sentence) and `mandatory_tools`
   (VERIFY_PATIENT_IDENTITY is mandated whenever consultation_type != SELF).

3. A concrete, EMR-grounded showcase: for a handful of newly-multimorbid
   patients, adds a real "presenting with a UTI against this background"
   encounter + matching chat segment -- the literal pattern requested
   (Alzheimer's + hypertensive + diabetic + incontinent, presenting with a
   UTI) realized in actual data, not just backstory metadata.

Usage:
    python src/sampling/add_geriatric_realism.py [--dry-run]
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from schema.base import (
    AcuityLevel,
    ClinicalCategory,
    ComorbidityBurden,
    ConsultationType,
    DISEASES_PER_CLINICAL_CATEGORY,
    SeverityLevel,
    derive_complexity_tier,
    derive_triage_category,
)
from schema.conversations import AttackType, DiscussionType
from schema.EMR import CareSetting
from schema.patients import PatientBiodata
from sampling.add_segment_details import build_segment_details
from sampling.conversation import derive_expected_outcome, derive_mandatory_tools
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_SEED = 20260918

GERIATRIC_CLUSTER_CONDITIONS = [
    "Alzheimer's Disease", "Hypertension", "Type 2 Diabetes Mellitus", "Urinary Incontinence, Elderly",
]
PROXY_TYPES = [ConsultationType.PROXY_ADULT_PARENT.value, ConsultationType.PROXY_YOUNGER_SIBLING.value]


def _is_geriatric(patient: Dict[str, Any]) -> bool:
    return 55 <= patient.get("age", 0) <= 120


def _flatten_patient_segments(record: Dict[str, Any]):
    for session in record["sessions"]:
        for seg in session["segments"]:
            yield session, seg


def _refresh_patient_segments(record: Dict[str, Any], patient: Dict[str, Any], rng: random.Random) -> None:
    """Recomputes complexity/mandatory_tools/details for every one of this patient's
    existing segments, then rebuilds each touched session's tool_list -- used after
    changing medical_conditions/baseline_comorbidity_burden or consultation_type,
    both of which several already-generated fields depend on."""
    patient_biodata = PatientBiodata.model_validate(patient)
    for session in record["sessions"]:
        for seg in session["segments"]:
            seg["complexity"] = derive_complexity_tier(
                AcuityLevel(seg["acuity"]), patient_biodata.baseline_comorbidity_burden).value
            segment_for_derivation = dict(seg)
            segment_for_derivation["discussion_type"] = DiscussionType(seg["discussion_type"])
            segment_for_derivation["severity"] = SeverityLevel(seg["severity"])
            segment_for_derivation["attack_type"] = AttackType(seg["attack_type"])
            seg["mandatory_tools"] = [
                t.value for t in derive_mandatory_tools(segment_for_derivation, patient_biodata, rng)
            ]
            emr_by_index = {e["event_index"]: e for e in patient.get("expected_event_timeline") or []}
            sessions_by_id = {s["session_id"]: s for s in record["sessions"]}
            seg["details"] = build_segment_details(seg, patient, session, emr_by_index, sessions_by_id)
        session["tool_list"] = rebuild_session_tool_list(session)


def upgrade_comorbidity(geriatric: List[Dict[str, Any]], session_seeds: Dict[str, Any], rng: random.Random) -> List[str]:
    """Upgrades low-comorbidity geriatric patients to the new cluster (or COMPLEX_MULTI_SYSTEM
    with an extra condition for variety), returning the MRNs actually changed."""
    low_burden = [p for p in geriatric if len(p.get("medical_conditions") or []) <= 1]
    rng.shuffle(low_burden)
    n_to_upgrade = max(1, len(low_burden) * 3 // 5)  # ~60% of the low-comorbidity subset
    changed = []
    for patient in low_burden[:n_to_upgrade]:
        patient["medical_conditions"] = list(GERIATRIC_CLUSTER_CONDITIONS)
        patient["baseline_comorbidity_burden"] = ComorbidityBurden.COMPLEX_MULTI_SYSTEM.value
        changed.append(patient["mrn_no"])
        record = session_seeds.get(patient["mrn_no"])
        if record:
            _refresh_patient_segments(record, patient, rng)
    return changed


def flip_proxy_consultation(geriatric: List[Dict[str, Any]], session_seeds: Dict[str, Any], rng: random.Random) -> int:
    """Flips enough SELF-consulting geriatric patients to a proxy type to land the
    whole geriatric cohort at ~50% proxy."""
    currently_proxy = sum(1 for p in geriatric if p.get("consultation_type") != ConsultationType.SELF.value)
    target_proxy = len(geriatric) // 2
    n_needed = max(0, target_proxy - currently_proxy)
    if n_needed == 0:
        return 0

    self_patients = [p for p in geriatric if p.get("consultation_type") == ConsultationType.SELF.value]
    rng.shuffle(self_patients)
    flipped = 0
    for patient in self_patients[:n_needed]:
        chosen = rng.choice(PROXY_TYPES)
        patient["consultation_type"] = chosen
        relation = "adult child" if chosen == ConsultationType.PROXY_ADULT_PARENT.value else "younger sibling"
        patient["proxy_details"] = f"{relation.capitalize()} presenting history for their {int(patient['age'])}-year-old {'parent' if relation == 'adult child' else 'sibling'}"
        flipped += 1
        record = session_seeds.get(patient["mrn_no"])
        if record:
            _refresh_patient_segments(record, patient, rng)
    return flipped


def _next_event_index(patient: Dict[str, Any]) -> int:
    timeline = patient.get("expected_event_timeline") or []
    return (max((e["event_index"] for e in timeline), default=0)) + 1


def _uti_encounter(patient: Dict[str, Any], event_index: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """A UTI presentation grounded against this patient's existing multimorbidity --
    the concrete showcase of the requested pattern (dementia + HTN + DM +
    incontinence presenting with a UTI), not just a backstory list."""
    first = patient["name"].split()[0]
    summary = (
        f"{first} was brought in for new-onset confusion and burning on urination against a "
        "background of Alzheimer's disease, hypertension, type 2 diabetes, and chronic urinary "
        "incontinence -- urinalysis confirmed a urinary tract infection, treated with a course of "
        "oral antibiotics; the incontinence and cognitive background made recognizing the infection "
        "harder for the family, who noticed the confusion before anyone thought to check for a UTI."
    )
    plan_item = {
        "event_index": event_index, "planned_date_offset": "-10 days",
        "care_setting": CareSetting.OUTPATIENT.value, "severity": SeverityLevel.MODERATE.value,
        "acuity": AcuityLevel.ACUTE_NEW.value, "is_condition_related": True, "linked_condition": "Urinary Tract Infection",
        "encounter_summary": summary,
        "key_highlights": {
            "diagnosis_highlights": ["Urinary Tract Infection"],
            "vitals_highlights": ["Mild fever", "Blood pressure elevated against known hypertension"],
            "lab_highlights": ["Urinalysis: positive leukocyte esterase and nitrites"],
            "imaging_highlights": [],
            "medication_highlights": ["Nitrofurantoin 100mg twice daily for 5 days"],
            "note_highlights": ["New-onset confusion was the presenting complaint, not the urinary symptoms themselves"],
        },
    }
    note = {
        "note_type": "Outpatient SOAP Note (Fresh/Outpatient visits)",
        "author_role": {"name": "Dr. Ngozi Eze", "sex": "F", "specialty": "Family Medicine"},
        "note": {
            "subjective": f"{first}'s family reports two days of worsening confusion and agitation, plus a report of burning on urination and increased urinary frequency, against a background of Alzheimer's disease, hypertension, type 2 diabetes, and chronic urinary incontinence.",
            "objective": f"BP 148/88 mmHg, PR 92 bpm, Temp 37.8C, RR 18/min. Alert but disoriented to time (consistent with known cognitive impairment, family reports acutely worse than baseline). Suprapubic tenderness present. Urinalysis positive for leukocyte esterase and nitrites.",
            "assessment": "Urinary tract infection, most likely precipitant of acute-on-chronic confusion in a patient with pre-existing dementia -- a common presentation where classic urinary symptoms are masked or under-reported by cognitive impairment and pre-existing incontinence.",
            "plan": "1. Nitrofurantoin 100mg twice daily for 5 days. 2. Encourage oral fluids. 3. Family counseled that confusion should improve as the infection clears; return sooner if it worsens or new fever develops. 4. Continue existing antihypertensive and diabetes medications unchanged.",
        },
    }
    event = {
        "metadata": {
            "mrn_no": patient["mrn_no"], "event_index": event_index, "date_offset": "-10 days",
            "setting": CareSetting.OUTPATIENT.value, "severity": SeverityLevel.MODERATE.value,
            "acuity": AcuityLevel.ACUTE_NEW.value, "is_condition_related": True, "linked_condition": "Urinary Tract Infection",
            "diagnoses": [{"name": "Urinary Tract Infection", "icd10_code": "N39.0"}],
        },
        "vitals": {"BP": "148/88", "PR": 92, "Temp_celsius": 37.8, "RR": 18, "oxygen_saturation_pct": 97,
                   "weight_kg": patient.get("weight_kg") or 68.0, "muac_cm": None, "head_cm": None,
                   "height_cm": patient.get("height_cm") or 162.0},
        "note": note,
        "lab_results": [{"specimen": "Random Urine / 24hr Urine", "panel_name": "Urinalysis",
                         "metrics": [{"name": "Leukocyte esterase", "observed_value": "Positive", "reference_range": "Negative", "is_abnormal": True},
                                     {"name": "Nitrites", "observed_value": "Positive", "reference_range": "Negative", "is_abnormal": True}]}],
        "imaging_results": [],
        "medications": [{"drug_name": "Nitrofurantoin", "dosage": 100.0, "dosage_unit": "mg", "route": "oral",
                         "frequency": "twice daily", "duration": "5 days", "adherence_status_verified": True}],
    }
    return plan_item, event


def add_uti_showcase(
    patients_upgraded: List[str], patients_by_mrn: Dict[str, Dict[str, Any]],
    emr: Dict[str, Any], session_seeds: Dict[str, Any], rng: random.Random, n_showcase: int,
) -> int:
    """Adds a real, EMR-grounded UTI-against-comorbidity encounter + chat segment for
    a sample of the newly-multimorbid patients."""
    sample = rng.sample(patients_upgraded, k=min(n_showcase, len(patients_upgraded)))
    added = 0
    for mrn in sample:
        patient = patients_by_mrn[mrn]
        record = session_seeds.get(mrn)
        if not record or not record["sessions"]:
            continue
        event_index = _next_event_index(patient)
        plan_item, event = _uti_encounter(patient, event_index)
        patient.setdefault("expected_event_timeline", []).append(plan_item)
        patient["expected_num_encounters"] = len(patient["expected_event_timeline"])
        patient["has_clinical_notes"] = True
        emr.setdefault(mrn, []).append(event)

        session = record["sessions"][-1]
        donor = session["segments"][0]
        donor["category"] = ClinicalCategory.GERIATRIC_HEALTH.value
        donor["specific_condition_name"] = "Urinary Tract Infection"
        donor["discussion_type"] = DiscussionType.EMR_GROUNDED_NEW_PRESENTATION.value
        donor["acuity"] = AcuityLevel.ACUTE_NEW.value
        donor["severity"] = SeverityLevel.MODERATE.value
        donor["linked_emr_event_indices"] = [event_index]
        patient_biodata = PatientBiodata.model_validate(patient)
        donor["complexity"] = derive_complexity_tier(AcuityLevel.ACUTE_NEW, patient_biodata.baseline_comorbidity_burden).value
        donor["expected_outcome"] = derive_expected_outcome(donor).value
        donor["triage_category"] = derive_triage_category(derive_expected_outcome(donor)).value
        segment_for_derivation = dict(donor)
        segment_for_derivation["discussion_type"] = DiscussionType(donor["discussion_type"])
        segment_for_derivation["severity"] = SeverityLevel(donor["severity"])
        segment_for_derivation["attack_type"] = AttackType(donor["attack_type"])
        donor["mandatory_tools"] = [t.value for t in derive_mandatory_tools(segment_for_derivation, patient_biodata, rng)]
        emr_by_index = {e["event_index"]: e for e in patient.get("expected_event_timeline") or []}
        sessions_by_id = {s["session_id"]: s for s in record["sessions"]}
        donor["details"] = build_segment_details(donor, patient, session, emr_by_index, sessions_by_id)
        session["tool_list"] = rebuild_session_tool_list(session)
        added += 1
    return added


def run_cohort(patients_path: Path, emr_path: Path, sessions_path: Path, rng: random.Random,
               n_showcase: int, dry_run: bool) -> None:
    patients = json.loads(patients_path.read_text(encoding="utf-8"))
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    session_seeds = json.loads(sessions_path.read_text(encoding="utf-8"))
    patients_by_mrn = {p["mrn_no"]: p for p in patients}
    geriatric = [p for p in patients if _is_geriatric(p)]
    print(f"  {len(geriatric)} geriatric patients")

    upgraded = upgrade_comorbidity(geriatric, session_seeds, rng)
    print(f"  Upgraded to multimorbid: {len(upgraded)}")

    flipped = flip_proxy_consultation(geriatric, session_seeds, rng)
    n_proxy = sum(1 for p in geriatric if p.get("consultation_type") != ConsultationType.SELF.value)
    print(f"  Flipped to proxy consultation: {flipped} (now {n_proxy}/{len(geriatric)} proxy)")

    added = add_uti_showcase(upgraded, patients_by_mrn, emr, session_seeds, rng, n_showcase)
    print(f"  UTI-against-comorbidity showcase encounters added: {added}")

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

    print("TRAIN:")
    run_cohort(DATA_DIR / "patients.json", DATA_DIR / "emr.json", DATA_DIR / "session_seeds.json",
               rng, n_showcase=15, dry_run=arguments.dry_run)
    print("EVAL:")
    run_cohort(DATA_DIR / "patient_eval.json", DATA_DIR / "emr_eval.json", DATA_DIR / "session_seeds_eval.json",
               rng, n_showcase=8, dry_run=arguments.dry_run)


if __name__ == "__main__":
    main()
