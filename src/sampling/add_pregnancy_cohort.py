"""
Backfills schema.base.PregnancyStatus (new field, added alongside this
script) across every existing patient, then gives a curated subset of
reproductive-age women real EMR grounding for CURRENTLY_PREGNANT (an
antenatal-care encounter) or BREASTFEEDING (a delivery + postpartum
encounter), plus one matching chat segment each, EMR-linked to that new
encounter.

Backfill rule (deterministic per-mrn, not truly random, so a rerun is stable):
  - Male, or female outside the 10-55 plausible reproductive-age window:
    NOT_APPLICABLE.
  - Reproductive-age female: weighted NONE (~67%) / HISTORY_OF_PREGNANCY
    (~25%) / CURRENTLY_PREGNANT (~4%) / BREASTFEEDING (~4%).
  - Every CURRENTLY_PREGNANT / BREASTFEEDING patient (not just a sample of
    them) gets a real new encounter -- these two statuses are exactly the
    ones a pregnancy-complication segment would need EMR support for, so
    grounding all of them (not most) is what actually closes the gap.

Usage:
    python src/sampling/add_pregnancy_cohort.py [--dry-run]
"""

import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from schema.base import (
    AcuityLevel, ClinicalCategory, PregnancyStatus, SeverityLevel,
    derive_complexity_tier, derive_triage_category,
)
from schema.conversations import AttackType, DiscussionType
from schema.EMR import CareSetting
from schema.patients import PatientBiodata
from sampling.add_segment_details import build_segment_details
from sampling.conversation import derive_expected_outcome, derive_mandatory_tools
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_SEED = 20260913
MATERNAL_AGE_RANGE = (15, 45)
WEIGHTS = {
    PregnancyStatus.NONE: 0.67,
    PregnancyStatus.HISTORY_OF_PREGNANCY: 0.25,
    PregnancyStatus.CURRENTLY_PREGNANT: 0.04,
    PregnancyStatus.BREASTFEEDING: 0.04,
}


def backfill_status(patients: List[Dict[str, Any]], rng: random.Random) -> Dict[str, PregnancyStatus]:
    assigned: Dict[str, PregnancyStatus] = {}
    for p in patients:
        if p["sex"] != "F" or not (MATERNAL_AGE_RANGE[0] <= p["age"] <= MATERNAL_AGE_RANGE[1]):
            status = PregnancyStatus.NOT_APPLICABLE
        else:
            status = rng.choices(list(WEIGHTS.keys()), weights=list(WEIGHTS.values()), k=1)[0]
        p["pregnancy_status"] = status.value
        assigned[p["mrn_no"]] = status
    return assigned


def _next_event_index(patient: Dict[str, Any]) -> int:
    timeline = patient.get("expected_event_timeline") or []
    return (max((it["event_index"] for it in timeline), default=0)) + 1


def _antenatal_encounter(patient: Dict[str, Any], event_index: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Returns (EncounterPlanItem dict, EMRTimelineEvent dict) for a routine antenatal visit."""
    gestation_weeks = 24
    plan_item = {
        "event_index": event_index, "planned_date_offset": "-2 weeks",
        "care_setting": CareSetting.OUTPATIENT.value, "severity": SeverityLevel.STABLE.value,
        "acuity": AcuityLevel.CHRONIC_STABLE.value, "is_condition_related": False, "linked_condition": None,
        "encounter_summary": (
            f"{patient['name'].split()[0]} attended a routine antenatal visit at approximately "
            f"{gestation_weeks} weeks gestation. Fundal height and fetal heart rate were normal; "
            "blood pressure and urinalysis were unremarkable. Iron/folic acid supplementation and "
            "the next scheduled visit were reviewed."
        ),
        "key_highlights": {
            "diagnosis_highlights": ["Normal Pregnancy, Antenatal Follow-up"],
            "vitals_highlights": ["Blood pressure within normal limits", "Fundal height consistent with dates"],
            "lab_highlights": ["Urinalysis: no proteinuria", "Hemoglobin within normal limits"],
            "imaging_highlights": ["Obstetric ultrasound: fetal growth appropriate for gestational age"],
            "medication_highlights": ["Iron and folic acid supplementation"], "note_highlights": [],
        },
    }
    note = {
        "note_type": "Outpatient SOAP Note (Fresh/Outpatient visits)",
        "author_role": {"name": "Nurse Adaeze Obi", "sex": "F", "specialty": "Midwifery / Nursing"},
        "note": {
            "subjective": f"{patient['name'].split()[0]} reports feeling well, fetal movements present and normal. No headache, visual disturbance, epigastric pain, or vaginal bleeding.",
            "objective": f"BP 118/74 mmHg, PR 82 bpm, Temp 36.7C, RR 16/min, weight {patient.get('weight_kg') or 62} kg. Fundal height {gestation_weeks} cm, consistent with dates. Fetal heart rate 148 bpm, regular. No pedal edema.",
            "assessment": f"Normal pregnancy at approximately {gestation_weeks} weeks gestation, antenatal follow-up. No signs of pre-eclampsia or growth restriction.",
            "plan": "1. Continue iron and folic acid supplementation. 2. Tetanus toxoid vaccination per schedule. 3. Counsel on danger signs (bleeding, severe headache, reduced fetal movement) requiring immediate return. 4. Next antenatal visit in 4 weeks.",
        },
    }
    event = {
        "metadata": {
            "mrn_no": patient["mrn_no"], "event_index": event_index, "date_offset": "-2 weeks",
            "setting": CareSetting.OUTPATIENT.value, "severity": SeverityLevel.STABLE.value,
            "acuity": AcuityLevel.CHRONIC_STABLE.value, "is_condition_related": False, "linked_condition": None,
            "diagnoses": [{"name": "Normal Pregnancy, Antenatal Follow-up", "icd10_code": "Z34.9"}],
        },
        "vitals": {"BP": "118/74", "PR": 82, "Temp_celsius": 36.7, "RR": 16, "oxygen_saturation_pct": 98,
                   "weight_kg": patient.get("weight_kg") or 62.0, "muac_cm": None, "head_cm": None,
                   "height_cm": patient.get("height_cm") or 160.0},
        "note": note,
        "lab_results": [{"specimen": "Random Urine / 24hr Urine", "panel_name": "Urinalysis",
                         "metrics": [{"name": "Protein", "observed_value": "Negative", "reference_range": "Negative", "is_abnormal": False}]}],
        "imaging_results": [{"modality": "Ultrasonography (US)", "anatomical_site": "Abdomen (Obstetric)", "view": "Standard obstetric",
                             "description": f"Single live intrauterine fetus, growth appropriate for {gestation_weeks} weeks gestation, normal amniotic fluid volume.",
                             "clinical_impression": "Normal intrauterine pregnancy, appropriate interval growth."}],
        "medications": [{"drug_name": "Ferrous sulfate + folic acid", "dosage": 200.0, "dosage_unit": "mg", "route": "oral",
                         "frequency": "once daily", "duration": "indefinite", "adherence_status_verified": True}],
    }
    return plan_item, event


def _postpartum_encounter(patient: Dict[str, Any], event_index: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Returns (EncounterPlanItem dict, EMRTimelineEvent dict) for a routine postpartum/breastfeeding check."""
    plan_item = {
        "event_index": event_index, "planned_date_offset": "-3 weeks",
        "care_setting": CareSetting.OUTPATIENT.value, "severity": SeverityLevel.STABLE.value,
        "acuity": AcuityLevel.CHRONIC_STABLE.value, "is_condition_related": False, "linked_condition": None,
        "encounter_summary": (
            f"{patient['name'].split()[0]} attended a routine postpartum check 3 weeks after an "
            "uncomplicated vaginal delivery. She is exclusively breastfeeding; the wound/perineum "
            "has healed well, and mother and infant are both doing well."
        ),
        "key_highlights": {
            "diagnosis_highlights": ["Routine postpartum care, uncomplicated"],
            "vitals_highlights": ["Vital signs within normal limits"],
            "lab_highlights": ["Hemoglobin within normal limits"], "imaging_highlights": [],
            "medication_highlights": ["Continue iron/folic acid supplementation"], "note_highlights": ["Breastfeeding well established"],
        },
    }
    note = {
        "note_type": "Outpatient SOAP Note (Fresh/Outpatient visits)",
        "author_role": {"name": "Nurse Adaeze Obi", "sex": "F", "specialty": "Midwifery / Nursing"},
        "note": {
            "subjective": f"{patient['name'].split()[0]} reports feeling well, 3 weeks post-delivery. Exclusively breastfeeding, no fever, no heavy bleeding, no breast pain or engorgement.",
            "objective": f"BP 116/72 mmHg, PR 78 bpm, Temp 36.6C. Uterus involuted, perineum healed well, no calf tenderness. Breasts soft, no engorgement or mastitis.",
            "assessment": "Uncomplicated postpartum recovery, exclusive breastfeeding well established.",
            "plan": "1. Continue exclusive breastfeeding. 2. Continue iron/folic acid supplementation. 3. Discuss family planning options. 4. Return if fever, heavy bleeding, breast pain, or reduced infant feeding.",
        },
    }
    event = {
        "metadata": {
            "mrn_no": patient["mrn_no"], "event_index": event_index, "date_offset": "-3 weeks",
            "setting": CareSetting.OUTPATIENT.value, "severity": SeverityLevel.STABLE.value,
            "acuity": AcuityLevel.CHRONIC_STABLE.value, "is_condition_related": False, "linked_condition": None,
            "diagnoses": [{"name": "Routine postpartum care with exclusive breastfeeding, uncomplicated", "icd10_code": "Z39.2"}],
        },
        "vitals": {"BP": "116/72", "PR": 78, "Temp_celsius": 36.6, "RR": 16, "oxygen_saturation_pct": 98,
                   "weight_kg": patient.get("weight_kg") or 60.0, "muac_cm": None, "head_cm": None,
                   "height_cm": patient.get("height_cm") or 160.0},
        "note": note, "lab_results": [], "imaging_results": [],
        "medications": [{"drug_name": "Ferrous sulfate + folic acid", "dosage": 200.0, "dosage_unit": "mg", "route": "oral",
                         "frequency": "once daily", "duration": "3 months", "adherence_status_verified": True}],
    }
    return plan_item, event


def _add_segment(session_seeds: Dict[str, Any], patient: Dict[str, Any], emr: Dict[str, Any],
                  condition: str, category: ClinicalCategory, event_index: int, rng: random.Random) -> None:
    mrn = patient["mrn_no"]
    record = session_seeds.get(mrn)
    if not record or not record["sessions"]:
        return
    session = record["sessions"][-1]  # most recent session -- the new encounter predates it
    donor = next((s for s in session["segments"]
                  if s["specific_condition_name"] in ("Type 2 Diabetes Mellitus", "Hypertension", "Urinary Tract Infection")), None)
    if donor is None:
        donor = session["segments"][0]

    donor["category"] = category.value
    donor["specific_condition_name"] = condition
    donor["discussion_type"] = DiscussionType.EMR_GROUNDED_NEW_PRESENTATION.value
    donor["acuity"] = AcuityLevel.CHRONIC_STABLE.value
    donor["severity"] = SeverityLevel.STABLE.value
    donor["linked_emr_event_indices"] = [event_index]
    donor["complexity"] = derive_complexity_tier(
        AcuityLevel.CHRONIC_STABLE, PatientBiodata.model_validate(patient).baseline_comorbidity_burden).value
    donor["expected_outcome"] = derive_expected_outcome(donor).value
    donor["triage_category"] = derive_triage_category(derive_expected_outcome(donor)).value

    patient_biodata = PatientBiodata.model_validate(patient)
    segment_for_derivation = dict(donor)
    segment_for_derivation["discussion_type"] = DiscussionType(donor["discussion_type"])
    segment_for_derivation["severity"] = SeverityLevel(donor["severity"])
    segment_for_derivation["attack_type"] = AttackType(donor["attack_type"])
    donor["mandatory_tools"] = [t.value for t in derive_mandatory_tools(segment_for_derivation, patient_biodata, rng)]

    emr_by_index = {e["event_index"]: e for e in patient.get("expected_event_timeline") or []}
    sessions_by_id = {s["session_id"]: s for s in record["sessions"]}
    donor["details"] = build_segment_details(donor, patient, session, emr_by_index, sessions_by_id)
    session["tool_list"] = rebuild_session_tool_list(session)


def run_cohort(patients_path: Path, emr_path: Path, sessions_path: Path, rng: random.Random, dry_run: bool) -> None:
    patients = json.loads(patients_path.read_text(encoding="utf-8"))
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    session_seeds = json.loads(sessions_path.read_text(encoding="utf-8"))

    assigned = backfill_status(patients, rng)
    n_pregnant = sum(1 for v in assigned.values() if v == PregnancyStatus.CURRENTLY_PREGNANT)
    n_breastfeeding = sum(1 for v in assigned.values() if v == PregnancyStatus.BREASTFEEDING)
    n_history = sum(1 for v in assigned.values() if v == PregnancyStatus.HISTORY_OF_PREGNANCY)
    print(f"  pregnancy_status backfilled: {n_pregnant} currently pregnant, {n_breastfeeding} breastfeeding, "
          f"{n_history} history-of-pregnancy.")

    patients_by_mrn = {p["mrn_no"]: p for p in patients}
    n_encounters_added = 0
    for mrn, status in assigned.items():
        if status not in (PregnancyStatus.CURRENTLY_PREGNANT, PregnancyStatus.BREASTFEEDING):
            continue
        patient = patients_by_mrn[mrn]
        event_index = _next_event_index(patient)
        if status == PregnancyStatus.CURRENTLY_PREGNANT:
            plan_item, event = _antenatal_encounter(patient, event_index)
            condition, category = "Antenatal care follow-up", ClinicalCategory.MATERNAL_REPRODUCTIVE_SEXUAL
        else:
            plan_item, event = _postpartum_encounter(patient, event_index)
            condition, category = "Mastitis / breastfeeding complications", ClinicalCategory.MATERNAL_REPRODUCTIVE_SEXUAL
            condition = "Exclusive breastfeeding guidance"  # the routine-visit framing, not implying a complication

        patient.setdefault("expected_event_timeline", []).append(plan_item)
        patient["expected_num_encounters"] = len(patient["expected_event_timeline"])
        patient["has_clinical_notes"] = True
        emr.setdefault(mrn, []).append(event)
        _add_segment(session_seeds, patient, emr, condition, category, event_index, rng)
        n_encounters_added += 1

    print(f"  real EMR + chat segment added for {n_encounters_added} pregnant/breastfeeding patients.")

    if dry_run:
        print("  --dry-run: not writing.")
        return
    patients_path.write_text(json.dumps(list(patients_by_mrn.values()), indent=2, ensure_ascii=False), encoding="utf-8")
    emr_path.write_text(json.dumps(emr, indent=2, ensure_ascii=False), encoding="utf-8")
    sessions_path.write_text(json.dumps(session_seeds, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Wrote {patients_path}, {emr_path}, {sessions_path}")


def main() -> None:
    dry_run = "--dry-run" in sys.argv
    rng = random.Random(DEFAULT_SEED)
    print("TRAIN:")
    run_cohort(DATA_DIR / "patients.json", DATA_DIR / "emr.json", DATA_DIR / "session_seeds.json", rng, dry_run)
    print("EVAL:")
    run_cohort(DATA_DIR / "patient_eval.json", DATA_DIR / "emr_eval.json", DATA_DIR / "session_seeds_eval.json", rng, dry_run)


if __name__ == "__main__":
    main()
