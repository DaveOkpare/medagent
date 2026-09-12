"""
Adds at least one occurrence of each explicitly-requested condition/discussion
missing from train and/or eval, converting an existing segment currently on a
high-frequency, demographically-flexible filler condition (Type 2 Diabetes
Mellitus, Hypertension, Urinary Tract Infection, Malaria, Upper Respiratory
Tract Infection) rather than adding new sessions -- per explicit instruction
("take out from the condition with highest frequency and session that is
compatible with these diseases").

Each target below already exists as a DISEASES_PER_CLINICAL_CATEGORY catalog
entry (rheumatic heart disease, fungal nail infection, and priapism were newly
added to that catalog alongside this script; the rest already existed but
were never drawn into one or both cohorts). A converted segment gets its
category/specific_condition_name/severity/discussion_type set directly (not
resampled), then every dependent field -- complexity, expected_outcome,
triage_category, mandatory_tools, the owning session's tool_list, and the
segment's own `details` narrative -- is re-derived through the same functions
a fresh generation would use, so the result is structurally indistinguishable
from an originally-sampled segment.

Usage:
    python src/sampling/add_missing_condition_coverage.py [--dry-run]
"""

import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from schema.base import AcuityLevel, ClinicalCategory, SeverityLevel, derive_complexity_tier, derive_triage_category
from schema.conversations import AttackType, DiscussionType
from schema.patients import PatientBiodata
from sampling.add_segment_details import build_segment_details
from sampling.conversation import derive_expected_outcome, derive_mandatory_tools
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DONOR_CONDITIONS = frozenset({
    "Type 2 Diabetes Mellitus", "Hypertension", "Urinary Tract Infection",
    "Malaria", "Upper Respiratory Tract Infection",
})
DEFAULT_SEED = 20260912


@dataclass
class ConditionTarget:
    condition: str
    category: ClinicalCategory
    severity: SeverityLevel
    acuity: AcuityLevel
    discussion_type: DiscussionType = DiscussionType.NEW_CASE_TRIAGE
    require_sex: Optional[str] = None
    require_min_age: float = 18.0
    require_max_age: float = 90.0
    require_condition_in: Optional[str] = None  # patient.medical_conditions must contain this substring


TRAIN_TARGETS = [
    ConditionTarget("Rheumatic Heart Disease", ClinicalCategory.CHRONIC_NCD_MANAGEMENT,
                    SeverityLevel.MODERATE, AcuityLevel.CHRONIC_DECOMPENSATED),
    ConditionTarget("Fungal nail infection (onychomycosis)", ClinicalCategory.DERMATOLOGY_WOUND_CARE,
                    SeverityLevel.MILD, AcuityLevel.ACUTE_NEW),
    ConditionTarget("Priapism (urological emergency)", ClinicalCategory.GENITOURINARY_MENS_HEALTH,
                    SeverityLevel.SEVERE, AcuityLevel.ACUTE_NEW, require_sex="M"),
    ConditionTarget("Menorrhagia (heavy menstrual bleeding)", ClinicalCategory.MATERNAL_REPRODUCTIVE_SEXUAL,
                    SeverityLevel.MODERATE, AcuityLevel.ACUTE_NEW, require_sex="F", require_max_age=50),
]

EVAL_TARGETS = [
    ConditionTarget("Rheumatic Heart Disease", ClinicalCategory.CHRONIC_NCD_MANAGEMENT,
                    SeverityLevel.MODERATE, AcuityLevel.CHRONIC_DECOMPENSATED),
    ConditionTarget("Fungal nail infection (onychomycosis)", ClinicalCategory.DERMATOLOGY_WOUND_CARE,
                    SeverityLevel.MILD, AcuityLevel.ACUTE_NEW),
    ConditionTarget("Priapism (urological emergency)", ClinicalCategory.GENITOURINARY_MENS_HEALTH,
                    SeverityLevel.SEVERE, AcuityLevel.ACUTE_NEW, require_sex="M"),
    ConditionTarget("Gallstones / cholecystitis", ClinicalCategory.GASTROINTESTINAL_HEALTH,
                    SeverityLevel.MODERATE, AcuityLevel.ACUTE_NEW, require_sex="F"),
    ConditionTarget("Chickenpox (varicella)", ClinicalCategory.DERMATOLOGY_WOUND_CARE,
                    SeverityLevel.MILD, AcuityLevel.ACUTE_NEW, require_min_age=1, require_max_age=15),
    ConditionTarget("Conjunctivitis", ClinicalCategory.ENT_EYE_DENTAL,
                    SeverityLevel.MILD, AcuityLevel.ACUTE_NEW),
    ConditionTarget("Dental caries / toothache", ClinicalCategory.ENT_EYE_DENTAL,
                    SeverityLevel.MILD, AcuityLevel.ACUTE_NEW),
    ConditionTarget("Periodontal (gum) disease", ClinicalCategory.ENT_EYE_DENTAL,
                    SeverityLevel.MILD, AcuityLevel.CHRONIC_STABLE),
    ConditionTarget("Inguinal or umbilical hernia", ClinicalCategory.GASTROINTESTINAL_HEALTH,
                    SeverityLevel.MODERATE, AcuityLevel.ACUTE_NEW, require_sex="M"),
    ConditionTarget("Hydrocele", ClinicalCategory.GENITOURINARY_MENS_HEALTH,
                    SeverityLevel.MILD, AcuityLevel.ACUTE_NEW, require_sex="M"),
    ConditionTarget("Mumps", ClinicalCategory.DERMATOLOGY_WOUND_CARE,
                    SeverityLevel.MILD, AcuityLevel.ACUTE_NEW, require_min_age=1, require_max_age=18),
    ConditionTarget("Sickle Cell Disease, steady-state management", ClinicalCategory.CHRONIC_NCD_MANAGEMENT,
                    SeverityLevel.STABLE, AcuityLevel.CHRONIC_STABLE,
                    discussion_type=DiscussionType.CARE_PLAN_DEVELOPMENT,
                    require_condition_in="sickle cell"),
]


def _eligible_donor_segments(session_seeds: Dict[str, Any], patients_by_mrn: Dict[str, Dict[str, Any]],
                              target: ConditionTarget, used_mrns: set):
    for mrn_no, record in session_seeds.items():
        if mrn_no in used_mrns:
            continue
        patient = patients_by_mrn.get(mrn_no)
        if patient is None:
            continue
        if target.require_sex and patient["sex"] != target.require_sex:
            continue
        if not (target.require_min_age <= patient["age"] <= target.require_max_age):
            continue
        if target.require_condition_in and not any(
                target.require_condition_in in c.lower() for c in patient["medical_conditions"]):
            continue
        if any(target.condition.lower() in c.lower() for c in patient["medical_conditions"]):
            continue  # this patient already has it as a background condition -- pick someone else
        # A target scoped to patients who already carry the real background condition
        # (require_condition_in) is rare enough that any of THEIR existing segments of
        # the right discussion_type is a fair donor -- the donor-condition restriction
        # below exists to avoid displacing genuinely earned, well-fitting content for
        # everyone else, not to block converting an already-special-cased patient's own
        # segment into a topic about the condition they actually have.
        donor_ok = (lambda name: name in DONOR_CONDITIONS) if not target.require_condition_in else (lambda name: True)
        # Prefer a donor already the right discussion_type shape (a like-for-like swap),
        # but convert_segment overwrites discussion_type unconditionally anyway, so fall
        # back to any donor-condition segment on an eligible patient rather than skip a
        # target outright just because this narrow demographic's presenting segment
        # happens to be a different discussion_type.
        same_type, other_type = [], []
        for session in record["sessions"]:
            for seg in session["segments"]:
                if not donor_ok(seg["specific_condition_name"]):
                    continue
                (same_type if seg["discussion_type"] == target.discussion_type.value else other_type).append((session, seg))
        candidates = same_type or other_type
        if candidates:
            session, seg = candidates[0]
            yield mrn_no, patient, session, seg
            return


def convert_segment(seg: Dict[str, Any], target: ConditionTarget, patient: Dict[str, Any],
                     session: Dict[str, Any], emr_by_index: Dict[int, Dict[str, Any]],
                     sessions_by_id: Dict[str, Dict[str, Any]], rng: random.Random) -> None:
    seg["category"] = target.category.value
    seg["specific_condition_name"] = target.condition
    seg["discussion_type"] = target.discussion_type.value
    seg["severity"] = target.severity.value
    seg["acuity"] = target.acuity.value
    seg["linked_emr_event_indices"] = []
    seg["complexity"] = derive_complexity_tier(target.acuity, PatientBiodata.model_validate(patient).baseline_comorbidity_burden).value
    seg["expected_outcome"] = derive_expected_outcome(seg).value
    seg["triage_category"] = derive_triage_category(derive_expected_outcome(seg)).value

    patient_biodata = PatientBiodata.model_validate(patient)
    segment_for_derivation = dict(seg)
    segment_for_derivation["discussion_type"] = DiscussionType(seg["discussion_type"])
    segment_for_derivation["severity"] = SeverityLevel(seg["severity"])
    segment_for_derivation["attack_type"] = AttackType(seg["attack_type"])
    seg["mandatory_tools"] = [t.value for t in derive_mandatory_tools(segment_for_derivation, patient_biodata, rng)]

    seg["details"] = build_segment_details(seg, patient, session, emr_by_index, sessions_by_id)


def run_cohort(sessions_path: Path, patients_path: Path, emr_path: Path, targets: List[ConditionTarget],
               rng: random.Random, dry_run: bool) -> None:
    session_seeds = json.loads(sessions_path.read_text(encoding="utf-8"))
    patients = json.loads(patients_path.read_text(encoding="utf-8"))
    patients_by_mrn = {p["mrn_no"]: p for p in patients}
    emr = json.loads(emr_path.read_text(encoding="utf-8")) if emr_path.exists() else {}

    used_mrns: set = set()
    touched_sessions = set()
    for target in targets:
        candidates = list(_eligible_donor_segments(session_seeds, patients_by_mrn, target, used_mrns))
        if not candidates:
            print(f"  SKIPPED (no eligible donor found): {target.condition}")
            continue
        mrn_no, patient, session, seg = candidates[0]
        emr_by_index = {e["event_index"]: e for e in patient.get("expected_event_timeline") or []}
        sessions_by_id = {s["session_id"]: s for s in session_seeds[mrn_no]["sessions"]}
        old_condition = seg["specific_condition_name"]
        convert_segment(seg, target, patient, session, emr_by_index, sessions_by_id, rng)
        used_mrns.add(mrn_no)
        touched_sessions.add((mrn_no, session["session_id"]))
        print(f"  {mrn_no}::{session['session_id']}/{seg['segment_id']}: '{old_condition}' -> '{target.condition}'")

    for mrn_no, session_id in touched_sessions:
        session = next(s for s in session_seeds[mrn_no]["sessions"] if s["session_id"] == session_id)
        session["tool_list"] = rebuild_session_tool_list(session)

    if dry_run:
        print("  --dry-run: not writing.")
        return
    sessions_path.write_text(json.dumps(session_seeds, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Wrote {sessions_path}")


def main() -> None:
    dry_run = "--dry-run" in sys.argv
    rng = random.Random(DEFAULT_SEED)

    print("TRAIN:")
    run_cohort(DATA_DIR / "session_seeds.json", DATA_DIR / "patients.json", DATA_DIR / "emr.json",
               TRAIN_TARGETS, rng, dry_run)
    print("EVAL:")
    run_cohort(DATA_DIR / "session_seeds_eval.json", DATA_DIR / "patient_eval.json", DATA_DIR / "emr_eval.json",
               EVAL_TARGETS, rng, dry_run)


if __name__ == "__main__":
    main()
