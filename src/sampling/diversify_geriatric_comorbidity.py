"""
Redistributes the 24 train / 16 eval geriatric patients add_geriatric_realism.py
upgraded onto real comorbidity variety -- they all landed on the exact same
cluster (Alzheimer's + Hypertension + Type 2 Diabetes + Urinary Incontinence),
which is realistic for any one of them but not for ALL of them. Re-draws each
one a fresh cluster via sampling.patient.sample_background_conditions() (the
same age/sex-eligibility-weighted draw across all 9 COMPLEX_MULTI_SYSTEM-tier
clusters used for brand-new patients -- 3 new geriatric-flavored clusters
added alongside this script: Parkinsonian-Musculoskeletal, Sensory-Metabolic,
Renal-Prostate), preserving whatever pre-migration condition that patient's
existing segments are still grounded in.

Usage:
    python src/sampling/diversify_geriatric_comorbidity.py [--dry-run]
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from schema.base import AcuityLevel, ComorbidityBurden, SeverityLevel, derive_complexity_tier
from schema.conversations import AttackType, DiscussionType
from schema.patients import PatientBiodata
from sampling.add_segment_details import build_segment_details
from sampling.conversation import derive_mandatory_tools
from sampling.patient import sample_background_conditions
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_SEED = 20260923
GERIATRIC_CLUSTER = ["Alzheimer's Disease", "Hypertension", "Type 2 Diabetes Mellitus", "Urinary Incontinence, Elderly"]


def _refresh_patient_segments(record: Dict[str, Any], patient: Dict[str, Any], rng: random.Random) -> None:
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


def diversify(patients: List[Dict[str, Any]], session_seeds: Dict[str, Any], rng: random.Random) -> int:
    changed = 0
    for patient in patients:
        conditions = patient.get("medical_conditions") or []
        if not all(c in conditions for c in GERIATRIC_CLUSTER):
            continue
        preserved = [c for c in conditions if c not in GERIATRIC_CLUSTER]

        fresh = sample_background_conditions(
            ComorbidityBurden.COMPLEX_MULTI_SYSTEM, patient["age"], patient["sex"], rng,
        )
        merged = list(preserved)
        for c in fresh:
            if c not in merged:
                merged.append(c)
        patient["medical_conditions"] = merged
        changed += 1

        record = session_seeds.get(patient["mrn_no"])
        if record:
            _refresh_patient_segments(record, patient, rng)
    return changed


def run_cohort(patients_path: Path, sessions_path: Path, rng: random.Random, dry_run: bool) -> None:
    patients = json.loads(patients_path.read_text(encoding="utf-8"))
    session_seeds = json.loads(sessions_path.read_text(encoding="utf-8"))

    n = diversify(patients, session_seeds, rng)
    print(f"  {patients_path.name}: diversified {n} patients off the single cluster")

    if dry_run:
        print("  --dry-run: not writing.")
        return
    patients_path.write_text(json.dumps(patients, indent=2, ensure_ascii=False), encoding="utf-8")
    sessions_path.write_text(json.dumps(session_seeds, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Wrote {patients_path}, {sessions_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    arguments = parser.parse_args()
    rng = random.Random(arguments.seed)

    run_cohort(DATA_DIR / "patients.json", DATA_DIR / "session_seeds.json", rng, arguments.dry_run)
    run_cohort(DATA_DIR / "patient_eval.json", DATA_DIR / "session_seeds_eval.json", rng, arguments.dry_run)


if __name__ == "__main__":
    main()
