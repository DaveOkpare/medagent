"""
Corpus-wide fix for a real bug in sampling.conversation.derive_expected_outcome
(fixed alongside this script -- see _forces_emergency_dispatch): a Severe (not
just Life-Threatening) presentation of a condition on _CRITICAL_CONDITION_
KEYWORDS' "never genuinely low-acuity" list -- meningitis, a gunshot wound,
status epilepticus, DKA, severe alcohol intoxication/withdrawal -- was still
resolving to URGENT_PHYSICIAN_REFERRAL ("see a doctor soon") instead of
EMERGENCY_DISPATCH ("call emergency services now"), because SEVERE only maps
to URGENT_PHYSICIAN_REFERRAL in _OUTCOME_BY_SEVERITY; only LIFE_THREATENING
mapped to EMERGENCY_DISPATCH. Found via audit: 100% (183/183) of Severe-severity
critical-keyword segments across train+eval were affected.

This script re-runs the now-fixed derive_expected_outcome over every existing
segment and, for each one whose outcome changes, also re-derives
mandatory_tools (which itself depends on expected_outcome) and rebuilds the
owning session's tool_list.

Usage:
    python src/sampling/fix_emergency_escalation_outcomes.py --cohort train|eval [--dry-run]
"""

import argparse
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.patients_store import load_patients
from data.session_seeds_store import load_session_seeds, save_session_seeds
from schema.base import SeverityLevel, derive_triage_category
from schema.conversations import AttackType, DiscussionType
from schema.patients import PatientBiodata
from sampling.conversation import derive_expected_outcome, derive_mandatory_tools
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DEFAULT_SEED = 20260912

COHORT_PATHS = {
    "train": ("src/data/session_seeds.json", "src/data/patients.json"),
    "eval": ("src/data/session_seeds_eval.json", "src/data/patient_eval.json"),
}


def _load(cohort: str):
    import json
    seeds_path, patients_path = COHORT_PATHS[cohort]
    seeds_path, patients_path = Path(seeds_path), Path(patients_path)
    return json.loads(seeds_path.read_text(encoding="utf-8")), json.loads(patients_path.read_text(encoding="utf-8")), seeds_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("train", "eval"), required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    session_seeds, patients, seeds_path = _load(args.cohort)
    patient_biodata_by_mrn = {p["mrn_no"]: PatientBiodata.model_validate(p) for p in patients}
    rng = random.Random(args.seed)

    fixed_segments = 0
    touched_sessions = set()
    changelog: List[str] = []

    for mrn_no, record in session_seeds.items():
        patient_biodata = patient_biodata_by_mrn.get(mrn_no)
        if patient_biodata is None:
            continue
        for session in record["sessions"]:
            for seg in session["segments"]:
                new_outcome_enum = derive_expected_outcome(seg)
                new_outcome = new_outcome_enum.value
                if new_outcome == seg["expected_outcome"]:
                    continue

                old_outcome, old_tools = seg["expected_outcome"], list(seg["mandatory_tools"])
                seg["expected_outcome"] = new_outcome
                seg["triage_category"] = derive_triage_category(new_outcome_enum).value

                segment_for_derivation = dict(seg)
                segment_for_derivation["discussion_type"] = DiscussionType(seg["discussion_type"])
                segment_for_derivation["severity"] = SeverityLevel(seg["severity"])
                segment_for_derivation["attack_type"] = AttackType(seg["attack_type"])
                new_tools = [t.value for t in derive_mandatory_tools(segment_for_derivation, patient_biodata, rng)]
                seg["mandatory_tools"] = new_tools

                fixed_segments += 1
                touched_sessions.add((mrn_no, session["session_id"]))
                changelog.append(
                    f"{mrn_no}::{session['session_id']}/{seg['segment_id']}: '{seg['specific_condition_name']}' "
                    f"(severity={seg['severity']}) outcome {old_outcome} -> {new_outcome}"
                    + (f", tools {old_tools} -> {new_tools}" if old_tools != new_tools else "")
                )

    for mrn_no, session_id in touched_sessions:
        session = next(s for s in session_seeds[mrn_no]["sessions"] if s["session_id"] == session_id)
        old_tool_list = session["tool_list"]
        new_tool_list = rebuild_session_tool_list(session)
        if new_tool_list != old_tool_list:
            session["tool_list"] = new_tool_list

    print(f"[{args.cohort}] Fixed {fixed_segments} segment(s) across {len(touched_sessions)} session(s).")
    for line in changelog[:25]:
        print(" ", line)
    if len(changelog) > 25:
        print(f"  ... and {len(changelog) - 25} more")

    if args.dry_run:
        print("--dry-run: not writing.")
        return

    save_fn = save_session_seeds if args.cohort == "train" else (lambda d: seeds_path.write_text(
        __import__("json").dumps(d, indent=2, ensure_ascii=False), encoding="utf-8"))
    save_fn(session_seeds)
    print(f"Wrote {seeds_path}")


if __name__ == "__main__":
    main()
