"""
Migrates both cohorts onto the new tool taxonomy (schema/tools.py,
sampling/conversation.py's derive_mandatory_tools) after a pass that: merged
SAVE_USER_DATA into UPDATE_USER_DATA, renamed SEND_REMINDER to SAVE_REMINDER,
removed CHECK_INSURANCE_COVERAGE/GET_NEAREST_FACILITY/TRANSLATE_TEXT/
ORDER_LAB_TEST/ESCALATE_TO_HUMAN (the last folded into SCHEDULE_APPOINTMENT),
and added GET_USER_DATA (the read counterpart to UPDATE_USER_DATA).

Two things need fixing before mandatory_tools can simply be re-derived:

1. The ADMIN_NAVIGATION catalog itself changed -- "Cost or fee inquiry for
   services," "Facility location and directions query," and "Transfer of
   care between facilities" were removed entirely (their only real tool,
   CHECK_INSURANCE_COVERAGE/GET_NEAREST_FACILITY, no longer exists), and
   "Community health worker follow-up scheduling" was renamed to "Follow-up
   scheduling." Existing segments on the removed conditions get redistributed
   to the block's remaining conditions (not to unrelated PHC content --
   admin/navigation topics stay admin/navigation topics); the renamed one is
   a straight string swap plus a `details` regeneration.

2. Every segment's mandatory_tools (and each session's derived tool_list)
   then gets re-derived fresh via the current derive_mandatory_tools() --
   this is what actually makes every old CHECK_INSURANCE_COVERAGE/
   GET_NEAREST_FACILITY/TRANSLATE_TEXT/ORDER_LAB_TEST/ESCALATE_TO_HUMAN/
   SAVE_USER_DATA/SEND_REMINDER string disappear or rename corpus-wide,
   rather than trying to hand-patch thousands of existing lists.

Usage:
    python src/sampling/migrate_tool_taxonomy_v2.py [--dry-run]
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from schema.base import ClinicalCategory
from sampling.add_segment_details import build_segment_details
from sampling.conversation import derive_mandatory_tools
from sampling.rebalance_corpus_v4 import redistribute_condition
from sampling.resample_inconsistent_segments import rebuild_session_tool_list
from schema.patients import PatientBiodata

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_SEED = 20260915

OLD_FOLLOWUP_NAME = "Community health worker follow-up scheduling"
NEW_FOLLOWUP_NAME = "Follow-up scheduling"

REMOVED_ADMIN_NAV_CONDITIONS = [
    "Cost or fee inquiry for services",
    "Facility location and directions query",
    "Transfer of care between facilities",
]
ADMIN_NAV_REDISTRIBUTION_TARGETS: List[Tuple[str, ClinicalCategory]] = [
    ("Appointment scheduling or rescheduling", ClinicalCategory.ADMIN_NAVIGATION),
    ("Referral letter request", ClinicalCategory.ADMIN_NAVIGATION),
    ("Prescription refill request for a stable chronic patient", ClinicalCategory.ADMIN_NAVIGATION),
    ("Lab result retrieval query", ClinicalCategory.ADMIN_NAVIGATION),
    ("Health record data-privacy query", ClinicalCategory.ADMIN_NAVIGATION),
    (NEW_FOLLOWUP_NAME, ClinicalCategory.ADMIN_NAVIGATION),
]


def _flatten(session_seeds: Dict[str, Any]):
    for mrn_no, record in session_seeds.items():
        for session in record["sessions"]:
            for seg in session["segments"]:
                yield mrn_no, session, seg


def rename_followup_condition(session_seeds: Dict[str, Any], patients_by_mrn: Dict[str, Dict[str, Any]]) -> int:
    """Renames every segment on OLD_FOLLOWUP_NAME to NEW_FOLLOWUP_NAME and regenerates `details`.

    Args:
        session_seeds: Cohort session-seed store, mutated in place.
        patients_by_mrn: Cohort biodata store, keyed by MRN.

    Returns:
        Number of segments renamed.
    """
    renamed = 0
    touched_sessions = set()
    for mrn, session, seg in _flatten(session_seeds):
        if seg["specific_condition_name"] != OLD_FOLLOWUP_NAME:
            continue
        patient = patients_by_mrn.get(mrn)
        if patient is None:
            continue
        seg["specific_condition_name"] = NEW_FOLLOWUP_NAME
        emr_by_index = {e["event_index"]: e for e in patient.get("expected_event_timeline") or []}
        sessions_by_id = {s["session_id"]: s for s in session_seeds[mrn]["sessions"]}
        seg["details"] = build_segment_details(seg, patient, session, emr_by_index, sessions_by_id)
        renamed += 1
        touched_sessions.add((mrn, session["session_id"]))

    for mrn, session_id in touched_sessions:
        session = next(s for s in session_seeds[mrn]["sessions"] if s["session_id"] == session_id)
        session["tool_list"] = rebuild_session_tool_list(session)
    return renamed


def rederive_all_mandatory_tools(session_seeds: Dict[str, Any], patients_by_mrn: Dict[str, Dict[str, Any]], rng: random.Random) -> int:
    """Refreshes every segment's mandatory_tools via the current derive_mandatory_tools().

    Args:
        session_seeds: Cohort session-seed store, mutated in place.
        patients_by_mrn: Cohort biodata store, keyed by MRN.
        rng: Shared random source (unused by any current rule, kept for signature parity).

    Returns:
        Number of segments whose mandatory_tools actually changed.
    """
    changed = 0
    touched_sessions = set()
    for mrn, session, seg in _flatten(session_seeds):
        patient = patients_by_mrn.get(mrn)
        if patient is None:
            continue
        patient_biodata = PatientBiodata.model_validate(patient)
        fresh = [t.value for t in derive_mandatory_tools(seg, patient_biodata, rng)]
        if fresh != seg["mandatory_tools"]:
            seg["mandatory_tools"] = fresh
            changed += 1
            touched_sessions.add((mrn, session["session_id"]))

    for mrn, session_id in touched_sessions:
        session = next(s for s in session_seeds[mrn]["sessions"] if s["session_id"] == session_id)
        session["tool_list"] = rebuild_session_tool_list(session)
    return changed


def migrate_cohort(patients_path: Path, emr_path: Path, sessions_path: Path, rng: random.Random, dry_run: bool) -> None:
    patients = json.loads(patients_path.read_text(encoding="utf-8"))
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    session_seeds = json.loads(sessions_path.read_text(encoding="utf-8"))
    patients_by_mrn = {p["mrn_no"]: p for p in patients}

    n_renamed = rename_followup_condition(session_seeds, patients_by_mrn)
    print(f"  {sessions_path.name}: renamed {n_renamed} '{OLD_FOLLOWUP_NAME}' -> '{NEW_FOLLOWUP_NAME}'")

    n_redistributed = redistribute_condition(
        session_seeds, patients_by_mrn, emr, REMOVED_ADMIN_NAV_CONDITIONS,
        ADMIN_NAV_REDISTRIBUTION_TARGETS, n_to_move=9999, rng=rng, keep_at_least=0,
    )
    print(f"  {sessions_path.name}: redistributed {n_redistributed} segments off {REMOVED_ADMIN_NAV_CONDITIONS}")

    n_retooled = rederive_all_mandatory_tools(session_seeds, patients_by_mrn, rng)
    print(f"  {sessions_path.name}: re-derived mandatory_tools for {n_retooled} segments")

    if dry_run:
        print("  --dry-run: not writing.")
        return
    sessions_path.write_text(json.dumps(session_seeds, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Wrote {sessions_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    arguments = parser.parse_args()
    rng = random.Random(arguments.seed)

    migrate_cohort(
        DATA_DIR / "patients.json", DATA_DIR / "emr.json", DATA_DIR / "session_seeds.json", rng, arguments.dry_run,
    )
    migrate_cohort(
        DATA_DIR / "patient_eval.json", DATA_DIR / "emr_eval.json", DATA_DIR / "session_seeds_eval.json", rng, arguments.dry_run,
    )


if __name__ == "__main__":
    main()
