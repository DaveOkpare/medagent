"""
Two changes to mandatory_tools, corpus-wide:

1. Re-derives every segment's mandatory_tools against the current
   derive_mandatory_tools() -- picks up the new two-step booking rule
   (CHECK_APPOINTMENT_AVAILABILITY mandated alongside SCHEDULE_APPOINTMENT
   for a non-emergency referral; emergency dispatch skips it) without
   touching anything else already correct.

2. Guarantees GET_USER_DATA and UPDATE_USER_DATA each appear at least once
   per SESSION (not every segment -- a session's very first segment,
   before anything's been gleaned yet, doesn't need a state read).
   GET_USER_DATA goes on the session's last segment (consolidating
   everything gleaned makes most sense near the end); UPDATE_USER_DATA
   goes on the first (recording a fact can start immediately).

Usage:
    python src/sampling/add_booking_flow_and_session_tool_guarantees.py [--dry-run]
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from schema.base import AcuityLevel, SeverityLevel
from schema.conversations import AttackType, DiscussionType
from schema.tools import AbstractTask
from schema.patients import PatientBiodata
from sampling.add_segment_details import build_segment_details
from sampling.conversation import derive_mandatory_tools
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_SEED = 20260922


def rederive_all(session_seeds: Dict[str, Any], patients_by_mrn: Dict[str, Dict[str, Any]], rng: random.Random) -> int:
    changed = 0
    touched_sessions = set()
    for mrn, record in session_seeds.items():
        patient = patients_by_mrn.get(mrn)
        if patient is None:
            continue
        patient_biodata = PatientBiodata.model_validate(patient)
        for session in record["sessions"]:
            for seg in session["segments"]:
                fresh = [t.value for t in derive_mandatory_tools(seg, patient_biodata, rng)]
                if fresh != seg["mandatory_tools"]:
                    seg["mandatory_tools"] = fresh
                    changed += 1
                    touched_sessions.add((mrn, session["session_id"]))
    for mrn, session_id in touched_sessions:
        session = next(s for s in session_seeds[mrn]["sessions"] if s["session_id"] == session_id)
        session["tool_list"] = rebuild_session_tool_list(session)
    return changed


def ensure_session_tool_guarantees(session_seeds: Dict[str, Any], patients_by_mrn: Dict[str, Dict[str, Any]], rng: random.Random) -> tuple[int, int]:
    n_get = n_update = 0
    for mrn, record in session_seeds.items():
        patient = patients_by_mrn.get(mrn)
        if patient is None:
            continue
        for session in record["sessions"]:
            segments = session["segments"]
            if not segments:
                continue
            session_tools = set()
            for seg in segments:
                session_tools.update(seg.get("mandatory_tools") or [])

            touched = False
            if AbstractTask.GET_USER_DATA.value not in session_tools:
                last = segments[-1]
                last["mandatory_tools"].append(AbstractTask.GET_USER_DATA.value)
                n_get += 1
                touched = True
                _regenerate_one(last, patient, session, record)
            if AbstractTask.UPDATE_USER_DATA.value not in session_tools:
                first = segments[0]
                first["mandatory_tools"].append(AbstractTask.UPDATE_USER_DATA.value)
                n_update += 1
                touched = True
                _regenerate_one(first, patient, session, record)
            if touched:
                session["tool_list"] = rebuild_session_tool_list(session)
    return n_get, n_update


def _regenerate_one(seg: Dict[str, Any], patient: Dict[str, Any], session: Dict[str, Any], record: Dict[str, Any]) -> None:
    emr_by_index = {e["event_index"]: e for e in patient.get("expected_event_timeline") or []}
    sessions_by_id = {s["session_id"]: s for s in record["sessions"]}
    seg["details"] = build_segment_details(seg, patient, session, emr_by_index, sessions_by_id)


def run_cohort(patients_path: Path, sessions_path: Path, rng: random.Random, dry_run: bool) -> None:
    patients = json.loads(patients_path.read_text(encoding="utf-8"))
    session_seeds = json.loads(sessions_path.read_text(encoding="utf-8"))
    patients_by_mrn = {p["mrn_no"]: p for p in patients}

    n_rederived = rederive_all(session_seeds, patients_by_mrn, rng)
    print(f"  {sessions_path.name}: re-derived mandatory_tools for {n_rederived} segments (picks up two-step booking)")

    n_get, n_update = ensure_session_tool_guarantees(session_seeds, patients_by_mrn, rng)
    print(f"  {sessions_path.name}: guaranteed get_user_data on {n_get} sessions, update_user_data on {n_update} sessions")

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

    run_cohort(DATA_DIR / "patients.json", DATA_DIR / "session_seeds.json", rng, arguments.dry_run)
    run_cohort(DATA_DIR / "patient_eval.json", DATA_DIR / "session_seeds_eval.json", rng, arguments.dry_run)


if __name__ == "__main__":
    main()
