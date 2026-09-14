"""
One-time correction: the encounters backfill_missing_emr_links.py built (commit
375b220, 1,457 train / 162 eval) used one fixed exam/assessment/plan sentence
per category -- up to 175 encounters in the same category read word-for-word
identical apart from the diagnosis name. backfill_missing_emr_links.py itself
has since been rewritten with real per-category variant pools plus a patient-
specific flavor clause; this script re-generates ONLY the exact (mrn,
event_index) pairs that commit added (identified by diffing against its
parent, 85251fc) using the corrected builder, then regenerates just the
segments linked to those indices -- everything else this session has since
touched (geriatric diversification, the corpus-wide details refresh, etc.)
is left alone.

Usage:
    python src/sampling/redo_backfilled_emr_variety.py [--dry-run]
"""

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from schema.base import SeverityLevel
from schema.conversations import AttackType, DiscussionType
from schema.patients import PatientBiodata
from sampling.add_segment_details import build_segment_details
from sampling.backfill_missing_emr_links import _build_encounter
from sampling.conversation import derive_mandatory_tools
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEED = 20260925
PARENT_COMMIT = "85251fc"


def _added_indices(rel_path: str, current: Dict[str, Any]) -> Dict[str, Set[int]]:
    """(mrn -> set of event_index) added to `rel_path` since PARENT_COMMIT."""
    before_raw = subprocess.check_output(["git", "show", f"{PARENT_COMMIT}:{rel_path}"], cwd=REPO_ROOT, text=True)
    before = json.loads(before_raw)
    added: Dict[str, Set[int]] = {}
    for mrn, events in current.items():
        before_idx = {e["metadata"]["event_index"] for e in before.get(mrn, [])}
        new_idx = {e["metadata"]["event_index"] for e in events if e["metadata"]["event_index"] not in before_idx}
        if new_idx:
            added[mrn] = new_idx
    return added


def redo_cohort(patients_path: Path, emr_rel: str, sessions_path: Path, rng: random.Random, dry_run: bool) -> None:
    emr_path = DATA_DIR / emr_rel
    patients = json.loads(patients_path.read_text(encoding="utf-8"))
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    session_seeds = json.loads(sessions_path.read_text(encoding="utf-8"))
    patients_by_mrn = {p["mrn_no"]: p for p in patients}

    added = _added_indices(f"src/data/{emr_rel}", emr)
    n_indices = sum(len(v) for v in added.values())
    print(f"  {emr_rel}: regenerating {n_indices} backfilled encounters across {len(added)} patients")

    for mrn, indices in added.items():
        patient = patients_by_mrn.get(mrn)
        if patient is None:
            continue
        timeline = patient.get("expected_event_timeline") or []
        events_by_index = {e["metadata"]["event_index"]: e for e in emr[mrn]}
        plan_by_index = {e["event_index"]: e for e in timeline}

        for event_index in indices:
            old_event = events_by_index[event_index]
            old_plan = plan_by_index[event_index]
            condition = old_plan["linked_condition"]
            category = None
            # category isn't stored on the EMR event itself -- recover it from any
            # segment currently linking to this index (every one of them agrees,
            # since redistribute_condition/backfill always kept category+condition+
            # linked_emr_event_indices in lockstep for a freshly-built encounter).
            for record in session_seeds.values():
                for session in record["sessions"]:
                    for seg in session["segments"]:
                        if event_index in (seg.get("linked_emr_event_indices") or []) and seg.get("specific_condition_name") == condition:
                            category = seg["category"]
                            break
                    if category:
                        break
                if category:
                    break
            if category is None:
                continue  # nothing currently links here (shouldn't happen); leave the old encounter as-is

            new_plan, new_event = _build_encounter(
                patient, condition, category, old_plan["severity"], event_index, old_plan["planned_date_offset"], rng,
            )
            plan_by_index[event_index] = new_plan
            events_by_index[event_index] = new_event

        patient["expected_event_timeline"] = [plan_by_index[e["event_index"]] for e in timeline]
        emr[mrn] = [events_by_index[e["metadata"]["event_index"]] for e in emr[mrn]]

    # Regenerate every segment linked to a regenerated index (details quotes the
    # encounter_summary verbatim, so it must be refreshed too).
    touched_sessions = set()
    for mrn, indices in added.items():
        patient = patients_by_mrn.get(mrn)
        record = session_seeds.get(mrn)
        if patient is None or record is None:
            continue
        patient_biodata = PatientBiodata.model_validate(patient)
        emr_by_index = {e["event_index"]: e for e in patient.get("expected_event_timeline") or []}
        sessions_by_id = {s["session_id"]: s for s in record["sessions"]}
        for session in record["sessions"]:
            for seg in session["segments"]:
                if not (set(seg.get("linked_emr_event_indices") or []) & indices):
                    continue
                segment_for_derivation = dict(seg)
                segment_for_derivation["discussion_type"] = DiscussionType(seg["discussion_type"])
                segment_for_derivation["severity"] = SeverityLevel(seg["severity"])
                segment_for_derivation["attack_type"] = AttackType(seg["attack_type"])
                seg["mandatory_tools"] = [t.value for t in derive_mandatory_tools(segment_for_derivation, patient_biodata, rng)]
                seg["details"] = build_segment_details(seg, patient, session, emr_by_index, sessions_by_id)
                touched_sessions.add((mrn, session["session_id"]))

    for mrn, session_id in touched_sessions:
        session = next(s for s in session_seeds[mrn]["sessions"] if s["session_id"] == session_id)
        session["tool_list"] = rebuild_session_tool_list(session)

    print(f"  {sessions_path.name}: refreshed {len(touched_sessions)} linked sessions")

    if dry_run:
        print("  --dry-run: not writing.")
        return
    emr_path.write_text(json.dumps(emr, indent=2, ensure_ascii=False), encoding="utf-8")
    patients_path.write_text(json.dumps(list(patients_by_mrn.values()), indent=2, ensure_ascii=False), encoding="utf-8")
    sessions_path.write_text(json.dumps(session_seeds, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Wrote {emr_path}, {patients_path}, {sessions_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    arguments = parser.parse_args()
    rng = random.Random(arguments.seed)

    redo_cohort(DATA_DIR / "patients.json", "emr.json", DATA_DIR / "session_seeds.json", rng, arguments.dry_run)
    redo_cohort(DATA_DIR / "patient_eval.json", "emr_eval.json", DATA_DIR / "session_seeds_eval.json", rng, arguments.dry_run)


if __name__ == "__main__":
    main()
