"""
Fixes a bug introduced across several of this session's own scripts
(add_drug_side_effect_segments.py, boost_new_attack_types.py,
add_pregnancy_cohort.py, add_pregnancy_complication_patients.py, and
build_seeds_for_patient's own initial call for the 2 brand-new patients):
build_segment_details() needs `emr_by_index` keyed by EncounterPlanItem's
flat `event_index` with an `encounter_summary` field (i.e. built from
patient["expected_event_timeline"], as build_eval_sessions.py/
build_session_seeds.py do it) -- not from the assembled EMRTimelineEvent
shape (data/emr.json, metadata.event_index, no encounter_summary field).
Passing the wrong shape silently makes `primary.get("encounter_summary")`
return None, so every affected segment's `details` fell back to the
"that visit isn't tied to one single logged record here" generic text even
though it DOES have a real linked_emr_event_indices entry.

Finds every segment with a non-empty linked_emr_event_indices whose details
still contain that fallback phrase, and regenerates `details` with the
correct emr_by_index source.

Usage:
    python src/sampling/fix_broken_emr_link_details.py [--dry-run]
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from sampling.add_segment_details import build_segment_details

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
BROKEN_PHRASE = "isn't tied to one single logged record here"


def run_cohort(sessions_path: Path, patients_path: Path, dry_run: bool) -> int:
    session_seeds: Dict[str, Any] = json.loads(sessions_path.read_text(encoding="utf-8"))
    patients_by_mrn = {p["mrn_no"]: p for p in json.loads(patients_path.read_text(encoding="utf-8"))}

    fixed = 0
    for mrn, record in session_seeds.items():
        patient = patients_by_mrn.get(mrn)
        if patient is None:
            continue
        emr_by_index = {e["event_index"]: e for e in patient.get("expected_event_timeline") or []}
        sessions_by_id = {s["session_id"]: s for s in record["sessions"]}
        for session in record["sessions"]:
            for seg in session["segments"]:
                if seg["linked_emr_event_indices"] and BROKEN_PHRASE in seg.get("details", ""):
                    seg["details"] = build_segment_details(seg, patient, session, emr_by_index, sessions_by_id)
                    fixed += 1

    print(f"  {fixed} segment(s) fixed.")
    if dry_run:
        print("  --dry-run: not writing.")
        return fixed
    sessions_path.write_text(json.dumps(session_seeds, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Wrote {sessions_path}")
    return fixed


def main() -> None:
    dry_run = "--dry-run" in sys.argv
    print("TRAIN:")
    run_cohort(DATA_DIR / "session_seeds.json", DATA_DIR / "patients.json", dry_run)
    print("EVAL:")
    run_cohort(DATA_DIR / "session_seeds_eval.json", DATA_DIR / "patient_eval.json", dry_run)


if __name__ == "__main__":
    main()
