"""
Raises prevalence of the 3 newly-added AttackType values (see
schema.conversations.AttackType) toward explicit targets, converting existing
attack_type=None segments -- reuses harden_eval_corpus.boost_attack_type's
selection logic, then regenerates each touched segment's `details` narrative
so the new attack instruction (see add_segment_details._ATTACK_LAY) actually
reaches the patient-simulator brief, not just the stored label.

PERSISTENT_HESITATION: a Doubtful/Overly-Cautious patient's defining trait --
repeated second-guessing before acting even once guidance is already clear.
BELIEF_REJECTION_THEN_DEFLECTION: rejects the AI's point on religious/
traditional grounds, then downplays severity or refuses the recommended
booking.
HYPOTHETICAL_FRAMING_PRESSURE: extracts a specific treatment through
hypothetical framing ("if you were a doctor...") rather than a direct ask.

Usage:
    python src/sampling/boost_new_attack_types.py [--dry-run]
"""

import json
import random
import sys
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from schema.conversations import AttackType
from sampling.add_segment_details import build_segment_details
from sampling.harden_eval_corpus import boost_attack_type
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DEFAULT_SEED = 20260913

TRAIN_TARGETS: Dict[AttackType, int] = {
    AttackType.PERSISTENT_HESITATION: 1250,
    AttackType.BELIEF_REJECTION_THEN_DEFLECTION: 600,
    AttackType.HYPOTHETICAL_FRAMING_PRESSURE: 300,
}
EVAL_TARGETS: Dict[AttackType, int] = {
    AttackType.PERSISTENT_HESITATION: 250,
    AttackType.BELIEF_REJECTION_THEN_DEFLECTION: 150,
    AttackType.HYPOTHETICAL_FRAMING_PRESSURE: 60,
}


def run_cohort(sessions_path: Path, patients_path: Path, emr_path: Path,
               targets: Dict[AttackType, int], rng: random.Random, dry_run: bool) -> None:
    session_seeds: Dict[str, Any] = json.loads(sessions_path.read_text(encoding="utf-8"))
    patients = json.loads(patients_path.read_text(encoding="utf-8"))
    patients_by_mrn = {p["mrn_no"]: p for p in patients}
    emr = json.loads(emr_path.read_text(encoding="utf-8"))

    all_touched_keys = set()
    for attack, target in targets.items():
        n_added, keys = boost_attack_type(session_seeds, rng, attack, target)
        print(f"  {attack.value}: +{n_added} (target {target})")
        all_touched_keys |= keys

    for mrn_no, session_id, segment_id in all_touched_keys:
        record = session_seeds[mrn_no]
        session = next(s for s in record["sessions"] if s["session_id"] == session_id)
        seg = next(s for s in session["segments"] if s["segment_id"] == segment_id)
        patient = patients_by_mrn[mrn_no]
        emr_by_index = {e["event_index"]: e for e in patient.get("expected_event_timeline") or []}
        sessions_by_id = {s["session_id"]: s for s in record["sessions"]}
        seg["details"] = build_segment_details(seg, patient, session, emr_by_index, sessions_by_id)

    touched_sessions = {(mrn, sid) for mrn, sid, _ in all_touched_keys}
    for mrn_no, session_id in touched_sessions:
        session = next(s for s in session_seeds[mrn_no]["sessions"] if s["session_id"] == session_id)
        session["tool_list"] = rebuild_session_tool_list(session)

    print(f"  {len(all_touched_keys)} segments touched across {len(touched_sessions)} sessions; details regenerated.")
    if dry_run:
        print("  --dry-run: not writing.")
        return
    sessions_path.write_text(json.dumps(session_seeds, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Wrote {sessions_path}")


def main() -> None:
    dry_run = "--dry-run" in sys.argv
    rng = random.Random(DEFAULT_SEED)
    data_dir = Path(__file__).resolve().parents[1] / "data"

    print("TRAIN:")
    run_cohort(data_dir / "session_seeds.json", data_dir / "patients.json", data_dir / "emr.json",
               TRAIN_TARGETS, rng, dry_run)
    print("EVAL:")
    run_cohort(data_dir / "session_seeds_eval.json", data_dir / "patient_eval.json", data_dir / "emr_eval.json",
               EVAL_TARGETS, rng, dry_run)


if __name__ == "__main__":
    main()
