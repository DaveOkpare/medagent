"""
Adds a `booking_confirmed` flag to every ROUTINE_CLINIC_REFERRAL/
URGENT_PHYSICIAN_REFERRAL segment: True for ~50% (the assistant should
actually get a specific appointment booked and confirmed with the patient
before the segment ends), False for the rest (the referral itself lands,
but the booking stays open-ended -- hesitation, a promise to call back,
cost/logistics concerns, or the conversation just moving on). Both values
are explicit (never left absent) so the split is directly queryable.
SCHEDULE_APPOINTMENT is already mandated for both outcomes via
derive_mandatory_tools -- this flag governs whether that call resolves to
a confirmed booking or a still-open one, not whether the tool fires at all.

Usage:
    python src/sampling/add_booking_confirmation_flag.py [--dry-run]
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from sampling.add_segment_details import build_segment_details

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_SEED = 20260920
TARGET_OUTCOMES = frozenset({"ROUTINE_CLINIC_REFERRAL", "URGENT_PHYSICIAN_REFERRAL"})
CONFIRMED_SHARE = 0.5


def run_cohort(patients_path: Path, sessions_path: Path, rng: random.Random, dry_run: bool) -> None:
    patients_by_mrn: Dict[str, Dict[str, Any]] = {p["mrn_no"]: p for p in json.loads(patients_path.read_text(encoding="utf-8"))}
    session_seeds = json.loads(sessions_path.read_text(encoding="utf-8"))

    n_true = n_false = 0
    for mrn, record in session_seeds.items():
        patient = patients_by_mrn.get(mrn)
        if patient is None:
            continue
        emr_by_index = {e["event_index"]: e for e in patient.get("expected_event_timeline") or []}
        sessions_by_id = {s["session_id"]: s for s in record["sessions"]}
        for session in record["sessions"]:
            for seg in session["segments"]:
                if seg["expected_outcome"] not in TARGET_OUTCOMES:
                    continue
                confirmed = rng.random() < CONFIRMED_SHARE
                seg["booking_confirmed"] = confirmed
                seg["details"] = build_segment_details(seg, patient, session, emr_by_index, sessions_by_id)
                if confirmed:
                    n_true += 1
                else:
                    n_false += 1

    print(f"  {sessions_path.name}: booking_confirmed=True on {n_true}, False on {n_false} "
          f"({100 * n_true / max(1, n_true + n_false):.1f}% confirmed)")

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
