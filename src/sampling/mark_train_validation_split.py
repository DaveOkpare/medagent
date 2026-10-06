"""
Holds a tenth of the patients out of training, whole, as the validation split.

The split used to be drawn session by session, and a patient's other sessions stayed in training.
That leaks: all 392 patients with a validation session also had a training one, 279 of the 620
validation citations pointed at a visit training had already seen, and 30 validation segments looked
back at a conversation training held. A model measured on that is being asked about people it has
already met.

So the unit is the patient. Every session a held-out patient has is held out with them, and nothing
in validation -- not a visit, not an earlier conversation, not a clinician, not a household -- is
anything training was shown.

The sample is stratified so what validation tests still mirrors the corpus. A patient is filed by
their complexity tier and by whether they have a clinical record at all, because those two decide
what their sessions can be about: a Tier 1 patient with no record cannot carry a chart-grounded
conversation, and holding out too many of either would leave validation measuring something the
training distribution does not contain.

Usage:
    python src/sampling/mark_train_validation_split.py [--fraction 0.1] [--seed N] [--dry-run]
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.corpus_files import write

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SESSIONS_PATH = DATA_DIR / "session_seeds.json"
PATIENTS_PATH = DATA_DIR / "patients.json"


def patient_stratum(patient: Dict[str, Any]) -> Tuple[str, bool]:
    """What kind of patient this is, for keeping validation's mix like the corpus's.

    Args:
        patient: The patient's biodata entry.

    Returns:
        Their complexity tier, and whether they have a clinical record to ground a conversation in.
    """
    return str(patient.get("tier") or "unknown"), bool(patient.get("has_clinical_notes"))


def held_out_patients(patients: List[Dict[str, Any]], fraction: float,
                      rng: random.Random) -> Set[str]:
    """Which patients are kept out of training entirely.

    Args:
        patients: The cohort's biodata entries.
        fraction: What share of each stratum to hold out.
        rng: The source of the draw, seeded by the caller so a run repeats.

    Returns:
        The record numbers held out.
    """
    by_stratum: Dict[Tuple[str, bool], List[str]] = defaultdict(list)
    for patient in patients:
        by_stratum[patient_stratum(patient)].append(patient["mrn_no"])
    held: Set[str] = set()
    for stratum in sorted(by_stratum):
        members = sorted(by_stratum[stratum])
        rng.shuffle(members)
        held.update(members[:round(len(members) * fraction)])
    return held


def _marked(session_seeds: Dict[str, Any], held: Set[str]) -> Tuple[int, int]:
    """Mark every session of a held-out patient, and clear the rest. Returns (held, in all)."""
    sessions = marked = 0
    for mrn_no, record in session_seeds.items():
        for session in record.get("sessions") or []:
            sessions += 1
            session["is_eval"] = mrn_no in held
            marked += session["is_eval"]
    return marked, sessions


def main() -> None:
    """Hold a tenth of the patients out of training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=20260912)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()

    patients = json.loads(PATIENTS_PATH.read_text(encoding="utf-8"))
    session_seeds = json.loads(SESSIONS_PATH.read_text(encoding="utf-8"))
    held = held_out_patients(patients, arguments.fraction, random.Random(arguments.seed))
    marked, sessions = _marked(session_seeds, held)

    print(json.dumps({"patients_held_out": len(held), "patients": len(patients),
                      "sessions_held_out": marked, "sessions": sessions,
                      "share_of_sessions": round(100 * marked / max(1, sessions), 1)}, indent=1))
    if arguments.dry_run:
        print("--dry-run: not writing.")
        return
    write(SESSIONS_PATH, session_seeds)


if __name__ == "__main__":
    main()
