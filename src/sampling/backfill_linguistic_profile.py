"""
Backfills the new per-patient `linguistic_profile` field (sampling.conversation.
sample_linguistic_profile) onto every one of the 500 existing patient records in
data/session_seeds.json -- the same once-per-patient trait build_session_seeds.py now
assigns for newly-generated patients, added here so already-existing patients get one too
rather than being left without a chat style while every new patient has one.

Not a zero-entropy derivation (unlike backfill_triage_category.py): sample_linguistic_profile
draws from real randomness on top of each patient's already-existing persona signals
(digital_access, health_literacy, disposition, traditional_medicine_use), so this needs a
fixed seed for reproducibility rather than being a pure function of existing fields.

Usage:
    python src/sampling/backfill_linguistic_profile.py [--seed N] [--dry-run]
"""

import argparse
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.patients_store import load_patients
from data.session_seeds_store import load_session_seeds, save_session_seeds
from schema.patients import PatientBiodata
from sampling.conversation import sample_linguistic_profile

DEFAULT_SEED = 20260807


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    session_seeds = load_session_seeds()
    patients_by_mrn = {p["mrn_no"]: p for p in load_patients()}
    rng = random.Random(args.seed)

    chat_style_counts: Counter = Counter()
    n_backfilled = 0
    n_skipped_no_patient = 0
    n_already_had_one = 0

    for mrn_no, record in session_seeds.items():
        if "linguistic_profile" in record:
            n_already_had_one += 1
            chat_style_counts[record["linguistic_profile"]["chat_style"]] += 1
            continue
        raw_patient = patients_by_mrn.get(mrn_no)
        if raw_patient is None:
            n_skipped_no_patient += 1
            continue
        patient = PatientBiodata.model_validate(raw_patient)
        profile = sample_linguistic_profile(patient, rng)
        record["linguistic_profile"] = profile
        chat_style_counts[profile["chat_style"]] += 1
        n_backfilled += 1

    print(f"Backfilled linguistic_profile on {n_backfilled} patient records "
          f"({n_already_had_one} already had one, {n_skipped_no_patient} skipped -- no matching patient record).")
    print("\nResulting chat_style distribution:")
    total = sum(chat_style_counts.values())
    for style, count in chat_style_counts.most_common():
        print(f"  {style:35s} {count:4d}  ({100 * count / total:.1f}%)")

    if args.dry_run:
        print("\n--dry-run: not writing session_seeds.json.")
        return

    save_session_seeds(session_seeds)
    print("\nWrote linguistic_profile to src/data/session_seeds.json.")


if __name__ == "__main__":
    main()
