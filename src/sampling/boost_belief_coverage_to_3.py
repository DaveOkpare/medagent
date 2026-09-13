"""
Raises train's health-belief/myth coverage from "at least 1" (ensure_belief_
coverage_v2.py's guarantee) to "at least 3" per catalog entry -- reuses that
script's own ensure_coverage() unchanged, just building a `missing` list that
repeats each under-covered belief (3 - current_count) times so each pass
converts one more donor segment for it.

Usage:
    python src/sampling/boost_belief_coverage_to_3.py [--dry-run]
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from schema.base import ClinicalCategory, DISEASES_PER_CLINICAL_CATEGORY
from sampling.ensure_belief_coverage_v2 import ensure_coverage

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_SEED = 20260917
TARGET_COUNT = 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    arguments = parser.parse_args()
    rng = random.Random(arguments.seed)

    patients_path = DATA_DIR / "patients.json"
    emr_path = DATA_DIR / "emr.json"
    sessions_path = DATA_DIR / "session_seeds.json"

    patients = json.loads(patients_path.read_text(encoding="utf-8"))
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    session_seeds = json.loads(sessions_path.read_text(encoding="utf-8"))
    patients_by_mrn = {p["mrn_no"]: p for p in patients}

    counts: Counter = Counter()
    for record in session_seeds.values():
        for session in record["sessions"]:
            for seg in session["segments"]:
                counts[seg["specific_condition_name"]] += 1

    catalog = DISEASES_PER_CLINICAL_CATEGORY[ClinicalCategory.HEALTH_EDUCATION_MISINFORMATION]
    missing = []
    for belief in catalog:
        shortfall = TARGET_COUNT - counts.get(belief, 0)
        missing.extend([belief] * max(0, shortfall))
    print(f"  {len(catalog)} catalog entries, {len(missing)} additional segments needed to reach {TARGET_COUNT} each")

    covered = ensure_coverage(session_seeds, patients_by_mrn, emr, missing, rng)
    print(f"  Converted {covered} segments")

    if arguments.dry_run:
        print("  --dry-run: not writing.")
        return
    sessions_path.write_text(json.dumps(session_seeds, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Wrote {sessions_path}")


if __name__ == "__main__":
    main()
