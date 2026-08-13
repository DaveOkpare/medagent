"""
One-time backfill for a real bug in sampling/build_session_seeds.py:
AssistantIdentity was assigned via `rng.choice(identity_pool)` -- fully
nationality-blind. Root cause fixed alongside this script (see
build_session_seeds.py + data/nationality_market_fit.py); this backfills the
363/500 patients (73%) already generated under the old, unfiltered behavior,
e.g. a Ugandan patient whose assistant's stated primary_market was bare
"South Africa", or a Nigerian patient on a "Horn of Africa" product -- both
read as a real incoherence to a reviewing physician (why would a Ugandan
resident be a daily user of a South-Africa-only health app?).

`assistant_identity` is stored ONCE per patient (data/session_seeds.json's
top-level `{"assistant_identity": ..., "sessions": [...]}` per mrn_no), reused
across every one of their sessions -- so this is a single per-patient
reassignment, not a per-session/per-segment sweep. No uniqueness constraint on
identity_id across patients (same as the original random assignment): many
real users share the same app.

Usage:
    python src/sampling/fix_nationality_market_mismatches.py [--seed N] [--dry-run]
"""

import argparse
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.assistant_identities_store import load_assistant_identities
from data.nationality_market_fit import market_fits_nationality
from data.patients_store import load_patients
from data.session_seeds_store import load_session_seeds, save_session_seeds

DEFAULT_SEED = 20260811


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    session_seeds = load_session_seeds()
    patients_by_mrn = {p["mrn_no"]: p for p in load_patients()}
    identity_pool = load_assistant_identities()
    rng = random.Random(args.seed)

    changelog: List[str] = []
    n_checked = 0
    n_fixed = 0

    for mrn_no, record in session_seeds.items():
        patient = patients_by_mrn.get(mrn_no)
        if patient is None:
            continue
        n_checked += 1
        current = record["assistant_identity"]
        if market_fits_nationality(current["primary_market"], patient["nationality"]):
            continue

        fitting = [i for i in identity_pool if market_fits_nationality(i["primary_market"], patient["nationality"])]
        if not fitting:
            continue  # nationality_market_fit.py has no entry for this nationality -- nothing safer to switch to
        new_identity = rng.choice(fitting)
        changelog.append(
            f"{mrn_no} ({patient['nationality']}): '{current['company_name']}' ({current['primary_market']}) "
            f"-> '{new_identity['company_name']}' ({new_identity['primary_market']})"
        )
        record["assistant_identity"] = new_identity
        n_fixed += 1

    print(f"Checked {n_checked} patients. Reassigned {n_fixed} mismatched assistant identities.")
    for line in changelog[:20]:
        print("  " + line)
    if len(changelog) > 20:
        print(f"  ... and {len(changelog) - 20} more")

    if args.dry_run:
        print("\n--dry-run: not writing session_seeds.json.")
        return

    save_session_seeds(session_seeds)
    print("\nWrote fixes to data/session_seeds.json.")


if __name__ == "__main__":
    main()
