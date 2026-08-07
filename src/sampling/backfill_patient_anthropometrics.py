"""
Backfills weight_kg/height_cm onto every one of the 500 existing patients in
data/patients.json, using sampling.patient.sample_anthropometrics (age/sex-banded
approximation -- see that function's docstring for the "not WHO growth-chart percentiles"
caveat). Same once-per-patient sampling now wired into sample_patient_skeleton() for
patients generated going forward; this backfills the patients that already existed before
weight_kg/height_cm were added to PatientBiodata.

Not a zero-entropy derivation: weight/height can't be derived FROM a patient's existing
fields (age/sex alone don't determine a specific weight), so this needs real random
sampling, hence a fixed seed for reproducibility rather than a pure backfill like
backfill_triage_category.py.

Deliberately does NOT touch data/emr.json's per-encounter VitalSigns.weight_kg/height_cm --
those are separate, already-generated LLM output for the handful of patients with a full
EMR; retroactively rewriting them to match this new baseline would need an LLM
regeneration batch job, out of scope here. See prompts.py's EMR_ENCOUNTER_NOTE_PROMPT for
the forward-looking fix (new encounters anchor to this baseline).

Usage:
    python src/sampling/backfill_patient_anthropometrics.py [--seed N] [--dry-run]
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.patients_store import DATA_PATH, load_patients, validate_patients
from sampling.patient import sample_anthropometrics

DEFAULT_SEED = 20260807


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    patients: List[Dict[str, Any]] = load_patients()
    rng = random.Random(args.seed)

    n_backfilled = 0
    n_already_had = 0
    weights: List[float] = []
    heights: List[float] = []

    for p in patients:
        if p.get("weight_kg") is not None and p.get("height_cm") is not None:
            n_already_had += 1
            weights.append(p["weight_kg"])
            heights.append(p["height_cm"])
            continue
        weight_kg, height_cm = sample_anthropometrics(p["age"], p["sex"], rng)
        p["weight_kg"] = weight_kg
        p["height_cm"] = height_cm
        weights.append(weight_kg)
        heights.append(height_cm)
        n_backfilled += 1

    print(f"Backfilled weight_kg/height_cm on {n_backfilled} patients "
          f"({n_already_had} already had both).")
    if weights:
        print(f"\nWeight (kg): min={min(weights):.1f} p50={sorted(weights)[len(weights)//2]:.1f} max={max(weights):.1f}")
        print(f"Height (cm): min={min(heights):.1f} p50={sorted(heights)[len(heights)//2]:.1f} max={max(heights):.1f}")

    validate_patients(patients)  # raises before writing if anything now fails PatientBiodata

    if args.dry_run:
        print("\n--dry-run: not writing patients.json.")
        return

    DATA_PATH.write_text(json.dumps(patients, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nWrote weight_kg/height_cm to src/data/patients.json.")


if __name__ == "__main__":
    main()
