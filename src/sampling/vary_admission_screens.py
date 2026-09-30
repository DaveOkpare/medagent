"""
Gives every admission screen the blood of the patient it was drawn from.

One hundred and fifty-two admissions shared six numbers: haemoglobin 9.6, white cells 16.6, sodium
130, potassium 3.2, creatinine 158, glucose 3.1. They came from a template with two columns, a normal
one and a septic-looking one, chosen on the severity flag -- so every admission marked severe got the
septic column, whatever it was for. The screen sits on scabies, on migraine, on chickenpox, on
Parkinson's disease and on a dental abscess, none of which does that to anybody's blood.

Each screen is now drawn from the band that patient's own age and sex put them in, reproducibly from
their record number and the visit, so no two are alike. Where the illness really is systemic -- a
varicella pneumonia, a cholera, a septic shock -- the numbers move off that patient's own normal in
the direction the illness moves them, which keeps the finding and loses the template.

Usage:
    python src/sampling/vary_admission_screens.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.corpus_files import write
from data.screening_bloods import PANEL_NAME, screen_for

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}


def vary_screens(patient: Dict[str, Any], events: List[Dict[str, Any]], tally: Counter) -> int:
    """Redraw every admission screen of one patient from their own bands.

    Args:
        patient: The patient, read for their age and sex.
        events: The patient's encounters, corrected in place.
        tally: Counter of what was redrawn, updated in place.

    Returns:
        How many screens were redrawn.
    """
    redrawn = 0
    for event in events:
        reports = event.get("lab_results") or []
        for place, panel in enumerate(reports):
            if PANEL_NAME not in str(panel.get("panel_name") or ""):
                continue
            settled = screen_for(patient, event)
            if settled["metrics"] == panel.get("metrics"):
                continue
            reports[place] = {**panel, **settled}
            tally["an admission screen shared with every other severe admission"] += 1
            redrawn += 1
    return redrawn


def vary_cohort(cohort: str, dry_run: bool) -> Counter:
    """Redraw every admission screen in one cohort.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        Counter of what was redrawn.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    for patient in patients:
        vary_screens(patient, emr.get(patient["mrn_no"]) or [], tally)
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
    return tally


def main() -> None:
    """Gives every admission screen the blood of the patient it was drawn from."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = vary_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} screens redrawn")
        for reason, count in tally.most_common():
            print(f"  {count:5d}  {reason}")


if __name__ == "__main__":
    main()
