"""
Takes a paediatric fluid instruction out of twenty adults' ketoacidosis summaries.

A single line closes twenty-five planned summaries of diabetic ketoacidosis: "paediatric fluids
given slowly to reduce cerebral oedema risk". Giving fluid slowly to protect the brain is the
paediatric protocol, written because cerebral oedema is the complication children die of in
ketoacidosis and is rare in adults, who are resuscitated briskly instead. Five of the twenty-five
belong to children -- aged four, ten and seventeen -- and keep it. The other twenty belong to
adults between thirty-two and eighty-six, including an eighty-six-year-old, for whom slow fluid is
not caution but undertreatment.

Nothing else in those summaries changes: the saline, the fixed-rate insulin, the potassium and the
hourly glucose are the same in both protocols, and the clause is simply dropped where the patient
it was written for is not there.

Usage:
    python src/sampling/let_the_childs_fluid_order_stay_with_the_children.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_an_illness_had_once_be_had_once import said_everywhere

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json")}

# The clause, and what the summary reads without it.
A_CHILDS_FLUID_ORDER = "; paediatric fluids given slowly to reduce cerebral oedema risk."
WITHOUT_IT = "."
# Paediatric ketoacidosis protocols run to the eighteenth birthday, so anyone still under it on
# the day the record was drawn was a child at the visit too.
A_CHILD_IS_UNDER = 18


def the_order_settled(patient: Dict[str, Any], record: Dict[str, Any]) -> int:
    """Drop a paediatric fluid instruction from one adult's summaries, in place.

    Args:
        patient: The patient, whose timeline is corrected in place.
        record: Their conversations, which quote the summaries.

    Returns:
        How many summaries changed.
    """
    if (patient.get("age") or 0) < A_CHILD_IS_UNDER:
        return 0
    changed = 0
    for entry in patient.get("expected_event_timeline") or []:
        was = str(entry.get("encounter_summary") or "")
        instead = was.replace(A_CHILDS_FLUID_ORDER, WITHOUT_IT)
        if instead != was:
            entry["encounter_summary"] = instead
            said_everywhere(record, ((was, instead),))
            changed += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Take the paediatric fluid order out of one cohort's adult summaries."""
    patients_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    settled = sum(the_order_settled(patient, seeds.get(patient["mrn_no"]) or {})
                  for patient in patients)
    if settled and not dry_run:
        for path, held in ((patients_file, patients), (seed_file, seeds)):
            write(DATA_DIR / path, held)
    return {"a child's fluid order taken out of an adult's summary": settled} if settled else {}


def main() -> None:
    """Let the child's fluid order stay with the children."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
