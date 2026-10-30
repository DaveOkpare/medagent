"""
Puts fifteen orders into the dose and the unit their drug is actually given in.

**A fixed dose scaled to a body.** Tranexamic acid in trauma is one gram over ten minutes and one
gram over the next eight hours, whatever the patient weighs -- that is the dose the trials were
run at and the dose fifty-two of this corpus's records give. Four adults are ordered a fraction of
it worked out from their weight: 0.65 g for 63.6 kg and 60.3 kg, 0.45 g for 70.4 kg and 57.5 kg,
which is six to eleven milligrams a kilogram where the drug has no milligram-a-kilogram dose. Each
of those four orders already carries the real one in its own duration -- "loading over 10 minutes
then 1 g over 8 hours" -- and one of the notes states both figures in one sentence. The loading
dose becomes the gram the sentence beside it names.

Two children keep their weight-based dose, which is how a child is given it, and lose the adult's
maintenance: 0.3 g for 21.6 kg and 20.1 kg is fourteen and fifteen milligrams a kilogram, and the
eight-hour infusion that follows is the same again rather than a gram. Two more children, at 16
milligrams a kilogram with no maintenance clause, were already right and are left alone.

**A unit the dose is not in.** Potassium is replaced in millimoles: twenty of them intravenously
for a hypokalaemia, which is a gram and a half of potassium chloride. Eight orders read twenty or
forty *milligrams*, which is a third of a millimole and treats nothing. Three of the eight are
settled by their own notes, which say "give IV potassium chloride 20 mmol", "oral potassium
chloride 20 mmol tablet once daily" and "give 20 mmol KCl IV bolus" beside the order; the other
five say milligrams in the prose too, and the prose follows the unit.

**One dose said three ways.** A two-year-old in a cholera unit is ordered potassium chloride
150 mg three times daily, told 50 mg by the note and recorded as 250 mg by the timeline. At 4.8 kg
the order is 1.25 millimoles a kilogram a day, which is the replacement dose; the note is a third
of it and the summary nearly double. The note and the summary are brought to the order.

Usage:
    python src/sampling/let_a_dose_be_the_one_its_drug_is_given_in.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# The narrow space this corpus puts between a figure and its unit, which every anchor carries.
BESIDE_A_FIGURE = chr(0x202F)
# The dose tranexamic acid is given in, and the one millimoles are the measure of.
A_GRAM = 1.0
IN_MILLIMOLES = "mmol"
AS_A_CHILDS_MAINTENANCE_READS = "loading over 10 minutes then 0.3 g over 8 hours"

# The order, by patient: the visit, the drug, and the fields that change.
AS_THE_ORDER_READS: Dict[str, Tuple[Tuple[int, str, Dict[str, Any]], ...]] = {
    "PT000772": ((1, "tranexamic acid", {"dosage": A_GRAM}),),
    "PT001027": ((1, "tranexamic acid", {"dosage": A_GRAM}),),
    "PT001045": ((1, "tranexamic acid", {"dosage": A_GRAM}),),
    "PT001137": ((1, "tranexamic acid", {"dosage": A_GRAM}),),
    "EV000176": ((3, "tranexamic acid", {"duration": AS_A_CHILDS_MAINTENANCE_READS}),),
    "EV000209": ((10, "tranexamic acid", {"duration": AS_A_CHILDS_MAINTENANCE_READS}),),
    "PT000041": ((12, "potassium chloride", {"dosage_unit": IN_MILLIMOLES}),),
    "PT000199": ((10, "potassium chloride", {"dosage_unit": IN_MILLIMOLES}),),
    "PT000200": ((12, "Potassium chloride IV", {"dosage_unit": IN_MILLIMOLES}),),
    "PT000211": ((10, "potassium chloride", {"dosage_unit": IN_MILLIMOLES}),),
    "PT000240": ((11, "potassium chloride", {"dosage_unit": IN_MILLIMOLES}),),
    "PT000250": ((26, "potassium chloride", {"dosage_unit": IN_MILLIMOLES}),),
    "PT000342": ((10, "potassium chloride", {"dosage_unit": IN_MILLIMOLES}),),
    "PT000406": ((17, "potassium chloride", {"dosage_unit": IN_MILLIMOLES}),),
}

# What the visit's own prose says the order was: the visit, the field, the passage and its reading.
AS_THE_NOTE_READS: Dict[str, Tuple[Tuple[int, str, str, str], ...]] = {
    "PT001027": ((1, "daily_notes",
                  f"tranexamic acid 0.45{BESIDE_A_FIGURE}g IV",
                  f"tranexamic acid 1{BESIDE_A_FIGURE}g IV"),),
    "PT001045": ((1, "daily_notes",
                  f"tranexamic acid 0.65{BESIDE_A_FIGURE}g IV",
                  f"tranexamic acid 1{BESIDE_A_FIGURE}g IV"),),
    "PT000041": ((12, "daily_notes",
                  f"potassium chloride 40{BESIDE_A_FIGURE}mg IV",
                  f"potassium chloride 40{BESIDE_A_FIGURE}mmol IV"),),
    "PT000211": ((10, "plan",
                  f"(20{BESIDE_A_FIGURE}mg IV bolus)",
                  f"(20{BESIDE_A_FIGURE}mmol IV bolus)"),),
    "PT000240": ((11, "daily_notes",
                  f"potassium chloride 20{BESIDE_A_FIGURE}mg IV",
                  f"potassium chloride 20{BESIDE_A_FIGURE}mmol IV"),),
    "PT000342": ((10, "daily_notes",
                  f"after 20{BESIDE_A_FIGURE}mg KCl IV",
                  f"after 20{BESIDE_A_FIGURE}mmol KCl IV"),),
    "PT000521": ((1, "daily_notes",
                  f"potassium chloride 50{BESIDE_A_FIGURE}mg PO three times daily",
                  f"potassium chloride 150{BESIDE_A_FIGURE}mg PO three times daily"),),
}

# What the timeline says the visit gave: the visit, the highlight and its reading. The gram is a
# loading dose, so the schedule each reading states is the order's own "once only" rather than the
# eight-hour infusion its duration goes on to describe.
AS_THE_HIGHLIGHT_READS: Dict[str, Tuple[Tuple[int, str, str], ...]] = {
    "PT000772": ((1, "tranexamic acid 0.65 g every 8 hours", "tranexamic acid 1 g once only"),),
    "PT001027": ((1, "tranexamic acid 0.45 g every 8 hours", "tranexamic acid 1 g once only"),),
    "PT001045": ((1, "tranexamic acid 0.65 g every 8 hours", "tranexamic acid 1 g once only"),),
    "PT001137": ((1, "tranexamic acid 0.45 g every 8 hours", "tranexamic acid 1 g once only"),),
    "PT000521": ((1, "potassium chloride 250 mg three times daily",
                  "potassium chloride 150 mg three times daily"),),
}


def _the_visit(encounters: Any, event_index: int) -> Optional[Dict[str, Any]]:
    """One patient's visit by its event index, or `None` where they do not hold it."""
    for visit in encounters or []:
        if visit["metadata"]["event_index"] == event_index:
            return visit
    return None


def the_order_corrected(record: Tuple[str, Any], tally: Counter) -> int:
    """Put one patient's orders into the dose and unit their drug is given in, in place.

    Args:
        record: The patient's medical record number and their visits.
        tally: What was corrected, updated in place.

    Returns:
        How many orders were corrected.

    Raises:
        ValueError: Where a listed visit no longer holds the drug it is listed for.
    """
    mrn, encounters = record
    corrected = 0
    for event_index, drug, instead in AS_THE_ORDER_READS.get(mrn, ()):
        visit = _the_visit(encounters, event_index)
        if visit is None:
            continue
        ordered = [order for order in visit.get("medications") or []
                   if str(order.get("drug_name") or "") == drug]
        if not ordered:
            msg = f"{mrn} visit {event_index} no longer orders {drug}"
            raise ValueError(msg)
        for order in ordered:
            if all(order.get(field) == value for field, value in instead.items()):
                continue
            order.update(instead)
            tally["an order reading the dose and unit its drug is given in"] += 1
            corrected += 1
    return corrected


def the_note_corrected(record: Tuple[str, Any], tally: Counter) -> int:
    """Make one patient's prose state the dose their order holds, in place.

    Args:
        record: The patient's medical record number and their visits.
        tally: What was corrected, updated in place.

    Returns:
        How many passages were corrected.
    """
    mrn, encounters = record
    corrected = 0
    for event_index, field, was, instead in AS_THE_NOTE_READS.get(mrn, ()):
        visit = _the_visit(encounters, event_index)
        written = ((visit or {}).get("note") or {}).get("note") or {}
        if was not in str(written.get(field) or ""):
            continue
        written[field] = str(written[field]).replace(was, instead)
        tally["a passage stating the dose the order holds"] += 1
        corrected += 1
    return corrected


def the_highlight_corrected(patient: Dict[str, Any], tally: Counter) -> int:
    """Make one patient's timeline state the dose their order holds, in place.

    Args:
        patient: The patient, corrected in place.
        tally: What was corrected, updated in place.

    Returns:
        How many highlights were corrected.
    """
    corrected = 0
    for event_index, was, instead in AS_THE_HIGHLIGHT_READS.get(patient["mrn_no"], ()):
        for entry in patient.get("expected_event_timeline") or []:
            if entry.get("event_index") != event_index:
                continue
            stated = (entry.get("key_highlights") or {}).get("medication_highlights") or []
            for position, said in enumerate(stated):
                if said == was:
                    stated[position] = instead
                    tally["a timeline highlight stating the dose the order holds"] += 1
                    corrected += 1
    return corrected


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort's doses.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    roster = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    charted = sum(the_order_corrected(record, tally) + the_note_corrected(record, tally)
                  for record in emr.items())
    planned = sum(the_highlight_corrected(patient, tally) for patient in roster)
    if not dry_run:
        if charted:
            write(DATA_DIR / emr_file, emr)
        if planned:
            write(DATA_DIR / patient_file, roster)
    return tally


def main() -> None:
    """Let every dose be the one its drug is given in."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} corrected")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
