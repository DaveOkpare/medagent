"""Let a child's paracetamol dose answer to the weight recorded at its own visit.

Five hundred and seventy-seven paracetamol orders sit above fifteen milligrams per kilogram of
the weight their visit records. Five hundred of them are adults, where a gram is the standard
dose and the per-kilogram rule does not apply, and seventy-one of the remaining seventy-seven
are the ceiling itself: the corpus writes these doses to the nearest ten milligrams, so fifteen
milligrams per kilogram rounded up costs up to ten milligrams over -- two whole milligrams per
kilogram in a five-kilogram infant.

Six orders are left, in four records. Three name a weight their chart never holds: PT000158's
650 mg wants 43.3 kg against a chart of 33.3 and 32.8, PT000572's 460 mg wants 30.7 kg against
26.5, and PT000575's 660 mg wants 44.0 kg against 41.6. PT000212's 480 mg is different in kind:
it is exactly fifteen milligrams per kilogram at the 32.7 kg she reaches at her eighth visit,
written at three visits where she was 30.3 to 30.9. Her weight series climbs smoothly from 30.7
to 34.9, so it is the dose that is early, not the weights that are wrong.

Each dose has three homes -- the order, the plan line of the note that states it, and the plan's
own medication highlight -- and all three move together. The anchors are the drug and the dose
rather than the figure alone: PT000158's note also gives a saline bolus of "650 mL", which is
20 mL/kg of the same body and correct.

Usage:
    python src/sampling/let_a_childs_dose_answer_to_the_weight_beside_it.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
RECORD_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
# The corpus writes a figure and its unit with a narrow no-break space between them, except
# where it does not: PT000158's note uses a plain one, so each row carries its own spelling.
BETWEEN_A_FIGURE_AND_ITS_UNIT = " "
WHAT_A_CHILD_MAY_HAVE_PER_KILOGRAM_MG = 15.0


class AsADoseIsSettled(NamedTuple):
    """One paediatric order above what its visit's own weight allows."""

    mrn: str
    at: int
    drug: str
    was: float
    instead: float
    in_the_note: Tuple[str, str]
    in_the_highlight: Tuple[str, str]


AS_A_DOSE_IS_SETTLED: Dict[str, Tuple[AsADoseIsSettled, ...]] = {
    "train": (
        # 32.8 kg allows 492 mg, so 490 mg at the corpus's own rounding. Anchored on the drug,
        # because the same plan gives a 650 mL saline bolus that is correct for this body.
        AsADoseIsSettled(
            "PT000158", 2, "paracetamol", 650.0, 490.0,
            ("paracetamol 650 mg PO every 6 hours", "paracetamol 490 mg PO every 6 hours"),
            ("paracetamol 650 mg every 6 hours", "paracetamol 490 mg every 6 hours")),
        # 26.5 kg allows 397 mg.
        AsADoseIsSettled(
            "PT000572", 1, "paracetamol", 460.0, 390.0,
            (f"Paracetamol 460{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg PO q6h",
             f"Paracetamol 390{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg PO q6h"),
            ("paracetamol 460 mg four times daily", "paracetamol 390 mg four times daily")),
        # 41.6 kg allows 624 mg.
        AsADoseIsSettled(
            "PT000575", 1, "paracetamol", 660.0, 620.0,
            (f"Paracetamol 660{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg PO q6h",
             f"Paracetamol 620{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg PO q6h"),
            ("paracetamol 660 mg four times daily", "paracetamol 620 mg four times daily")),
        # Her later weight's dose, written three visits early. 30.9 kg allows 463 mg.
        AsADoseIsSettled(
            "PT000212", 2, "paracetamol", 480.0, 460.0,
            (f"paracetamol 480{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg PO q6h",
             f"paracetamol 460{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg PO q6h"),
            ("paracetamol 480 mg four times daily", "paracetamol 460 mg four times daily")),
        # 30.3 kg allows 454 mg, at this visit and at her seventh.
        AsADoseIsSettled(
            "PT000212", 3, "paracetamol", 480.0, 450.0,
            (f"Paracetamol 480{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg will be given orally",
             f"Paracetamol 450{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg will be given orally"),
            ("paracetamol 480 mg four times daily", "paracetamol 450 mg four times daily")),
        AsADoseIsSettled(
            "PT000212", 7, "paracetamol", 480.0, 450.0,
            (f"Paracetamol 480{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg oral four times daily",
             f"Paracetamol 450{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg oral four times daily"),
            ("paracetamol 480 mg four times daily", "paracetamol 450 mg four times daily")),
    ),
    "eval": (),
}


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by its own event index rather than its list position."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_plan_item_at(record: Dict[str, Any], at: int) -> Optional[Dict[str, Any]]:
    """One plan item of a record, found by the event index it names."""
    return next((item for item in record.get("expected_event_timeline") or []
                 if item.get("event_index") == at), None)


def ordered(event: Dict[str, Any], row: AsADoseIsSettled) -> bool:
    """Write one order's dose, in place.

    Returns:
        `True` if the order moved, `False` if it was already settled.
    """
    for medication in event.get("medications") or []:
        if (medication.get("drug_name") or "").strip().lower() != row.drug:
            continue
        if medication.get("dosage") != row.was:
            continue
        medication["dosage"] = row.instead
        return True
    return False


def stated_in_the_note(event: Dict[str, Any], row: AsADoseIsSettled) -> bool:
    """Write the plan line that restates one order's dose, in place.

    Returns:
        `True` if the line moved, `False` if it was already settled.
    """
    note = (event.get("note") or {}).get("note") or {}
    was, instead = row.in_the_note
    for field, said in list(note.items()):
        if isinstance(said, str) and was in said:
            note[field] = said.replace(was, instead)
            return True
    return False


def highlighted(item: Dict[str, Any], row: AsADoseIsSettled) -> bool:
    """Write the medication highlight that restates one order's dose, in place.

    Returns:
        `True` if the highlight moved, `False` if it was already settled.
    """
    highlights = (item.get("key_highlights") or {}).get("medication_highlights")
    if not isinstance(highlights, list):
        return False
    was, instead = row.in_the_highlight
    for where, said in enumerate(highlights):
        if isinstance(said, str) and was in said:
            highlights[where] = said.replace(was, instead)
            return True
    return False


def the_weight_at(event: Dict[str, Any]) -> Optional[float]:
    """The weight a visit records, if it records one."""
    return (event.get("vitals") or {}).get("weight_kg")


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's paediatric doses answer to the weights beside them.

    Raises:
        ValueError: If a measured record, visit or plan item is no longer there, or if a
            replacement dose would still sit above the ceiling for its visit's weight.
    """
    chart_path = DATA_DIR / CHART_FILES[cohort]
    record_path = DATA_DIR / RECORD_FILES[cohort]
    chart = json.loads(chart_path.read_text(encoding="utf-8"))
    records = json.loads(record_path.read_text(encoding="utf-8"))
    by_record = {one["mrn_no"]: one for one in records}
    counted = {"an order above what its visit's weight allows": 0,
               "a plan line restating it": 0,
               "a medication highlight restating it": 0}
    for row in AS_A_DOSE_IS_SETTLED[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        item = the_plan_item_at(by_record.get(row.mrn) or {}, row.at)
        if item is None:
            msg = f"No plan item {row.at} of {row.mrn}"
            raise ValueError(msg)
        weight = the_weight_at(event)
        if weight and row.instead / weight > WHAT_A_CHILD_MAY_HAVE_PER_KILOGRAM_MG:
            msg = (f"{row.mrn} visit {row.at}: {row.instead} mg is still above "
                   f"{WHAT_A_CHILD_MAY_HAVE_PER_KILOGRAM_MG} mg/kg at {weight} kg")
            raise ValueError(msg)
        counted["an order above what its visit's weight allows"] += ordered(event, row)
        counted["a plan line restating it"] += stated_in_the_note(event, row)
        counted["a medication highlight restating it"] += highlighted(item, row)
    written = {because: count for because, count in counted.items() if count}
    if written and not dry_run:
        write(chart_path, chart)
        write(record_path, records)
    return written


def main() -> None:
    """Let every child's paracetamol dose answer to the weight recorded beside it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run)
                      for cohort in CHART_FILES}, indent=1))


if __name__ == "__main__":
    main()
