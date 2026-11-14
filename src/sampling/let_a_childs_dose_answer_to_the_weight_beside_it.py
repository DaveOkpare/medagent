"""Let a child's paracetamol dose answer to the weight recorded at its own visit.

Five hundred and seventy-seven paracetamol orders sit above fifteen milligrams per kilogram of
the weight their visit records. Most are adults, where a gram is the standard dose and the
per-kilogram rule does not apply, and seventy-one of the paediatric ones are the ceiling
itself: the corpus writes these doses to the nearest ten milligrams, so fifteen milligrams per
kilogram rounded up costs up to ten milligrams over -- two whole milligrams per kilogram in a
five-kilogram infant.

Eighteen orders are left, in thirteen records. Six are young children. Three of those name a
weight their chart never holds: PT000158's 650 mg wants 43.3 kg against a chart of 33.3 and
32.8, PT000572's 460 mg wants 30.7 kg against 26.5, and PT000575's 660 mg wants 44.0 kg
against 41.6. PT000212's 480 mg is different in kind:
it is exactly fifteen milligrams per kilogram at the 32.7 kg she reaches at her eighth visit,
written at three visits where she was 30.3 to 30.9. Her weight series climbs smoothly from 30.7
to 34.9, so it is the dose that is early, not the weights that are wrong.

Twelve more are adolescents, and they were missed because the ceiling was gated on age rather
than on the body. Above twelve a gram is the standard dose -- but only from about fifty
kilograms, and all twelve of these patients are under it. The corpus agrees: of its forty-two
paracetamol orders for a twelve-to-seventeen-year-old under fifty kilograms, twenty-three are
at or under the ceiling and ten sit exactly on it, while small adults take the flat gram in
forty-one of their fifty-nine. So the rule the corpus follows is paediatric by age to
eighteen, and PT000322's thirteen-year-old was on a thousand milligrams every six hours at
forty-five kilograms -- four grams a day in that body.

Each dose has up to four homes -- the order, the plan line of the note that states it, the
plan's own medication highlight, and the encounter summary -- and all of them move together.
The anchors are the drug and the dose rather than the figure alone: PT000158's note also
gives a saline bolus of "650 mL", which is 20 mL/kg of the same body and correct, and
PT000322's only thousand is a litre of saline.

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
    """One paediatric order above what its visit's own weight allows.

    A dose is not always restated. PT000322's thousand milligrams lives in the order alone,
    so a row carries `None` where there is no sentence or highlight to follow it into, and
    only EV000359's dose reaches the encounter summary as well.
    """

    mrn: str
    at: int
    drug: str
    was: float
    instead: float
    in_the_note: Optional[Tuple[str, str]]
    in_the_highlight: Optional[Tuple[str, str]]
    in_the_summary: Optional[Tuple[str, str]] = None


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
        # The adolescents. The ceiling is a paediatric rule and these twelve orders were read
        # as adult because of their age rather than their bodies -- every one is under 50 kg,
        # the weight from which the flat gram is correct practice. The corpus itself applies
        # the per-kilogram rule to them: of its 42 orders for a 12-to-17-year-old under 50 kg,
        # 23 are at or under the ceiling and 10 sit exactly on it.
        # 45.0 kg allows 675 mg, and 1000 mg every six hours is four grams a day in that body.
        # The dose has no restatement: the note's own 1000 is a saline bolus in millilitres.
        AsADoseIsSettled("PT000322", 21, "paracetamol", 1000.0, 670.0, None, None),
        # 44.5 kg allows 667 mg. This note writes a plain space between figure and unit.
        AsADoseIsSettled(
            "PT000526", 1, "paracetamol", 780.0, 660.0,
            ("paracetamol 780 mg orally four times daily",
             "paracetamol 660 mg orally four times daily"),
            ("paracetamol 780 mg four times daily", "paracetamol 660 mg four times daily")),
        # 45.0 kg allows 675 mg.
        AsADoseIsSettled(
            "PT000525", 1, "paracetamol", 780.0, 670.0,
            (f"Paracetamol 780{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg PO four times daily",
             f"Paracetamol 670{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg PO four times daily"),
            ("paracetamol 780 mg four times daily", "paracetamol 670 mg four times daily")),
        # 45.0 kg allows 675 mg.
        AsADoseIsSettled(
            "PT000466", 6, "paracetamol", 720.0, 670.0,
            (f"Paracetamol 720{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg oral as needed",
             f"Paracetamol 670{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg oral as needed"),
            ("paracetamol 720 mg as needed", "paracetamol 670 mg as needed")),
        # 43.0 kg allows 645 mg, at this visit and the next.
        AsADoseIsSettled(
            "PT000201", 1, "paracetamol", 660.0, 640.0,
            (f"paracetamol 660{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg four times daily",
             f"paracetamol 640{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg four times daily"),
            ("paracetamol 660 mg four times daily", "paracetamol 640 mg four times daily")),
        AsADoseIsSettled(
            "PT000201", 2, "paracetamol", 660.0, 640.0,
            (f"paracetamol 660{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg PO q6h",
             f"paracetamol 640{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg PO q6h"),
            ("paracetamol 660 mg four times daily", "paracetamol 640 mg four times daily")),
        # 41.6 kg allows 624 mg, which is the weight this patient has fallen to by her eighth
        # visit while the dose written for 43.0 kg stayed where it was.
        AsADoseIsSettled(
            "PT000201", 8, "paracetamol", 660.0, 620.0,
            (f"paracetamol 660{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg orally four times daily",
             f"paracetamol 620{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg orally four times daily"),
            ("paracetamol 660 mg four times daily", "paracetamol 620 mg four times daily")),
        # 38.3 kg allows 574 mg, at this visit and the next.
        AsADoseIsSettled(
            "PT000176", 4, "paracetamol", 600.0, 570.0,
            (f"Paracetamol 600{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg orally"
             f" every 6{BETWEEN_A_FIGURE_AND_ITS_UNIT}hours",
             f"Paracetamol 570{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg orally"
             f" every 6{BETWEEN_A_FIGURE_AND_ITS_UNIT}hours"),
            ("paracetamol 600 mg four times daily", "paracetamol 570 mg four times daily")),
        AsADoseIsSettled(
            "PT000176", 5, "paracetamol", 600.0, 570.0,
            (f"Paracetamol 600{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg PO four times daily",
             f"Paracetamol 570{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg PO four times daily"),
            ("paracetamol 600 mg four times daily", "paracetamol 570 mg four times daily")),
        # 46.0 kg allows 690 mg.
        AsADoseIsSettled(
            "PT000277", 12, "paracetamol", 720.0, 690.0,
            (f"Paracetamol 720{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg oral four times daily",
             f"Paracetamol 690{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg oral four times daily"),
            ("paracetamol 720 mg four times daily", "paracetamol 690 mg four times daily")),
        # 46.5 kg allows 697 mg.
        AsADoseIsSettled(
            "PT000438", 1, "paracetamol", 720.0, 690.0,
            (f"Paracetamol 720{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg PO q6h",
             f"Paracetamol 690{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg PO q6h"),
            ("paracetamol 720 mg four times daily", "paracetamol 690 mg four times daily")),
    ),
    "eval": (
        # 46.1 kg allows 691 mg. This dose is written three ways over: the note's plan puts a
        # narrow no-break space between the figure and its unit, the highlight writes a
        # trailing decimal and no space at all, and the encounter summary spells it plainly.
        AsADoseIsSettled(
            "EV000359", 1, "paracetamol", 720.0, 690.0,
            (f"paracetamol 720{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg PO q6h",
             f"paracetamol 690{BETWEEN_A_FIGURE_AND_ITS_UNIT}mg PO q6h"),
            ("paracetamol 720.0mg", "paracetamol 690.0mg"),
            ("paracetamol 720 mg oral", "paracetamol 690 mg oral")),
    ),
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
    if row.in_the_note is None:
        return False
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
    if row.in_the_highlight is None:
        return False
    highlights = (item.get("key_highlights") or {}).get("medication_highlights")
    if not isinstance(highlights, list):
        return False
    was, instead = row.in_the_highlight
    for where, said in enumerate(highlights):
        if isinstance(said, str) and was in said:
            highlights[where] = said.replace(was, instead)
            return True
    return False


def summarised(item: Dict[str, Any], row: AsADoseIsSettled) -> bool:
    """Write the encounter summary that restates one order's dose, in place.

    Returns:
        `True` if the summary moved, `False` if it was already settled or has no dose.
    """
    if row.in_the_summary is None:
        return False
    said = item.get("encounter_summary")
    was, instead = row.in_the_summary
    if not isinstance(said, str) or was not in said:
        return False
    item["encounter_summary"] = said.replace(was, instead)
    return True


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
               "a medication highlight restating it": 0,
               "an encounter summary restating it": 0}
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
        counted["an encounter summary restating it"] += summarised(item, row)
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
