"""
Takes eight notes off a hypoglycaemic glucose they print a normal range beside.

Fourteen notes state a glucose that no draw of their own visit comes near. Six of them are not
faults. One is a repeat after treatment -- "after 200 mL 10% dextrose IV bolus and 4 glucose
tablets, repeat glucose 5.8 mmol/L" -- which the panel, holding the 2.4 the child arrived with, was
never going to match. Four are capillary readings beside a plasma draw, 24.6 against 31.0 and 18.0
against 44.9: two different specimens, and a meter reads low at those heights. One quotes a figure
no panel of the visit measured in either direction, and is left for the sodium pass that covers its
record.

The other eight are decided by the sentence they sit in, with no clinical judgement needed at all.
Each states a figure below the reference range printed in the same breath, and calls it normal:

    "Random capillary glucose 3.1 mmol/L (reference 3.9-7.8)"        the panel measured 5.4
    "random blood glucose 3.1 mmol/L (norm)"                         the panel measured 5.8
    "Bedside capillary glucose 3.8 mmol/L (normal)"                  the panel measured 5.6
    "random blood glucose 3.8 mmol/L (3.9-7.8 normal)"               the same visit, again
    "Bedside random glucose 3.7 mmol/L (normal)"                     the panel measured 5.4
    "Random blood glucose 3.5 mmol/L (reference 3.9-7.8, normal)"    the panel measured 6.1
    "random glucose 3.6 mmol/L", called well-controlled diabetes     the panel measured 5.4
    "random glucose 3.5 mmol/L", called stable glycaemic control     the panel measured 5.4

Three of the eight sit in a stroke or a delirium workup whose whole point is to exclude a metabolic
cause: a bedside glucose of 3.7 is not a normal result to be noted and passed over, it is the
diagnosis. Two more are offered as evidence that a diabetes is controlled.

Only the figure moves. The labels, and the planned visits that record "bedside glucose normal" and
"Random Blood Glucose: within normal limits", become true once the figure is the one the laboratory
sent back.

Usage:
    python src/sampling/let_a_glucose_be_inside_the_range_it_is_called_normal_against.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": "emr.json", "eval": "emr_eval.json"}

# The narrow space this corpus puts between a figure and its unit, which some anchors carry.
F = chr(0x202F)


class AsTheNoteReads(NamedTuple):
    """One passage of one note, as it reads and as the panel beside it says it should."""

    event_index: int
    field: str
    was: str
    instead: str


AS_THE_NOTE_READS: Dict[str, Tuple[AsTheNoteReads, ...]] = {
    "PT000211": (AsTheNoteReads(24, "objective",
                                "Random capillary glucose 3.1 mmol/L (reference 3.9‑7.8)",
                                "Random capillary glucose 5.4 mmol/L (reference 3.9‑7.8)"),),
    "PT000255": (AsTheNoteReads(24, "objective", f"random blood glucose 3.1{F}mmol/L (norm)",
                                f"random blood glucose 5.8{F}mmol/L (norm)"),),
    # A stroke workup, where the bedside reading is taken to exclude a metabolic cause.
    "PT000318": (AsTheNoteReads(11, "objective", "Bedside capillary glucose 3.8 mmol/L (normal)",
                                "Bedside capillary glucose 5.6 mmol/L (normal)"),
                 AsTheNoteReads(11, "objective",
                                "random blood glucose 3.8 mmol/L (3.9‑7.8 normal)",
                                "random blood glucose 5.6 mmol/L (3.9‑7.8 normal)")),
    "PT000411": (AsTheNoteReads(4, "objective", f"Bedside random glucose 3.7{F}mmol/L (normal)",
                                f"Bedside random glucose 5.4{F}mmol/L (normal)"),),
    "PT000601": (AsTheNoteReads(1, "objective",
                                "Random blood glucose 3.5 mmol/L (reference 3.9‑7.8, normal)",
                                "Random blood glucose 6.1 mmol/L (reference 3.9‑7.8, normal)"),),
    # Offered as evidence that a diabetes is controlled.
    "EV000256": (AsTheNoteReads(3, "assessment", f"random glucose 3.6{F}mmol/L",
                                f"random glucose 5.4{F}mmol/L"),),
    "EV000271": (AsTheNoteReads(3, "assessment", "random glucose 3.5 mmol/L",
                                "random glucose 5.4 mmol/L"),),
}


def the_note_corrected(visits: List[Dict[str, Any]], reading: AsTheNoteReads) -> int:
    """Correct one passage of one note.

    Args:
        visits: One patient's encounters, corrected in place.
        reading: The passage as it reads and as the panel beside it says it should.

    Returns:
        How many times the passage was corrected, or `0` if it already reads that way.

    Raises:
        ValueError: If the note holds neither the passage nor its correction, so the note in front
            of the pass is not the one this row describes.
    """
    for visit in visits:
        if visit["metadata"]["event_index"] != reading.event_index:
            continue
        body = visit["note"]["note"]
        written = str(body.get(reading.field) or "")
        found = written.count(reading.was)
        if found:
            body[reading.field] = written.replace(reading.was, reading.instead)
            return found
        if reading.instead in written:
            return 0
        msg = f"event {reading.event_index} {reading.field} does not read {reading.was!r}"
        raise ValueError(msg)
    msg = f"no event {reading.event_index} in the chart"
    raise ValueError(msg)


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort's notes.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    chart_file = COHORT_FILES[cohort]
    chart = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    corrected = 0
    for mrn, readings in AS_THE_NOTE_READS.items():
        if mrn not in chart:
            continue
        for reading in readings:
            moved = the_note_corrected(chart[mrn], reading)
            corrected += moved
            if moved:
                tally["a glucose inside the range its sentence calls normal"] += moved
    if corrected and not dry_run:
        write(DATA_DIR / chart_file, chart)
    return tally


def main() -> None:
    """Let every glucose be inside the range it is called normal against."""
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
