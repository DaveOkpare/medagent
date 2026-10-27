"""
Takes six notes off a potassium their own sentence calls normal and their panel denies.

Five hundred and twenty-nine notes quote a potassium as a result rather than as a threshold to
watch for, and five hundred and sixteen of them sit within 0.8 mmol/L of the panel drawn at the
same visit. Of the thirteen that do not, seven are not faults at all: a hypoglycaemic coma and a
ketoacidosis draw twice, the panel holds 6.1 to 6.3 and then 4.2 to 4.4, the note quotes the second
and the assessment names the hyperkalaemia the first one found.

The remaining eight each state a figure outside the reference range their own sentence calls
normal, or outside the one printed beside it, and none of their assessments manages the
abnormality it implies -- a potassium of 8.6 would dominate any plan written after it, and a 2.5 in
a ketoacidosis would be replaced before the insulin rather than "when K+ <5.5".

Five of them copied the analyte beside them:

    "Urea 2.5 mmol/L, Potassium 2.5 mmol/L"                        the panel measured 4.1
    "urea 2.5 mmol/L (2.5-7.8), potassium 2.5 mmol/L (3.5-5.1)"    the panel measured 4.2
    "Urea 5.2 mmol/L, ... Potassium 5.2 mmol/L, reference 3.5-5.1" the panel measured 4.3
    "Lactate 8.6 mmol/L. Electrolytes: ... K 8.6 mmol/L"           the panel measured 4.5
    "Electrolytes: Na+ 137 mmol/L, K+ 2.5 mmol/L"                  the panel measured 4.2

The second of those is settled twice over: the same note's other electrolyte sentence reads
"potassium 4.0 mmol/L".

The other three say the figure and the claim in one breath: "potassium 2.7 mmol/L and a random
glucose of 5.9 mmol/L, all within reference ranges"; "potassium 5.5 mmol/L (3.5-5.1)" under an
assessment that reads "electrolytes remain normal"; and a stage 5 kidney review reading 5.3 where
the panel holds 4.1 and nothing else in the visit argues from it.

Only the figure moves. Every label around it -- "all within reference ranges", "electrolytes remain
normal", "renal function and electrolytes are stable" -- becomes true once the figure is the one
the laboratory sent back.

Usage:
    python src/sampling/let_a_potassium_be_the_one_the_panel_measured.py [--dry-run]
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

# The narrow space this corpus puts between a figure and its unit, which most anchors carry.
F = chr(0x202F)


class AsTheNoteReads(NamedTuple):
    """One passage of one note, as it reads and as the panel beside it says it should."""

    event_index: int
    field: str
    was: str
    instead: str


AS_THE_NOTE_READS: Dict[str, Tuple[AsTheNoteReads, ...]] = {
    # The potassium took the lactate's figure from the sentence before it.
    "PT000167": (AsTheNoteReads(30, "objective", "K 8.6 mmol/L", "K 4.5 mmol/L"),),
    # The potassium took the urea's figure from beside it.
    "PT000242": (AsTheNoteReads(12, "objective", f"Potassium 2.5{F}mmol/L",
                                f"Potassium 4.1{F}mmol/L"),),
    # Also the urea's figure, in a note whose own second electrolyte sentence reads 4.0.
    "PT000437": (AsTheNoteReads(11, "objective", f"potassium 2.5{F}mmol/L (3.5‑5.1)",
                                f"potassium 4.2{F}mmol/L (3.5‑5.1)"),),
    "PT000789": (AsTheNoteReads(1, "objective", f"K⁺ 2.5{F}mmol/L", f"K⁺ 4.2{F}mmol/L"),),
    "PT000494": (AsTheNoteReads(10, "objective",
                                f"Potassium 5.2{F}mmol/L, reference 3.5‑5.1",
                                f"Potassium 4.3{F}mmol/L, reference 3.5‑5.1"),),
    # A figure outside the range the same sentence calls normal.
    "EV000065": (AsTheNoteReads(18, "objective", "potassium 2.7 mmol/L", "potassium 4.2 mmol/L"),),
    "EV000099": (AsTheNoteReads(13, "objective", f"potassium 5.5{F}mmol/L (3.5‑5.1)",
                                f"potassium 3.9{F}mmol/L (3.5‑5.1)"),),
    "EV000314": (AsTheNoteReads(3, "objective", f"potassium 5.3{F}mmol/L",
                                f"potassium 4.1{F}mmol/L"),),
}


def the_note_corrected(visits: List[Dict[str, Any]], reading: AsTheNoteReads) -> int:
    """Correct one passage of one note.

    Args:
        visits: One patient's encounters, corrected in place.
        reading: The passage as it reads and as the panel beside it says it should.

    Returns:
        `1` if the passage was corrected, `0` if it already reads that way.

    Raises:
        ValueError: If the note holds neither the passage nor its correction, so the note in front
            of the pass is not the one this row describes.
    """
    for visit in visits:
        if visit["metadata"]["event_index"] != reading.event_index:
            continue
        body = visit["note"]["note"]
        written = str(body.get(reading.field) or "")
        if reading.was in written:
            body[reading.field] = written.replace(reading.was, reading.instead)
            return 1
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
                tally["a note quoting the potassium its panel measured"] += 1
    if corrected and not dry_run:
        write(DATA_DIR / chart_file, chart)
    return tally


def main() -> None:
    """Let every potassium be the one the panel measured."""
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
