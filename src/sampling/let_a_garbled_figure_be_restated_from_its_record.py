"""Let a garbled figure be restated from the record around it.

Six visits state a figure no physiology or pharmacy could hold, each a number that lost digits or
gained them in the writing. The record around each one says what it was, and where it does not, the
neighbouring figures bound it; each is written by hand, once.

- PT000491's seventh visit, a six-year-old of 19.5 kg, gives "metronidazole 9718 mg every eight hours"
  three times in its daily notes; the order is 150 mg every 8 hours, which is 7.7 mg/kg, and the note
  already says "intravenous ceftriaxone 1.55 g once daily" beside it.
- PT000367's twenty-fifth visit (uncontrolled epilepsy) says "the levetiracetam dose has been increased to
  35 mg taken orally once daily"; the order, and the next visits', are 500 mg twice daily.
- PT000307's third visit, an 11-year-old's nephrotic admission, charts "BP rose slightly to 66/70",
  "73/60", "66/68" and "69/72" through a stay whose arrival was 106/68 and whose pressures at 06:00 on
  day 2 and on day 4 are 104/64 and 115/75. The four are written between their neighbours: 110/70, 108/66,
  102/66 and 110/70, a child recovering from the albumin, not one in shock.
- PT001244's first visit, a 65-year-old's cholera, reads "his blood pressure had risen to 63/60 mmHg" after
  an arrival of 87/53, with the pulse settling at the same time; a rise to 104/64 is the one the sentence
  describes.
- EV000486's first visit, a 19-year-old after a cardiac arrest, reads "normotensive values (130/120 mmHg)" on day 5;
  a diastolic of 120 is not a normotensive value, and 118/76 is.
- PT000300's second visit, a five-year-old with sepsis, reads "HR 85-45 bpm, BP 108-62/65-68 mmHg" for
  day 2, a range that starts above where it ends; the neighbouring rows give 100 and 106/64 for the
  night before, so the day reads "HR 85-95 bpm, BP 104-108/62-68 mmHg".

Each row is held by the words it holds now, so a repaired sentence reports nothing.

Usage:
    python src/sampling/let_a_garbled_figure_be_restated_from_its_record.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sampling.correct_each_record import HandRow, correct_each_record, rewritten_by_hand, tallied

THE_ROWS: Tuple[HandRow, ...] = (
    ("PT000491", 7, "metronidazole 9718 mg", "metronidazole 150 mg"),
    ("PT000367", 25, "increased to 35 mg taken orally once daily", "increased to 500 mg taken orally twice daily"),
    ("PT000307", 3, "BP rose slightly to 66/70", "BP rose slightly to 110/70"),
    ("PT000307", 3, "BP 73/60, PR 84", "BP 108/66, PR 84"),
    ("PT000307", 3, "BP 66/68, PR 76", "BP 102/66, PR 76"),
    ("PT000307", 3, "BP 69/72, PR 72", "BP 110/70, PR 72"),
    ("PT001244", 1, "had risen to 63/60 mmHg", "had risen to 104/64 mmHg"),
    ("EV000486", 1, "normotensive values (130/120 mmHg)", "normotensive values (118/76 mmHg)"),
    ("PT000300", 2, "HR 85-45 bpm, BP 108-62/65-68 mmHg", "HR 85‑95 bpm, BP 104‑108/62‑68 mmHg"))


def correct(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> Dict[str, int]:
    """Restate the garbled figures of one record.

    Args:
        patient: The patient, whose timeline would follow a quoted figure.
        visits: The patient's visits, corrected in place.

    Returns:
        How many passages changed.
    """
    return tallied({"garbled figures restated": sum(
        rewritten_by_hand(patient, visit, THE_ROWS, include_timeline=True) for visit in visits)})


def main() -> None:
    """Let a garbled figure be restated from the record around it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    print(json.dumps(correct_each_record(correct, parser.parse_args().dry_run), indent=1))


if __name__ == "__main__":
    main()
