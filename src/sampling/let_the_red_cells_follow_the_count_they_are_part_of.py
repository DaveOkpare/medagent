"""Make each blood count's red cell count the one its own haematocrit and cell volume give.

A mean cell volume is defined as the haematocrit over the red cell count, so the three figures are
not three measurements: any two of them fix the third exactly. Four hundred and six blood counts
report a red cell count their own haematocrit and volume cannot produce -- 7.7 x10^12/L beside a
haematocrit of 53.8% and a volume of 84 fL, which is 6.4 -- and a reader who checks the arithmetic
finds a panel assembled line by line rather than measured from one sample.

What counts as a disagreement is read off the report rather than fixed at some percentage. A
haematocrit written to one decimal place claims to be within half of a tenth; a volume written
whole claims to be within half of one. Those two tolerances propagate into the quotient, and the
red cell count's own precision adds to it, so the arithmetic is wrong only when the gap is larger
than the way the three figures are written can account for. At eight per cent, which is where the
verifier holds the haematocrit to the haemoglobin, a hundred and sixty-three counts fail; at what
rounding can actually explain, four hundred and six do.

The red cell count is the line that moves, because it is the derived one: the haematocrit follows
the haemoglobin and the cell haemoglobin concentration, and those two checks hold in every count in
the corpus. The anaemia a record describes is carried by its haemoglobin, which nothing here
touches, so a red cell count crossing its reference range on the way does not take a finding with
it. Any note or timeline highlight quoting the old figure is restated with it.

The arithmetic, the precision and the restatement all belong to
`draw_the_blood_count_from_its_parts`, which owns this panel; this pass only decides which counts
need it.

Usage:
    python src/sampling/let_the_red_cells_follow_the_count_they_are_part_of.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.lab_values import outside_range
from sampling.draw_the_blood_count_from_its_parts import (
    A_BLOOD_COUNT, Line, the_line_restated, the_lines_of, to_the_precision_of)
from sampling.redraw_the_shared_panel import _restate_the_timeline, _restate_throughout

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# The three lines the identity ties together, and the one of them that is derived from the others.
THE_IDENTITY_NEEDS = ("haematocrit", "volume", "red cells")
THE_DERIVED_LINE = "red cells"
# A haematocrit of 53.8 is 53.8 give or take half of a tenth; one written 54 is give or take half
# of one. This is that half-step, read off how the figure was written.
A_WRITTEN_FIGURE_IS_WITHIN = 0.5
# A haematocrit is a percentage and a cell volume is in femtolitres, so their quotient needs this
# to come out in cells x10^12 per litre.
CELLS_PER_LITRE_FROM_THE_QUOTIENT = 10.0


def the_half_step_of(line: Line) -> float:
    """How far a figure may really sit from what it was written as.

    Args:
        line: One line of a blood count.

    Returns:
        Half of the last place the figure was written to.
    """
    places = len(line.written.partition(".")[2])
    return A_WRITTEN_FIGURE_IS_WITHIN * (10.0 ** -places)


def the_red_cells_implied_by(lines: Dict[str, Line]) -> float:
    """The red cell count this panel's haematocrit and cell volume give, at its own precision.

    Args:
        lines: The count's lines, from `the_lines_of`.

    Returns:
        The figure in cells x10^12 per litre.
    """
    quotient = (lines["haematocrit"].figure * CELLS_PER_LITRE_FROM_THE_QUOTIENT
                / lines["volume"].figure)
    return to_the_precision_of(quotient, lines, THE_DERIVED_LINE)


def rounding_can_explain_it(lines: Dict[str, Line]) -> bool:
    """Whether the gap between the written red cell count and the implied one is only rounding.

    Args:
        lines: The count's lines, from `the_lines_of`.

    Returns:
        Whether the three figures agree as closely as the way they are written allows.
    """
    haematocrit, volume, red_cells = (lines[name] for name in THE_IDENTITY_NEEDS)
    implied = the_red_cells_implied_by(lines)
    from_the_quotient = implied * (the_half_step_of(haematocrit) / haematocrit.figure
                                   + the_half_step_of(volume) / volume.figure)
    return abs(implied - red_cells.figure) <= from_the_quotient + the_half_step_of(red_cells)


def _the_abnormality_recomputed(metric: Dict[str, Any]) -> None:
    """Set `is_abnormal` from the metric's own value and range, where the two can be compared."""
    beyond = outside_range(metric.get("observed_value"), metric.get("reference_range"))
    if beyond is not None:
        metric["is_abnormal"] = beyond


def the_counts_settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]],
                       tally: Counter) -> int:
    """Put every blood count of one record on the red cell count its own figures give.

    Args:
        patient: The patient, read so a note quoting the old figure can be restated.
        encounters: Their whole record, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many counts changed.
    """
    changed = 0
    for encounter in encounters:
        for panel in encounter.get("lab_results") or ():
            if not A_BLOOD_COUNT.search(str(panel.get("panel_name") or "")):
                continue
            lines = the_lines_of(panel.get("metrics") or [])
            if any(name not in lines for name in THE_IDENTITY_NEEDS):
                continue
            if lines["volume"].figure <= 0 or lines[THE_DERIVED_LINE].figure <= 0:
                continue
            if rounding_can_explain_it(lines):
                continue
            restated = the_line_restated(lines[THE_DERIVED_LINE], the_red_cells_implied_by(lines))
            if restated is None:
                continue
            _the_abnormality_recomputed(lines[THE_DERIVED_LINE].metric)
            _restate_throughout(encounter, [restated])
            _restate_the_timeline(patient, encounter, [restated])
            tally["a red cell count its own haematocrit and volume cannot produce"] += 1
            changed += 1
    return changed


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    patient_path = DATA_DIR / patient_file
    emr_path = DATA_DIR / emr_file
    patients = json.loads(patient_path.read_text(encoding="utf-8"))
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    tally: Counter = Counter()
    changed = sum(the_counts_settled(patient, emr.get(patient["mrn_no"]) or [], tally)
                  for patient in patients)
    if changed and not dry_run:
        write(patient_path, patients)
        write(emr_path, emr)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, args.dry_run)
        print(f"{cohort}: {sum(tally.values())} counts corrected")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
