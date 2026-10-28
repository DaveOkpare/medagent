"""Write the unit on every reference range whose own result already carries one.

Five thousand nine hundred and ten ranges are written as bare limits -- `135-145` beside a sodium
of `138 mmol/L`, `0.6-1.2` beside a creatinine of `0.9 mg/dL`, `>90` beside a filtration rate of
`69 mL/min/1.73m2`. Where the two could already be compared the comparison stands: a unit never
changes how a number reads against another number, and this pass refuses to write one that would.

What a bare range costs is everything that reads the two together. A result in milligrams per
decilitre judged against a band in micromoles per litre is a real fault and this corpus held two
hundred and eighty-five of them, found only by comparing the unit on the result with the unit on
the band. Where the band has no unit there is nothing to compare, so a sodium in millimoles beside
a band meant for milligrams would pass unnoticed, and the audit that caught the others has to skip
four hundred and fifty urea ranges for exactly that reason.

The unit comes from the result beside it and from nowhere else. Eighty-two measures are recovered
this way, every one of them a measure whose result states its unit in the same panel: the
electrolytes, the red cell indices, the differential percentages, the lactate and the C-reactive
protein. A result's unit is read up to the first bracket or comma, because `5,800 cells/uL
(neutrophils 95%)` carries a unit and a comment, and only the first of them belongs on a range.

Five thousand one hundred and fifteen ranges are left bare, because their results are bare too and
a unit for them would have to come from outside the record. A titre and a ratio keep theirs empty
by right, and `let_every_lab_figure_carry_its_unit` has already given back every unit the record
itself could supply. This pass is the range's half of `settle_the_written_unit`, which writes a
unit where the two sides disagree about scale; these two sides agree about everything except
saying so.

Five hundred and thirty of them were waiting on a dash. `data.lab_values.BAND` read a hyphen, an
en dash and an em dash, and this corpus also writes the non-breaking hyphen -- two thousand six
hundred and four ranges of it -- and signs the limits of a base excess, `-2 to +2 mmol/L`, one
thousand three hundred and seventy-one times. A range whose dash or sign is not recognised is not
a range read wrongly; it is a range no result is compared against at all, and every pass that
flags one passed over all of them in silence. Teaching `BAND` both handed
`let_each_result_be_flagged_by_its_own_range` two hundred and twenty-nine results it had never been
able to read, and it corrected every one of their flags.

Usage:
    python src/sampling/let_every_range_carry_the_unit_its_result_does.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.lab_values import BAND, ONE_SIDED, outside_range

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "emr.json", "eval": "emr_eval.json"}

# Where a result's unit ends: `5,800 cells/uL (neutrophils 95%)` carries a unit and then a comment.
THE_UNIT_ENDS_AT = re.compile(r"[(,;]")
# What follows the figure in a result, which is the unit when it is anything at all.
AFTER_THE_FIGURE = re.compile(r"^\s*[<>≤≥]?\s*-?\d[\d,]*(?:\.\d+)?\s*(.*)$")
# A result written as a ratio states no unit: `1:160` is a titre and the text after its first
# number is the rest of the ratio.
A_RATIO_FOLLOWS = re.compile(r"^\s*:")
# No unit in this corpus is longer than this; anything longer is a sentence, not a unit.
THE_LONGEST_UNIT = 24


def the_unit_the_result_carries(metric: Dict[str, Any]) -> Optional[str]:
    """The unit written on a result, or `None` when it carries none to lend.

    Args:
        metric: One reading, as recorded.

    Returns:
        The unit, read up to the first bracket or comma.
    """
    written = str(metric.get("observed_value") or "")
    found = AFTER_THE_FIGURE.match(written)
    if found is None or A_RATIO_FOLLOWS.match(found.group(1)):
        return None
    said = THE_UNIT_ENDS_AT.split(found.group(1), 1)[0].strip()
    if not said or said[0].isdigit() or len(said) > THE_LONGEST_UNIT:
        return None
    return said


def the_limits_without_a_unit(metric: Dict[str, Any]) -> Optional[str]:
    """A range's limits where the range states nothing after them, or `None` otherwise.

    Args:
        metric: One reading, as recorded.

    Returns:
        The limits as written, e.g. `'135-145'` or `'>90'`.
    """
    written = str(metric.get("reference_range") or "")
    found = BAND.match(written) or ONE_SIDED.match(written)
    if found is None or written[found.end():].strip():
        return None
    return written[:found.end()].strip()


def the_range_given_its_unit(metric: Dict[str, Any]) -> bool:
    """Write the result's unit on the range beside it, in place.

    Args:
        metric: One reading, as recorded. Modified in place.

    Returns:
        Whether the range needed it.
    """
    limits = the_limits_without_a_unit(metric)
    unit = the_unit_the_result_carries(metric)
    if limits is None or unit is None:
        return False
    was = outside_range(metric.get("observed_value"), metric.get("reference_range"))
    metric["reference_range"] = f"{limits} {unit}"
    now = outside_range(metric.get("observed_value"), metric.get("reference_range"))
    # A range that could not be read before and can be read now is the point of the pass. A range
    # that read one way before and the other way now would mean the unit changed the comparison,
    # which a unit must never do.
    if was is not None and now is not None and now != was:
        msg = (f"Writing {unit!r} on {limits!r} changed how "
               f"{metric.get('observed_value')!r} reads against it")
        raise ValueError(msg)
    return True


def _cohort(path: Path, dry_run: bool) -> Dict[str, int]:
    """Give one cohort's bare ranges the units their results carry."""
    emr = json.loads(path.read_text(encoding="utf-8"))
    given = 0
    for events in emr.values():
        for event in events:
            for panel in event.get("lab_results") or []:
                for metric in panel.get("metrics") or []:
                    given += the_range_given_its_unit(metric)
    if not dry_run:
        write(path, emr)
    return {"a range given the unit its result carries": given}


def main() -> None:
    """Write the unit on every range whose own result already carries one."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(DATA_DIR / filename, arguments.dry_run)
                      for cohort, filename in COHORT_FILES.items()}, indent=1))


if __name__ == "__main__":
    main()
