"""Let a urine white cell count be a band it can be, and a range its own.

Eighty-three urine white cell counts across the two cohorts read `N-50/hpf`, where N is any figure
from 6 to 54: `17-50/hpf`, `45-50/hpf`, and four of them inverted, as `53-50/hpf` and `54-50/hpf`. A
count is a figure or a band of two, and a band whose floor is a random draw is neither. The record
says what the band was meant to be: the notes of those visits that quote the count all write
`25-50 WBC/hpf`, the dipstick report's own spelling of marked pyuria (PT000062's note reads "25-50
WBC/hpf" under a result of `53-50/hpf`), and the figure beside each is flagged abnormal already.
So the band is `25-50/hpf` for every one of the 83, and the figure a note, a summary or a
highlight quoted from the garbled one follows it.

Eight urine microscopy results carry the same kind of damage in the range column: the reference is
`0-5 -20` or `0-3 -3`, a band with the result's own upper figure left on the end of it. The result
beside each is a band written without its unit, and the range keeps its own two figures, `0-5` and
`0-3`.

Left alone: 122 counts written `>N/hpf`, which are a floor and a true one, and every count that is a
single figure.

Usage:
    python src/sampling/let_a_urine_white_cell_count_be_a_band_it_can_be.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sampling.correct_each_record import (
    correct_each_record, rewritten_in_the_visit_and_its_plan, tallied)

# The corpus's own spelling of marked pyuria on a dipstick report.
MARKED_PYURIA = "25-50/hpf"
MARKED_PYURIA_FLOOR = "25"
A_WHITE_CELL_NAME = re.compile(r"white|wbc", re.I)
A_BAND_WITH_A_RANDOM_FLOOR = re.compile(r"^(\d+)-50/hpf$")
# A band whose upper figure was copied onto the end of the range beside it, and one with no unit at all, beside
# a result whose own name says it is per high-power field.
A_RANGE_WITH_A_TAIL = re.compile(r"^(\d+-\d+)(?:\s+-\d+)?$")
A_NAME_THAT_SAYS_PER_FIELD = re.compile(r"/hpf|\bhpf\b|high power field", re.I)
THE_UNIT_OF_A_FIELD = "/hpf"
# A quoted count in prose, with a floor other than the one the band now has.
A_QUOTED_BAND = re.compile(r"(?<![\d.])(\d+)([‐-—‑-]50(?:[   ]?WBC)?/hpf)")


def _quoted_band_restated(passage: str) -> str:
    """One passage with a pyuria band whose floor was a random figure written as the band it means."""
    return A_QUOTED_BAND.sub(
        lambda found: found.group(0) if found.group(1) == MARKED_PYURIA_FLOOR
        else MARKED_PYURIA_FLOOR + found.group(2), passage)


def _every_metric(visit: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every metric of every panel of one visit."""
    return [metric for panel in visit.get("lab_results") or []
            for metric in panel.get("metrics") or []]


def the_bands_of_the_visit_settled(visit: Dict[str, Any]) -> int:
    """Write the band a garbled urine white cell count means, in place.

    Args:
        visit: One visit, corrected in place.

    Returns:
        How many results changed.
    """
    changed = 0
    for metric in _every_metric(visit):
        if not A_WHITE_CELL_NAME.search(str(metric.get("name"))):
            continue
        written = str(metric.get("observed_value"))
        if A_BAND_WITH_A_RANDOM_FLOOR.match(written) and written != MARKED_PYURIA:
            metric["observed_value"] = MARKED_PYURIA
            changed += 1
    return changed


def the_ranges_of_the_visit_settled(visit: Dict[str, Any]) -> int:
    """Take the stray tail off a urine microscopy range and give it the unit its result's name states, in place.

    Args:
        visit: One visit, corrected in place.

    Returns:
        How many ranges changed.
    """
    changed = 0
    for metric in _every_metric(visit):
        found = A_RANGE_WITH_A_TAIL.match(str(metric.get("reference_range")))
        if found and A_NAME_THAT_SAYS_PER_FIELD.search(str(metric.get("name"))):
            metric["reference_range"] = found.group(1) + THE_UNIT_OF_A_FIELD
            changed += 1
    return changed


def correct(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> Dict[str, int]:
    """Settle one record's urine white cell bands and microscopy ranges.

    Args:
        patient: The patient, whose timeline follows a restated figure.
        visits: The patient's visits, corrected in place.

    Returns:
        How many results, ranges and passages changed.
    """
    bands = ranges = passages = 0
    for visit in visits:
        moved = the_bands_of_the_visit_settled(visit)
        bands += moved
        ranges += the_ranges_of_the_visit_settled(visit)
        if moved:
            passages += rewritten_in_the_visit_and_its_plan(patient, visit, _quoted_band_restated)
    return tallied({"urine white cell bands written": bands, "microscopy ranges mended": ranges,
                    "passages quoting a band restated": passages})


def main() -> None:
    """Let a urine white cell count be a band it can be."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    print(json.dumps(correct_each_record(correct, parser.parse_args().dry_run), indent=1))


if __name__ == "__main__":
    main()
