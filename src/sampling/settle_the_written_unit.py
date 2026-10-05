"""
Writes the unit on a result that left it off, so the result can be read against its own range.

Two hundred and eighty-seven results and ranges disagree about how they are written rather than about
what they say. A white count of `8.3` sits beside a range of `4.0-11.0 x10^9/L`; a platelet count of
`250 x10^9/L` sits beside a range of `150-400`. Both are perfectly good results, and neither can be
compared with the range beside it, because reading a bare number against a range on another scale is
how `2.5 x10^5` comes to look smaller than `2,000`. So every check that judges a result against its
range has passed silently over all of them.

Ten are different, and they are a real fault: the result is written as an absolute count where the
range is written per litre. `WBC 21037` against `4-11 x10^9/L` is a count per microlitre, and a litre
holds a million of those, so it is a white count of 21.0 -- a serious leucocytosis that the record
could not see because it could not read its own number.

Nothing here changes a measurement. A unit is written where it was missing, a count per microlitre is
restated on the scale its range uses, and the abnormal flag is then recomputed from the range, which
is what the standardising sweep does for every result it can already read.

Usage:
    python src/sampling/settle_the_written_unit.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.lab_values import BAND, outside_range, reading, the_scale_of

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "emr.json", "eval": "emr_eval.json"}

# What follows the number in a written result: `8.3 x10^9/L` carries `x10^9/L`. A range carries its
# unit after both of its limits, so reading it after the first one gives `-11 x10^9/L`.
THE_UNIT_AFTER_THE_NUMBER = re.compile(r"^\s*-?\d[\d,]*(?:\.\d+)?\s*(.*)$")
# A bare count this far above its own range is not a result on the range's scale; it is a count of
# cells in a microlitre, which is how a laboratory prints one before converting it.
PER_MICROLITRE_ABOVE = 100.0
# And a litre holds a million microlitres, so `x10^9/L` is a thousandth of a count per microlitre and
# `x10^12/L` a millionth.
MICROLITRES_PER_LITRE = 10 ** 6


def _unit_of(written: str) -> str:
    """Whatever a result writes after its number."""
    found = THE_UNIT_AFTER_THE_NUMBER.match(written)
    return found.group(1).strip() if found else ""


def _unit_of_the_range(written_range: str) -> str:
    """Whatever a range writes after both of its limits."""
    found = BAND.match(written_range)
    return written_range[found.end():].strip() if found else ""


def _band_of(written_range: str) -> Optional[Tuple[float, float]]:
    """The two limits of a range, or `None` when it is not written as a band."""
    found = BAND.match(written_range)
    if not found:
        return None
    low, high = reading(found.group(1)), reading(found.group(2))
    return None if low is None or high is None else (low, high)


def _as_the_range_is_written(value: float, scale: str) -> float:
    """A count per microlitre, restated on the scale its range uses.

    A litre holds a million microlitres, so a count per microlitre is a million per litre, and a
    range written `x10^9/L` wants that divided by a thousand.
    """
    return value * MICROLITRES_PER_LITRE / 10 ** int(scale)


def settled_notation(metric: Dict[str, Any]) -> Optional[str]:
    """How this result and its range should be written so the two can be read together.

    Args:
        metric: One reading, as recorded.

    Returns:
        A short word for what was put right, or `None` when nothing needed it.
    """
    value, limits = str(metric.get("observed_value") or ""), str(metric.get("reference_range") or "")
    if ":" in value or ":" in limits:
        return None
    on_the_value, on_the_range = the_scale_of(value), the_scale_of(limits)
    if on_the_value == on_the_range:
        return None
    band, number = _band_of(limits), reading(value)
    if band is None or number is None:
        return None
    if on_the_value and not on_the_range:
        metric["reference_range"] = f"{limits.strip()} {_unit_of(value)}".strip()
        return "a range given the unit its result carries"
    if on_the_range and not on_the_value:
        if number > band[1] * PER_MICROLITRE_ABOVE:
            restated = _as_the_range_is_written(number, on_the_range)
            metric["observed_value"] = f"{restated:g} {_unit_of_the_range(limits)}".strip()
            return "a count per microlitre restated on its range's scale"
        metric["observed_value"] = f"{value.strip()} {_unit_of_the_range(limits)}".strip()
        return "a result given the unit its range carries"
    return None


def settled(metric: Dict[str, Any]) -> Optional[str]:
    """Put one reading's notation right, and its abnormal flag with it, in place."""
    what = settled_notation(metric)
    if what is None:
        return None
    abnormal = outside_range(metric.get("observed_value"), metric.get("reference_range"))
    if abnormal is not None:
        metric["is_abnormal"] = abnormal
    return what


def _cohort(path: Path, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's notation, counting what each repair put right."""
    emr = json.loads(path.read_text(encoding="utf-8"))
    counts: Dict[str, int] = {}
    for events in emr.values():
        for event in events:
            for panel in event.get("lab_results") or []:
                for metric in panel.get("metrics") or []:
                    what = settled(metric)
                    if what:
                        counts[what] = counts.get(what, 0) + 1
    if not dry_run:
        write(path, emr)
    return counts


def main() -> None:
    """Write the unit on every result or range that left it off."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(DATA_DIR / filename, arguments.dry_run)
                      for cohort, filename in COHORT_FILES.items()}, indent=1))


if __name__ == "__main__":
    main()
