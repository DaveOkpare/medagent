"""Let a blood count be written on the scale its unit names.

Twelve white cell and platelet counts in four eval visits are written on a scale their unit
does not name, and `outside_range` cannot see it because the figure and its band are adrift
together:

- EV000045's fourth visit and EV000214's third write a white count of 18000, 10500, 15392 and 12314
  under `x10^9/L`, against bands `4500-11500` and `6000-17500` in the same unit. Those are per
  microlitre figures: 18000 x10^9/L is eighteen trillion cells in a litre. The corpus writes 7,167
  of its white counts as `11.7 x10^9/L`, so the figure and its band are divided by a thousand, which
  is what the unit asked for.
- EV000215's eighteenth visit and EV000394's second write a count as `250000 ,000 /µL` or
  `11695 ,000 /µL`, a per-microlitre figure with a thousands group left on the end of it. The
  figure is the count, the group is noise, and the unit it is written in stays. The band beside it
  carried no unit at all (`150000-400000`) and now carries the figure's own, as 30 other counts
  already do.

The flag is read again against the band the count now sits in, which changes none of the twelve.
EV000394's note quotes both white counts in the per-microlitre spelling, as 11,274 and 8,455, against
panel counts of 11,695 and 8,771, so those two figures follow the panel; the platelets it quotes,
250,000 and 260,000, were right. EV000215's prose spells its counts as 15 000, 12 000 and 9 500 per
microlitre, which is what its panel now holds.

Usage:
    python src/sampling/let_a_count_be_written_on_the_scale_its_unit_names.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.lab_values import outside_range
from sampling.correct_each_record import (
    correct_each_record, rewritten_in_the_visit_and_its_plan, tallied)

A_WHITE_COUNT = re.compile(r"^(?:wbc|white blood cell count)$", re.I)
A_PLATELET_COUNT = re.compile(r"^platelets?(?: count)?$", re.I)
# A per-litre unit carrying a per-microlitre figure: no white count reaches a thousand billion a litre.
THE_FIGURE_NO_COUNT_REACHES = 1000.0
PER_LITRE = "x10^9/L"
PER_MICROLITRE = "/µL"
A_PER_LITRE_FIGURE = re.compile(r"^(\d+(?:\.\d+)?)\s*x10\^9/L$")
# The group is detached from its figure by a space: `150,000 /µL` is a real thousands separator.
A_FIGURE_WITH_A_STRAY_GROUP = re.compile(r"^(\d{4,})\s+,000\s*/µL$")
A_BAND_WITHOUT_A_UNIT = re.compile(r"^(\d+)\s*([-‐-—])\s*(\d+)$")
A_BAND_IN_A_UNIT = re.compile(r"^(\d+(?:\.\d+)?)\s*([-‐-—])\s*(\d+(?:\.\d+)?)\s*x10\^9/L$")
# EV000394's note quotes two white counts the panel does not hold, in the per-microlitre spelling.
A_NOTE_COUNT_THE_PANEL_CORRECTS = {"11,274/µL": "11,695/µL", "8,455/µL": "8,771/µL"}


def _is_a_count(metric: Dict[str, Any]) -> bool:
    name = str(metric.get("name")).strip()
    return bool(A_WHITE_COUNT.match(name) or A_PLATELET_COUNT.match(name))


def _thousandths(figure: str) -> str:
    """A per-microlitre figure written per litre: one decimal place, as the corpus writes a count."""
    return f"{float(figure) / THE_FIGURE_NO_COUNT_REACHES:.1f}"


def _the_band_written_per_litre(reference: str) -> str:
    """A band on the per-microlitre scale written on the per-litre one, with its dash kept."""
    found = A_BAND_IN_A_UNIT.match(reference)
    if not found:
        return reference
    low, dash, high = found.groups()
    return f"{_thousandths(low)}{dash}{_thousandths(high)} {PER_LITRE}"


def the_count_settled(metric: Dict[str, Any]) -> int:
    """Write one count on the scale its unit names, in place.

    Args:
        metric: One metric, corrected in place.

    Returns:
        1 if the count changed, 0 if it was already on its own scale or is not a count.
    """
    if not _is_a_count(metric):
        return 0
    written = str(metric.get("observed_value"))
    per_litre = A_PER_LITRE_FIGURE.match(written)
    stray = A_FIGURE_WITH_A_STRAY_GROUP.match(written)
    if per_litre and float(per_litre.group(1)) >= THE_FIGURE_NO_COUNT_REACHES:
        metric["observed_value"] = f"{_thousandths(per_litre.group(1))} {PER_LITRE}"
        metric["reference_range"] = _the_band_written_per_litre(str(metric.get("reference_range")))
    elif stray:
        metric["observed_value"] = f"{stray.group(1)} {PER_MICROLITRE}"
        band = A_BAND_WITHOUT_A_UNIT.match(str(metric.get("reference_range")))
        if band:
            metric["reference_range"] = f"{band.group(1)}{band.group(2)}{band.group(3)} {PER_MICROLITRE}"
    else:
        return 0
    flag = outside_range(metric["observed_value"], metric["reference_range"])
    if flag is not None:
        metric["is_abnormal"] = flag
    return 1


def _the_note_quoting_the_panel(passage: str) -> str:
    """One passage with a white count the panel does not hold written as the panel holds it."""
    for was, now in A_NOTE_COUNT_THE_PANEL_CORRECTS.items():
        passage = passage.replace(was, now)
    return passage


def correct(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> Dict[str, int]:
    """Write every count of one record on the scale its unit names.

    Args:
        patient: The patient, whose timeline follows a restated figure.
        visits: The patient's visits, corrected in place.

    Returns:
        How many counts and passages changed.
    """
    counts = passages = 0
    for visit in visits:
        moved = sum(the_count_settled(metric) for panel in visit.get("lab_results") or []
                    for metric in panel.get("metrics") or [])
        counts += moved
        if moved:
            passages += rewritten_in_the_visit_and_its_plan(patient, visit, _the_note_quoting_the_panel)
    return tallied({"counts written on their own scale": counts,
                    "passages quoting a white count restated": passages})


def main() -> None:
    """Let a blood count be written on the scale its unit names."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    print(json.dumps(correct_each_record(correct, parser.parse_args().dry_run), indent=1))


if __name__ == "__main__":
    main()
