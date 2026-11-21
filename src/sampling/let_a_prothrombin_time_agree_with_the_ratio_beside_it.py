"""Let a prothrombin time agree with the ratio printed beside it.

An INR is a prothrombin time divided by the laboratory's mean normal one and raised to the reagent's
sensitivity index: `INR = (PT / 12.5) ^ ISI`. A coagulation panel states both, and 817 of them do, but
the two were drawn independently, so 135 pairs disagree by more than 0.4 of a ratio: PT000053's
fifteenth visit reads a prothrombin time of 12.5 seconds, flagged normal, beside an INR of 1.9;
PT000283's rodenticide poisoning reads a PT of 28 seconds beside an INR of 6.2, which is a time of 77.

The INR is the figure the record argues from. In 89 of the 135 the note quotes the ratio ("INR 6.2",
"fresh frozen plasma was given for INR 1.9", "vitamin K until INR <2") and only four quote the time,
and the plans act on the ratio, in vitamin K, plasma and anticoagulant dosing. So the time is the
figure that moves, to the one the ratio implies on a reagent with an index of 1.0 -- the index at
which the ratio is simply the time over 12.5 -- rounded to the half second the corpus writes it in,
and flagged against the band printed beside it. The notes that quote a time (PT000018's "PT 27",
PT000283's "PT 28 sec") follow it. A pair that agrees to within 0.4, which includes the 32 INRs of 1.2
beside a time of 14 to 14.6, is not touched.

Usage:
    python src/sampling/let_a_prothrombin_time_agree_with_the_ratio_beside_it.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.lab_values import outside_range, reading
from sampling.correct_each_record import (
    correct_each_record, rewritten_in_the_visit_and_its_plan, tallied)

MEAN_NORMAL_PROTHROMBIN_SECONDS = 12.5
INTERNATIONAL_SENSITIVITY_INDEX = 1.0
# How far a ratio may sit from the one its time implies before the pair is a disagreement.
WHAT_A_PAIR_MAY_DIFFER_BY = 0.4
THE_HALF_SECOND_A_TIME_IS_WRITTEN_IN = 0.5
A_PROTHROMBIN_TIME = re.compile(r"^(?:PT|Prothrombin time)(?: \(.*\))?$", re.I)
AN_INR = re.compile(r"^(?:INR|international normali[sz]ed ratio.*)$", re.I)
A_FIGURE_AND_UNIT = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(.*)$")


def the_time_the_ratio_implies(ratio: float) -> float:
    """The prothrombin time, in seconds, an INR is the ratio of.

    Args:
        ratio: The INR.

    Returns:
        The time, to the half second.
    """
    seconds = MEAN_NORMAL_PROTHROMBIN_SECONDS * ratio ** (1.0 / INTERNATIONAL_SENSITIVITY_INDEX)
    return round(seconds / THE_HALF_SECOND_A_TIME_IS_WRITTEN_IN) * THE_HALF_SECOND_A_TIME_IS_WRITTEN_IN


def the_pairs_of(panel: Dict[str, Any]) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Each prothrombin time of a panel with the INR beside it, in the order the panel holds them."""
    metrics = panel.get("metrics") or []
    times = [m for m in metrics if A_PROTHROMBIN_TIME.match(str(m.get("name")).strip())]
    ratios = [m for m in metrics if AN_INR.match(str(m.get("name")).strip())]
    return list(zip(times, ratios))


def the_pair_disagrees(time: Dict[str, Any], ratio: Dict[str, Any]) -> bool:
    """Whether an INR sits further than a pair may from the one its prothrombin time implies."""
    seconds, inr = reading(time.get("observed_value")), reading(ratio.get("observed_value"))
    if seconds is None or inr is None:
        return False
    return abs(inr - seconds / MEAN_NORMAL_PROTHROMBIN_SECONDS) > WHAT_A_PAIR_MAY_DIFFER_BY


def the_time_written(time: Dict[str, Any], ratio: Dict[str, Any]) -> Tuple[str, str]:
    """Write a prothrombin time as the ratio implies, in the unit it was written in, and flag it.

    Args:
        time: The prothrombin time metric, corrected in place.
        ratio: The INR beside it.

    Returns:
        The figure the time was, and the figure it is.
    """
    found = A_FIGURE_AND_UNIT.match(str(time["observed_value"]))
    was, unit = found.group(1), found.group(2)
    now = f"{the_time_the_ratio_implies(reading(ratio['observed_value'])):g}"
    time["observed_value"] = f"{now} {unit}".strip()
    flag = outside_range(time["observed_value"], time.get("reference_range"))
    if flag is not None:
        time["is_abnormal"] = flag
    return was, now


def the_repeats_kept_apart(visit: Dict[str, Any]) -> int:
    """Move a prothrombin time by a half second where its ratio made it a copy of an earlier draw, in place.

    Two draws of one visit that read the same ratio read the same time once the time follows the ratio, and
    `let_a_draw_be_reported_once` and `let_a_repeated_figure_be_a_separate_reading` keep a repeat a reading of
    its own; a half second is the step the corpus writes a time in.

    Args:
        visit: One visit, corrected in place.

    Returns:
        How many times moved.
    """
    seen, moved = set(), 0
    for panel in visit.get("lab_results") or []:
        figures = (panel.get("panel_name"), tuple((m.get("name"), m.get("observed_value")) for m in panel.get("metrics") or []))
        pairs = the_pairs_of(panel)
        while figures in seen and pairs:
            time = pairs[0][0]
            found = A_FIGURE_AND_UNIT.match(str(time["observed_value"]))
            time["observed_value"] = f"{float(found.group(1)) - THE_HALF_SECOND_A_TIME_IS_WRITTEN_IN:g} {found.group(2)}".strip()
            figures = (panel.get("panel_name"), tuple((m.get("name"), m.get("observed_value")) for m in panel.get("metrics") or []))
            moved += 1
        seen.add(figures)
    return moved


def _quoted_time_restated(was: str, now: str):
    """What a passage becomes when the time it quoted has moved."""
    quoted = re.compile(rf"(\b(?:PT|prothrombin time)\b[^\d.\n/]{{0,14}}?)(?<![\d.]){re.escape(was)}(?![\d.])", re.I)
    return lambda passage: quoted.sub(lambda found: found.group(1) + now, passage)


def correct(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> Dict[str, int]:
    """Bring each prothrombin time of one record to the ratio beside it.

    Args:
        patient: The patient, whose timeline follows a restated figure.
        visits: The patient's visits, corrected in place.

    Returns:
        How many times moved, and how many passages quoting one were restated.
    """
    moved = passages = 0
    for visit in visits:
        moved_here = moved
        for panel in visit.get("lab_results") or []:
            for time, ratio in the_pairs_of(panel):
                if not the_pair_disagrees(time, ratio):
                    continue
                was, now = the_time_written(time, ratio)
                moved += 1
                passages += rewritten_in_the_visit_and_its_plan(patient, visit, _quoted_time_restated(was, now))
        if moved > moved_here:
            moved += the_repeats_kept_apart(visit)
    return tallied({"prothrombin times brought to their ratio": moved,
                    "passages quoting a time restated": passages})


def main() -> None:
    """Let a prothrombin time agree with the ratio printed beside it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    print(json.dumps(correct_each_record(correct, parser.parse_args().dry_run), indent=1))


if __name__ == "__main__":
    main()
