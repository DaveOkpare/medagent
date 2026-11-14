"""Let a urine specific gravity be one urine can have.

Urine is water plus what the kidney puts into it, so it cannot be lighter than water, and the most
concentrated urine a human kidney produces sits around 1.035. Seventeen of the corpus's 1,192
specific gravities fall outside that: ten below 1.000, which is physically impossible rather than
merely abnormal, and seven above 1.040, the highest being 1.073. Every one is already flagged
abnormal against its own 1.005-1.030 band, so the flag is not what is wrong -- the figure is.

Nothing constrains them from the prose. No note in either cohort quotes a specific gravity, so
each replacement is read from the visit it sits in and written in the corpus's own vocabulary,
where 1.015 accounts for 839 of the readings, 1.020 for 230 and 1.030 for 41:

  - a febrile illness concentrates the urine a little, so PT000212's three readings become 1.020
    and 1.025 rather than 0.982, 0.985 and 1.058;
  - urge incontinence in an older adult says nothing about concentration, so PT000412's two
    become the ordinary 1.015;
  - obstructed labour is dehydrating, and PT000805's own fourth dipstick already reads 1.015, so
    its other three sit around it;
  - a kidney in stage 5 failure cannot concentrate or dilute, which is isosthenuria, so
    EV000099's two become 1.010, the figure that says exactly that;
  - hypertensive urgency says nothing either, so EV000173's, EV000223's and EV000351's become
    1.015 and 1.020;
  - sepsis concentrates it, so EV000196's and EV000479's become 1.025.

The flag is recomputed from the new figure against the band the panel already states, because a
reading inside its range is no longer an abnormal one.

Usage:
    python src/sampling/let_a_specific_gravity_be_one_urine_can_have.py
"""

import json
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

from data import corpus_files
from data.corpus_files import read
from data.lab_values import outside_range, reading

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
WHERE_THE_VALUE_IS = "observed_value"
WHERE_THE_FLAG_IS = "is_abnormal"
WHERE_THE_RANGE_IS = "reference_range"
# How the corpus names the measurement, which it writes one way throughout.
THE_MEASUREMENT = "specific gravity"
# Water is 1.000, and the most concentrated urine a kidney produces is about 1.035. A reading
# outside this is not a severe result; it is not urine.
WHAT_URINE_CAN_WEIGH = (1.000, 1.040)


class AsTheGravityReads(NamedTuple):
    """One specific gravity urine cannot have, and the one its own visit supports."""

    mrn: str
    at: int
    was: str
    instead: str


AS_THE_GRAVITY_READS: Dict[str, Tuple[AsTheGravityReads, ...]] = {
    "train": (
        AsTheGravityReads("PT000212", 3, "0.982", "1.020"),
        AsTheGravityReads("PT000212", 7, "0.985", "1.020"),
        AsTheGravityReads("PT000212", 8, "1.058", "1.025"),
        AsTheGravityReads("PT000412", 13, "0.997", "1.015"),
        AsTheGravityReads("PT000412", 15, "1.070", "1.015"),
        AsTheGravityReads("PT000805", 1, "0.969", "1.015"),
        AsTheGravityReads("PT000805", 1, "1.070", "1.020"),
        AsTheGravityReads("PT000805", 1, "0.975", "1.015"),
    ),
    "eval": (
        AsTheGravityReads("EV000099", 13, "0.951", "1.010"),
        AsTheGravityReads("EV000099", 25, "1.070", "1.010"),
        AsTheGravityReads("EV000173", 16, "0.982", "1.015"),
        AsTheGravityReads("EV000173", 20, "1.052", "1.020"),
        AsTheGravityReads("EV000196", 5, "1.073", "1.025"),
        AsTheGravityReads("EV000223", 11, "0.960", "1.015"),
        AsTheGravityReads("EV000351", 3, "0.975", "1.015"),
        AsTheGravityReads("EV000351", 3, "1.052", "1.020"),
        AsTheGravityReads("EV000479", 1, "0.957", "1.025"),
    ),
}


def is_one_urine_can_have(written: object) -> Optional[bool]:
    """Whether a written specific gravity is one urine can have.

    Args:
        written: The reading as it is recorded.

    Returns:
        `True` or `False`, and `None` where the reading holds no figure.
    """
    figure = reading(written)
    if figure is None:
        return None
    return WHAT_URINE_CAN_WEIGH[0] <= figure <= WHAT_URINE_CAN_WEIGH[1]


def every_gravity_in(event: Dict[str, Any]) -> Tuple[Dict[str, Any], ...]:
    """Every specific gravity one visit reports.

    Args:
        event: The visit.

    Returns:
        The metrics themselves, so a caller can correct one in place.
    """
    return tuple(metric for panel in event.get("lab_results") or ()
                 for metric in panel.get("metrics") or ()
                 if THE_MEASUREMENT in str(metric.get("name") or "").lower())


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """The visit of one record whose own event index is `at`."""
    return next((event for event in events or ()
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def settled(event: Dict[str, Any], row: AsTheGravityReads) -> int:
    """Write one specific gravity to the reading its visit supports, in place.

    The flag goes with it: a figure inside the band its own panel states is not abnormal.

    Args:
        event: The visit whose panel is corrected in place.
        row: The reading and its replacement.

    Returns:
        How many metrics moved, which is nought once the visit has settled.
    """
    moved = 0
    for metric in every_gravity_in(event):
        if str(metric.get(WHERE_THE_VALUE_IS) or "") != row.was:
            continue
        metric[WHERE_THE_VALUE_IS] = row.instead
        flagged = outside_range(row.instead, metric.get(WHERE_THE_RANGE_IS))
        if flagged is not None:
            metric[WHERE_THE_FLAG_IS] = flagged
        moved += 1
    return moved


def _cohort(cohort: str) -> Dict[str, int]:
    """Settle every reading one cohort's roster names.

    Raises:
        ValueError: If a measured visit is no longer in the chart.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    counted: Dict[str, int] = {}
    for row in AS_THE_GRAVITY_READS[cohort]:
        event = the_visit_at(charts.get(row.mrn), row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        if settled(event, row):
            counted["a specific gravity urine cannot have"] = counted.get(
                "a specific gravity urine cannot have", 0) + 1
    if counted:
        corpus_files.write(path, charts)
    return counted


def main() -> Dict[str, Dict[str, int]]:
    """Settle every specific gravity the roster names.

    Returns:
        What moved in each cohort, empty where nothing did.
    """
    return {cohort: counted for cohort in CHART_FILES if (counted := _cohort(cohort))}


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
