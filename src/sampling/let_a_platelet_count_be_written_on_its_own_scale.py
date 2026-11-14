"""Let a platelet count be written on the scale its own unit names.

Four counts in two eval visits read "350000 x10^9/L" and "340000 x10^9/L", judged against a band
written the same way, "150000-450000 x10^9/L". The figures are the per-microlitre ones and the unit
is per litre, so the pair is internally consistent and `outside_range` has nothing to say about it:
both sides are adrift together, which is why neither the flag nor
`let_a_range_be_written_in_the_unit_its_result_is` reports them.

What refutes them is the analyte rather than the band. A platelet count of 350,000 x10^9/L is
350 billion platelets in a litre of blood; extreme thrombocytosis reaches about 2,000 x10^9/L, and
the corpus writes 8,004 of its counts in that unit with figures like 350. So the figure is the per
microlitre reading and moving it by a thousand puts both sides on the scale their unit names.

A generic screen does not find this. Asked for every result more than fifty times the top of its
own band, the corpus returns 71, and they are almost all real: a lipase of 3,860 U/L in acute
pancreatitis, an aspartate aminotransferase of 2,300 in severe hepatitis, a C-reactive protein of
383 mg/L in sepsis, a troponin of 3.5 ng/mL in an infarct, a urine white cell count of >379 per
high-power field in pyuria. Severe illness produces results many times a normal band, so the bound
has to come from what the analyte can be, not from a ratio.

Each record keeps its own punctuation: EV000045 writes its band with a hyphen and EV000214 with a
non-breaking one, and the replacement band is spelled the way the record already spells it.

Usage:
    python src/sampling/let_a_platelet_count_be_written_on_its_own_scale.py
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
THE_MEASUREMENT = "platelet"
# How the corpus writes the unit, in 8,004 of its counts.
THE_UNIT_PER_LITRE = "10^9/L"
# Extreme thrombocytosis reaches about this many platelets per litre, in units of 10^9. A count
# above it is not a severe result; it is the per-microlitre figure under a per-litre unit.
WHAT_A_COUNT_CAN_REACH = 2000.0


class AsTheCountReads(NamedTuple):
    """One platelet count written on the wrong scale, and the band it is judged against."""

    mrn: str
    at: int
    was: str
    instead: str
    band_was: str
    band_instead: str


AS_THE_COUNT_READS: Dict[str, Tuple[AsTheCountReads, ...]] = {
    "train": (),
    "eval": (
        AsTheCountReads("EV000045", 4, "350000 x10^9/L", "350 x10^9/L",
                        "150000-450000 x10^9/L", "150-450 x10^9/L"),
        AsTheCountReads("EV000045", 4, "340000 x10^9/L", "340 x10^9/L",
                        "150000-450000 x10^9/L", "150-450 x10^9/L"),
        AsTheCountReads("EV000214", 3, "350000 x10^9/L", "350 x10^9/L",
                        "150000‑450000 x10^9/L", "150‑450 x10^9/L"),
        AsTheCountReads("EV000214", 3, "340000 x10^9/L", "340 x10^9/L",
                        "150000‑450000 x10^9/L", "150‑450 x10^9/L"),
    ),
}


def is_one_blood_can_hold(written: object) -> Optional[bool]:
    """Whether a platelet count written per litre is one blood can hold.

    Args:
        written: The reading as it is recorded, unit included.

    Returns:
        `True` or `False`, and `None` where the reading holds no figure or no per-litre unit.
    """
    said = str(written or "")
    figure = reading(said)
    if figure is None or THE_UNIT_PER_LITRE not in said.replace("⁹", "^9"):
        return None
    return figure <= WHAT_A_COUNT_CAN_REACH


def every_count_in(event: Dict[str, Any]) -> Tuple[Dict[str, Any], ...]:
    """Every platelet count one visit reports, so a caller can correct one in place."""
    return tuple(metric for panel in event.get("lab_results") or ()
                 for metric in panel.get("metrics") or ()
                 if THE_MEASUREMENT in str(metric.get("name") or "").lower())


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """The visit of one record whose own event index is `at`."""
    return next((event for event in events or ()
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def settled(event: Dict[str, Any], row: AsTheCountReads) -> int:
    """Write one count and its band onto the scale their unit names, in place.

    Args:
        event: The visit whose panel is corrected in place.
        row: The reading, the band and their replacements.

    Returns:
        How many metrics moved, which is nought once the visit has settled.
    """
    moved = 0
    for metric in every_count_in(event):
        if str(metric.get(WHERE_THE_VALUE_IS) or "") != row.was:
            continue
        metric[WHERE_THE_VALUE_IS] = row.instead
        if str(metric.get(WHERE_THE_RANGE_IS) or "") == row.band_was:
            metric[WHERE_THE_RANGE_IS] = row.band_instead
        flagged = outside_range(row.instead, metric.get(WHERE_THE_RANGE_IS))
        if flagged is not None:
            metric[WHERE_THE_FLAG_IS] = flagged
        moved += 1
    return moved


def _cohort(cohort: str) -> Dict[str, int]:
    """Settle every count one cohort's roster names.

    Raises:
        ValueError: If a measured visit is no longer in the chart.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    counted: Dict[str, int] = {}
    for row in AS_THE_COUNT_READS[cohort]:
        event = the_visit_at(charts.get(row.mrn), row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        if settled(event, row):
            counted["a count written on the wrong scale"] = counted.get(
                "a count written on the wrong scale", 0) + 1
    if counted:
        corpus_files.write(path, charts)
    return counted


def main() -> Dict[str, Dict[str, int]]:
    """Settle every platelet count the roster names.

    Returns:
        What moved in each cohort, empty where nothing did.
    """
    return {cohort: counted for cohort in CHART_FILES if (counted := _cohort(cohort))}


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
