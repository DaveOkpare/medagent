"""Let potassium be replaced in the unit its own order is written in.

A unit is a measure of insulin's activity, and potassium has none. Six passages in five records
write a replacement dose of potassium in units, and in every one of them the same visit's order
reads 20.0 mmol, so the record settles it without going outside itself.

The corpus writes potassium three ways and all three are right: 1.5 g intravenously every eight
hours in 39 orders, 600 mg orally three times daily in 17, and 20 mmol intravenously in 24 --
along with 10 mmol an hour as an infusion, which is what PT000169's "then added 10 units per
hour" is. The grams and the millimoles are the same dose written two ways, 1.5 g of potassium
chloride being about 20 mmol, so a note writing either is left alone.

What separates these six from the twenty-two other passages the detector reports is the drug the
figure belongs to. "Regular insulin infusion 5 units/h and potassium chloride 40 mmol IV" is
correct twice over; it is only when the unit follows the potassium that the record disagrees
with itself.

Usage:
    python src/sampling/let_potassium_be_replaced_in_its_own_unit.py
"""

from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

from data import corpus_files

from data.corpus_files import read

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
BETWEEN_A_FIGURE_AND_ITS_UNIT = "\u202f"
IN_MILLIMOLES = "mmol"


class AsPotassiumIsMeasured(NamedTuple):
    """One replacement dose of potassium written in the unit that measures insulin."""

    mrn: str
    at: int
    field: str
    said: str
    read_as: str


AS_POTASSIUM_IS_MEASURED: Dict[str, Tuple[AsPotassiumIsMeasured, ...]] = {
    "train": (
        AsPotassiumIsMeasured("PT000005", 9, "daily_notes",
                              f"Potassium 20{BETWEEN_A_FIGURE_AND_ITS_UNIT}units IV",
                              f"Potassium 20{BETWEEN_A_FIGURE_AND_ITS_UNIT}{IN_MILLIMOLES} IV"),
        AsPotassiumIsMeasured("PT000005", 9, "observations",
                              f"replacement 40{BETWEEN_A_FIGURE_AND_ITS_UNIT}units IV",
                              f"replacement 40{BETWEEN_A_FIGURE_AND_ITS_UNIT}"
                              f"{IN_MILLIMOLES} IV"),
        AsPotassiumIsMeasured("PT000169", 16, "daily_notes",
                              f"potassium chloride 20{BETWEEN_A_FIGURE_AND_ITS_UNIT}units once,"
                              f" then added 10{BETWEEN_A_FIGURE_AND_ITS_UNIT}units per hour",
                              f"potassium chloride 20{BETWEEN_A_FIGURE_AND_ITS_UNIT}"
                              f"{IN_MILLIMOLES} once, then added"
                              f" 10{BETWEEN_A_FIGURE_AND_ITS_UNIT}{IN_MILLIMOLES} per hour"),
        AsPotassiumIsMeasured("PT000321", 14, "plan",
                              f"potassium chloride 20{BETWEEN_A_FIGURE_AND_ITS_UNIT}units once",
                              f"potassium chloride 20{BETWEEN_A_FIGURE_AND_ITS_UNIT}"
                              f"{IN_MILLIMOLES} once"),
        AsPotassiumIsMeasured("PT000440", 15, "plan",
                              "chloride 20 units IV", f"chloride 20 {IN_MILLIMOLES} IV"),
        AsPotassiumIsMeasured("PT000992", 2, "plan",
                              "20 units IV potassium chloride",
                              f"20 {IN_MILLIMOLES} IV potassium chloride"),
    ),
    "eval": (),
}


def the_visit_at(charts: Dict[str, Any], mrn: str, at: int) -> Optional[Dict[str, Any]]:
    """Return the visit a row addresses, by its own event index rather than its position."""
    return next((event for event in charts.get(mrn) or ()
                 if event["metadata"]["event_index"] == at), None)


def measured_in_millimoles(event: Dict[str, Any], row: AsPotassiumIsMeasured) -> int:
    """Write the replacement dose in millimoles, in place.

    Returns:
        How many doses moved, which is nought once the passage has settled.
    """
    body = (event.get("note") or {}).get("note") or {}
    said = body.get(row.field)
    if not isinstance(said, str) or row.said not in said:
        return 0
    body[row.field] = said.replace(row.said, row.read_as, 1)
    return 1


def _cohort(cohort: str) -> int:
    """Re-measure every dose one cohort's roster names.

    Raises:
        ValueError: If a measured visit is no longer in the chart.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    measured = 0
    for row in AS_POTASSIUM_IS_MEASURED[cohort]:
        event = the_visit_at(charts, row.mrn, row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        measured += measured_in_millimoles(event, row)
    if measured:
        corpus_files.write(path, charts)
    return measured


def main() -> Dict[str, int]:
    """Re-measure every dose the roster names.

    Returns:
        How many moved in each cohort, empty where none did.
    """
    return {cohort: measured for cohort in CHART_FILES if (measured := _cohort(cohort))}


if __name__ == "__main__":
    print(main())
