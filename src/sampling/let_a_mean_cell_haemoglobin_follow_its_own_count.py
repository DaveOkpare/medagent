"""Let a mean cell haemoglobin follow the count it is drawn from.

A blood count ties its own figures together: the mean cell volume is the haematocrit over the red
cell count, the mean cell haemoglobin concentration is the haemoglobin over the haematocrit, and
the mean cell haemoglobin is the haemoglobin over the red cell count, which is also the volume
times the concentration. Across 8,223 counts the volume and the concentration hold everywhere, and
`draw_the_blood_count_from_its_parts` is why.

Six mean cell haemoglobins do not. Each is between 2.4 and 6.0 picograms away from what its own
count makes it, and the two derivations agree with each other to within 0.7 of a picogram while
both disagree with the figure written down -- PT000818's count gives 32.2 from its haemoglobin and
red cells and 31.8 from its volume and concentration, and reports 26.2. So the written figure is
the single outlier in its own panel and takes the value the count gives it, to the precision that
panel writes.

The pass that owns the blood count is not what fixes them. Running it would redraw 2,028 counts
across 739 patients to settle these six, which is the churn that pass's own backlog is made of.

Usage:
    python src/sampling/let_a_mean_cell_haemoglobin_follow_its_own_count.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
WHERE_THE_VALUE_IS = "observed_value"
A_FIGURE = re.compile(r"-?\d+(?:\.\d+)?")
# How the three lines a mean cell haemoglobin answers to are named, whichever spelling is used.
AS_THE_HAEMOGLOBIN_IS_NAMED = re.compile(
    r"^(?!.*a1c).*\b(?:haemoglobin|hemoglobin|Hb)\b", re.I)
AS_THE_RED_CELLS_ARE_NAMED = re.compile(r"red blood cell|\bRBC\b", re.I)
AS_THE_CELL_HAEMOGLOBIN_IS_NAMED = re.compile(
    r"mean cell h(?:ae|e)moglobin(?! concentration)|\bMCH\b(?!C)", re.I)
# Decilitres to litres, which is what turns grams per decilitre over a count in millions into
# picograms per cell.
TENTHS_OF_A_LITRE = 10.0


class AsTheCellHaemoglobinFollows(NamedTuple):
    """One mean cell haemoglobin that is not what its own count makes it."""

    mrn: str
    at: int
    panel: int
    metric: int
    was: str
    instead: str


AS_THE_CELL_HAEMOGLOBIN_FOLLOWS: Dict[str, Tuple[AsTheCellHaemoglobinFollows, ...]] = {
    "train": (
        AsTheCellHaemoglobinFollows("PT000079", 1, 1, 4, "26.7 pg", "28.8 pg"),
        AsTheCellHaemoglobinFollows("PT000203", 17, 1, 4, "31.7 pg", "29.0 pg"),
        AsTheCellHaemoglobinFollows("PT000409", 10, 3, 4, "28 pg", "31 pg"),
        AsTheCellHaemoglobinFollows("PT000465", 17, 0, 4, "27.1 pg", "30.2 pg"),
        AsTheCellHaemoglobinFollows("PT000818", 1, 3, 4, "26.2 pg", "31.8 pg"),
    ),
    "eval": (
        AsTheCellHaemoglobinFollows("EV000054", 1, 1, 4, "27.4 pg", "30.4 pg"),
    ),
}


def the_figure_in(written: Any) -> Optional[float]:
    """The number in a recorded reading, or `None` where it holds none."""
    found = A_FIGURE.search(str(written if written is not None else ""))
    return float(found.group(0)) if found else None


def the_metric_named(metrics: Any, named: re.Pattern) -> Optional[Dict[str, Any]]:
    """The first metric of a panel whose name reads the way a pattern does."""
    return next((metric for metric in metrics or []
                 if named.search(str(metric.get("name") or ""))), None)


def the_cell_haemoglobin_of(metrics: Any) -> Optional[float]:
    """What a panel's haemoglobin and red cell count make its mean cell haemoglobin.

    Args:
        metrics: One panel's metrics.

    Returns:
        The picograms per cell, or `None` where either line cannot be read.
    """
    haemoglobin = the_figure_in(
        (the_metric_named(metrics, AS_THE_HAEMOGLOBIN_IS_NAMED) or {}).get(WHERE_THE_VALUE_IS))
    red_cells = the_figure_in(
        (the_metric_named(metrics, AS_THE_RED_CELLS_ARE_NAMED) or {}).get(WHERE_THE_VALUE_IS))
    if haemoglobin is None or not red_cells:
        return None
    return haemoglobin * TENTHS_OF_A_LITRE / red_cells


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def followed(event: Dict[str, Any], row: AsTheCellHaemoglobinFollows) -> bool:
    """Write one mean cell haemoglobin to what its own count makes it, in place.

    Args:
        event: The visit whose panel is rewritten in place.
        row: Where the figure sits and the two readings of it.

    Returns:
        Whether the figure was written, which is `False` once it already reads the new one.

    Raises:
        ValueError: If the metric is gone, or reads neither value.
    """
    panels = event.get("lab_results") or []
    metrics = panels[row.panel].get("metrics") or [] if row.panel < len(panels) else []
    metric = metrics[row.metric] if row.metric < len(metrics) else None
    if metric is None:
        msg = f"{row.mrn} visit {row.at} has no metric {row.metric} in panel {row.panel}"
        raise ValueError(msg)
    written = metric.get(WHERE_THE_VALUE_IS)
    if written == row.instead:
        return False
    if written != row.was:
        msg = f"{row.mrn} visit {row.at} reads {written!r}, not {row.was!r}"
        raise ValueError(msg)
    metric[WHERE_THE_VALUE_IS] = row.instead
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Make one cohort's mean cell haemoglobins follow their own counts.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    chart = json.loads(path.read_text(encoding="utf-8"))
    written = 0
    for row in AS_THE_CELL_HAEMOGLOBIN_FOLLOWS[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        written += followed(event, row)
    if written and not dry_run:
        write(path, chart)
    return {"a cell haemoglobin its own count denies": written} if written else {}


def main() -> None:
    """Let every mean cell haemoglobin follow the count it is drawn from."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
