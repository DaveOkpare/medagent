"""
Makes an observation chart open on the arrival reading its own visit recorded.

A ward encounter states one set of observations in `vitals` and then charts the stay hour by hour in
`observation_chart`. The two are the same measurement seen twice: the chart's earliest row is the
arrival, and in sixteen hundred and sixty-one encounters it carries exactly what `vitals` carries.

In ninety-nine it does not. Eighty-five disagree about the blood pressure, fifty about the
respiratory rate, forty-six about the pulse, thirty-nine about the oxygen saturation and five about
the temperature -- two hundred and twenty-five figures in all, each one a visit reporting its own
arrival twice and differently.

`vitals` settles it, because the prose is written from it: fifteen notes quote an arrival pulse
their chart's first row denies, and in every one of the fifteen the figure they quote is the one
`vitals` holds. "Vital signs on admission (day 1, 06:00) were BP 88/54 mmHg, PR 104 bpm" sits beside
a chart whose 06:00 row says 90. So the chart's arrival row takes what `vitals` recorded, and the
rest of the chart, which is the stay rather than the arrival, is left alone.

The arrival row is found by day and clock time rather than by position, because three charts are
not stored in time order; those three are sorted, which changes no figure.

Usage:
    python src/sampling/let_the_chart_open_on_the_arrival_it_recorded.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": "emr.json", "eval": "emr_eval.json"}

# What an arrival records. A chart row may hold other things -- a nursing note, an early warning
# score -- that `vitals` has no opinion about, and those are not compared.
AS_THE_ARRIVAL_IS_MEASURED = ("BP", "PR", "RR", "Temp_celsius", "oxygen_saturation_pct")


def when_a_row_was_taken(row: Dict[str, Any]) -> Tuple[Any, str]:
    """A chart row's place in the stay, as (day, clock time), for ordering.

    Args:
        row: One row of the observation chart.

    Returns:
        The day and the time, with a missing day sorted last so it cannot be read as the arrival.
    """
    day = row.get("day")
    return (day if isinstance(day, (int, float)) else float("inf"), str(row.get("clock_time") or ""))


def the_arrival_row(chart: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The earliest row of an observation chart, by day and clock time.

    Args:
        chart: The visit's observation chart.

    Returns:
        The row, or `None` for an empty chart.
    """
    return min(chart, key=when_a_row_was_taken) if chart else None


def the_arrival_settled(encounter: Dict[str, Any]) -> Dict[str, int]:
    """Make one visit's chart open on the arrival its `vitals` recorded, in place.

    Args:
        encounter: The visit, changed in place.

    Returns:
        How many figures changed, by the name each is recorded under.
    """
    chart = encounter.get("observation_chart") or []
    row = the_arrival_row(chart)
    recorded = encounter.get("vitals") or {}
    if row is None or not recorded:
        return {}
    charted = row.get("vitals")
    if not isinstance(charted, dict):
        return {}
    changed: Dict[str, int] = {}
    for measured in AS_THE_ARRIVAL_IS_MEASURED:
        arrival, stated = charted.get(measured), recorded.get(measured)
        if arrival is None or stated is None or str(arrival).strip() == str(stated).strip():
            continue
        charted[measured] = stated
        changed[f"an arrival {measured} brought to what the visit recorded"] = 1
    return changed


def the_chart_ordered(encounter: Dict[str, Any]) -> bool:
    """Put one visit's chart rows in the order they were taken, in place.

    Args:
        encounter: The visit, changed in place.

    Returns:
        Whether the order changed.
    """
    chart = encounter.get("observation_chart") or []
    in_order = sorted(chart, key=when_a_row_was_taken)
    if chart == in_order:
        return False
    encounter["observation_chart"] = in_order
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's arrival rows."""
    path = DATA_DIR / COHORT_FILES[cohort]
    emr = json.loads(path.read_text(encoding="utf-8"))
    changed: Dict[str, int] = {}
    visits = 0
    for encounters in emr.values():
        for encounter in encounters:
            if the_chart_ordered(encounter):
                changed["a chart put back in the order it was taken"] = \
                    changed.get("a chart put back in the order it was taken", 0) + 1
            settled = the_arrival_settled(encounter)
            for name, how_many in settled.items():
                changed[name] = changed.get(name, 0) + how_many
            visits += bool(settled)
    if changed:
        changed["visits"] = visits
        if not dry_run:
            write(path, emr)
    return changed


def main() -> None:
    """Let every observation chart open on the arrival its own visit recorded."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
