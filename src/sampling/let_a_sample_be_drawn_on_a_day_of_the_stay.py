"""Date every sample on a day the stay it was drawn in actually ran.

A panel drawn during an admission carries the day of the stay it was taken on. A stay of N nights
runs over N+1 days -- admitted on the first, discharged on the morning of the last -- so the last
day a sample can be drawn on is one past the nights. Three panels are dated past that, and all
three are the same shape: a follow-up full blood count on day three of a one-night admission.

Each visit answers itself. PT000986's ICU day records a tryptase and electrolytes on day one and
again on day two, a baseline blood count on day one, and the follow-up count on day three; the
observation chart runs days one and two, every other panel of the visit is dated one or two, and
the stay is one night. EV000171's and EV000463's do the same. So the follow-up count is dated the
second day, which is the day it was drawn on.

Eighteen other panels are dated a day past the last round their chart records, and those are
right: the chart stops at the last night and the sample is the discharge morning's -- a
C-reactive protein on day three of a two-night stay, a blood count on day five of a four-night
one. Imaging is sound throughout: of eleven hundred and nine dated studies in the two cohorts,
not one falls past its own stay.

Usage:
    python src/sampling/let_a_sample_be_drawn_on_a_day_of_the_stay.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "emr.json", "eval": "emr_eval.json"}


class AsTheSampleIsDated(NamedTuple):
    """One panel dated past the stay it was drawn in, and the day its visit says it was."""

    mrn: str
    at: int
    panel: int
    was: int
    instead: int
    because: str


AS_THE_SAMPLE_IS_DATED: Dict[str, Tuple[AsTheSampleIsDated, ...]] = {
    "train": (
        AsTheSampleIsDated("PT000986", 2, 3, 3, 2,
                           "a one-night stay charted over days one and two"),
    ),
    "eval": (
        AsTheSampleIsDated("EV000171", 9, 1, 3, 2,
                           "a one-night stay charted over days one and two"),
        AsTheSampleIsDated("EV000463", 1, 2, 3, 2,
                           "a one-night stay charted over days one and two"),
    ),
}


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_last_day_charted(event: Dict[str, Any]) -> Optional[int]:
    """The last day of the stay this visit's observation chart records a round on."""
    charted = [row.get("day") for row in event.get("observation_chart") or []
               if row.get("day") is not None]
    return max(charted) if charted else None


def dated(event: Dict[str, Any], row: AsTheSampleIsDated) -> bool:
    """Date one panel on the day of the stay it was drawn on, in place.

    Args:
        event: The visit holding the panel, rewritten in place.
        row: The panel and the two days.

    Returns:
        Whether the day was written, which is `False` once it already reads the new one.

    Raises:
        ValueError: If the visit holds no such panel, or the panel is dated neither day.
    """
    panels = event.get("lab_results") or []
    if row.panel >= len(panels):
        msg = f"No panel {row.panel} of {row.mrn} visit {row.at}"
        raise ValueError(msg)
    written = panels[row.panel].get("day")
    if written == row.instead:
        return False
    if written != row.was:
        msg = (f"{row.mrn} visit {row.at} panel {row.panel} is dated day {written}, "
               f"not day {row.was}")
        raise ValueError(msg)
    panels[row.panel]["day"] = row.instead
    return True


def _cohort(path: Path, cohort: str, dry_run: bool) -> Dict[str, int]:
    """Date one cohort's samples, counting the stay each was drawn in.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    chart = json.loads(path.read_text(encoding="utf-8"))
    counts: Dict[str, int] = {}
    for row in AS_THE_SAMPLE_IS_DATED[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        if dated(event, row):
            counts[row.because] = counts.get(row.because, 0) + 1
    if not dry_run:
        write(path, chart)
    return counts


def main() -> None:
    """Date every sample on a day the stay it was drawn in actually ran."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(DATA_DIR / filename, cohort, arguments.dry_run)
                      for cohort, filename in COHORT_FILES.items()}, indent=1))


if __name__ == "__main__":
    main()
