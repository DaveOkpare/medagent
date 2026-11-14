"""Let one draw be reported once, not twice into the same visit.

A visit's `lab_results` is a list of panels, and the corpus says when each was taken: 22,010 of
its 37,320 panels carry a `day` of the stay and 1,577 a `clock_time` as well. A panel that names
its day is a point in a series -- an electrolytes panel on days 1, 2, 3, 4 and 5 of an admission
is five draws -- and a reading repeated across a series is a finding, not a copy.

That is where this class was first measured too widely. Thirty-two panels agree with another panel
of the same visit in every field a panel has, the day included, and taking them out deleted real
measurements: a bedside glucose is charted two to six times on one day with no clock time, so two
readings of 5.5 mmol/L on day 2 are two sticks that agreed, and PT000380's electrolytes on days 2,
4 and 5 are three draws a stable patient reproduced. One of them was a plateau another pass had
settled on purpose -- PT000031's capillary glucose comes down from 620 mg/dL and holds at 81 for
three readings, which is what a corrected hyperglycaemia looks like. Byte-identity never told a
duplicate report from a series that stopped moving, and all thirty-one of those panels stand.

What is left is the one case the record itself cannot have meant twice. PT000184's visit 14 holds
two urinalysis dipsticks with no day, the same specimen, the same indication -- "screen for
urinary infection given past pyelonephritis and recent urinary symptoms" -- and the same eight
readings down to a specific gravity of 1.015. An undated panel is not a point in a dated series,
so there is nothing to tell the two apart: it is one dipstick written into the visit twice.

So the rule is narrow by construction: a panel is a copy only where neither it nor the panel it
copies carries a day, which is the only arrangement in which the corpus offers no way to order
them. One panel in the whole corpus answers to that, and the sweep reports nothing once it has
gone.

Usage:
    python src/sampling/let_a_draw_be_reported_once.py [--dry-run]
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from data import corpus_files
from data.corpus_files import read

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
WHERE_THE_PANELS_ARE = "lab_results"
WHEN_A_PANEL_WAS_TAKEN = "day"
# Every field a panel carries, so two panels are the same draw only when all of them agree.
WHAT_TELLS_ONE_DRAW_FROM_ANOTHER = ("panel_name", "specimen", "indication", "day", "clock_time")
# What the census found in each cohort, which is the ceiling: a sweep wider than this has stopped
# meaning what it meant when it was measured, so it stops instead.
WHAT_THE_CENSUS_FOUND = {"train": 1, "eval": 0}


def as_one_draw(panel: Dict[str, Any]) -> Tuple[Any, ...]:
    """Everything that distinguishes one draw from another, including what it reported.

    Args:
        panel: One panel of a visit's lab results.

    Returns:
        A key equal for two panels only where nothing recorded tells them apart.
    """
    return (tuple(str(panel.get(field) or "") for field in WHAT_TELLS_ONE_DRAW_FROM_ANOTHER)
            + (tuple(sorted((str(metric.get("name") or ""),
                             str(metric.get("observed_value") or ""))
                            for metric in panel.get("metrics") or ())),))


def the_groups_of(event: Dict[str, Any]) -> Dict[Tuple[Any, ...], List[Dict[str, Any]]]:
    """One visit's panels gathered by the draw they report."""
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for panel in event.get(WHERE_THE_PANELS_ARE) or ():
        groups[as_one_draw(panel)].append(panel)
    return groups


def is_one_draw_written_twice(group: List[Dict[str, Any]]) -> bool:
    """Whether a group of matching panels is one draw copied rather than a series that agreed.

    Args:
        group: Panels of one visit that report the same draw.

    Returns:
        `True` where there are several and none of them says which day it was taken on, so the
        record offers no way to order them.
    """
    return len(group) > 1 and all(panel.get(WHEN_A_PANEL_WAS_TAKEN) is None for panel in group)


def the_copies_in(event: Dict[str, Any]) -> int:
    """How many panels of one visit are an undated copy of another panel of the same visit."""
    return sum(len(group) - 1 for group in the_groups_of(event).values()
               if is_one_draw_written_twice(group))


def the_draws_of(event: Dict[str, Any]) -> List[Dict[str, Any]]:
    """One visit's panels with every undated copy after the first of each draw left out.

    The first of each group is kept and the order of the rest is untouched, so a visit that holds
    no copies reads back exactly as it was, and a dated series is never thinned.

    Args:
        event: The visit, which is not changed.

    Returns:
        The panels to keep.
    """
    copied = {key for key, group in the_groups_of(event).items()
              if is_one_draw_written_twice(group)}
    kept: List[Dict[str, Any]] = []
    held = set()
    for panel in event.get(WHERE_THE_PANELS_ARE) or ():
        key = as_one_draw(panel)
        if key in copied and key in held:
            continue
        held.add(key)
        kept.append(panel)
    return kept


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Report one draw once in every visit of one cohort.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        How many copies were taken out, empty where none were.

    Raises:
        ValueError: If the sweep would take out more copies than the census measured.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    counted = 0
    for visits in charts.values():
        for event in visits:
            copies = the_copies_in(event)
            if not copies:
                continue
            event[WHERE_THE_PANELS_ARE] = the_draws_of(event)
            counted += copies
    allowed = WHAT_THE_CENSUS_FOUND[cohort]
    return ({"a draw reported twice": counted}
            if _written(path, charts, counted, allowed, dry_run) else {})


def _written(path: Path, charts: Dict[str, Any], counted: int, allowed: int,
             dry_run: bool) -> bool:
    """Write the cohort where anything moved, refusing a sweep wider than the census."""
    if counted > allowed:
        msg = (f"{path.name}: {counted} copies is more than the {allowed} measured, "
               f"so what counts as one draw has changed and the sweep stops")
        raise ValueError(msg)
    if counted and not dry_run:
        corpus_files.write(path, charts)
    return bool(counted)


def main() -> None:
    """Report one draw once in every visit of both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
