"""
Stops a glycated haemoglobin moving faster than a red cell can carry it.

HbA1c is the sugar stuck to haemoglobin, and a red cell lives about a hundred and twenty days, so
the figure is an average of the last two to three months. It cannot jump. A patient recorded at 6.0,
then 14.8 a month later, then 13.3, has three results that no single person could have produced:
either the first was somebody else's or the second was.

Ten patients have a jump of four points or more between consecutive visits. The most a well-treated
patient moves is roughly a point a month, and that is a patient doing everything right, so the
allowance here is generous rather than strict -- it catches the impossible and leaves the merely
impressive alone.

Which reading moved is decided the way the weight sweep decides it: the one that disagrees with both
its neighbours is the stray, and it is brought to the edge of what its neighbours allow rather than
to their average, so a real trend keeps its direction.

Usage:
    python src/sampling/hold_the_hba1c_to_its_rate.py [--dry-run]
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
from jobs.common.date_offsets import parse_date_offset_days_ago

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "emr.json", "eval": "emr_eval.json"}

AN_HBA1C = re.compile(r"^(?:hba1c|glycated h(?:a)?emoglobin)", re.I)
A_FIGURE = re.compile(r"^-?\d+(?:\.\d+)?")
# How far a glycated haemoglobin can move in a month. A point a month is a patient whose control has
# turned around completely; anything faster is the red cells not having lived long enough to carry it.
MOVES_AT_MOST_PER_MONTH = 1.0
DAYS_PER_MONTH = 30.0
# Two visits closer than this are one episode, and a repeat within an episode says nothing about rate.
THE_SAME_EPISODE_WITHIN_DAYS = 14.0
# What a laboratory reports: between the lowest a person runs and the highest a meter reads.
A_REPORTABLE_HBA1C = (4.0, 15.0)


def _as_written(figure: float) -> str:
    """A glycated haemoglobin as a report writes it, to one decimal."""
    return f"{figure:.1f}"


def _figure_of(metric: Dict[str, Any]) -> Optional[float]:
    found = A_FIGURE.match(str(metric.get("observed_value") or "").strip())
    return float(found.group(0)) if found else None


def readings_of(encounters: List[Dict[str, Any]]) -> List[Tuple[float, Dict[str, Any]]]:
    """Every glycated haemoglobin in one record, oldest first, with the metric that holds it."""
    found = []
    for encounter in encounters:
        days = parse_date_offset_days_ago(str((encounter.get("metadata") or {}).get("date_offset") or ""))
        if days is None:
            continue
        for panel in encounter.get("lab_results") or []:
            for metric in panel.get("metrics") or []:
                if AN_HBA1C.match(str(metric.get("name") or "")) and _figure_of(metric) is not None:
                    found.append((days, metric))
    return sorted(found, key=lambda item: -item[0])


def believable_move(apart_days: float) -> float:
    """How far a glycated haemoglobin may move between two visits this far apart."""
    months = max(apart_days, THE_SAME_EPISODE_WITHIN_DAYS) / DAYS_PER_MONTH
    return MOVES_AT_MOST_PER_MONTH * months


def _disagrees_by(readings: List[Tuple[float, Dict[str, Any]]], at: int) -> float:
    """How far one reading is beyond what its neighbours allow, summed over both sides."""
    beyond = 0.0
    here, value = readings[at][0], _figure_of(readings[at][1])
    for other in (at - 1, at + 1):
        if not 0 <= other < len(readings):
            continue
        apart = abs(here - readings[other][0])
        moved = abs(value - _figure_of(readings[other][1]))
        beyond += max(0.0, moved - believable_move(apart))
    return beyond


def _brought_within(readings: List[Tuple[float, Dict[str, Any]]], at: int) -> float:
    """Where a stray reading has to sit to be within reach of both its neighbours."""
    value = _figure_of(readings[at][1])
    low, high = A_REPORTABLE_HBA1C
    for other in (at - 1, at + 1):
        if not 0 <= other < len(readings):
            continue
        apart = abs(readings[at][0] - readings[other][0])
        allowed = believable_move(apart)
        beside = _figure_of(readings[other][1])
        low, high = max(low, beside - allowed), min(high, beside + allowed)
    if low > high:
        low = high = (low + high) / 2
    return round(min(max(value, low), high), 1)


def settled(encounters: List[Dict[str, Any]]) -> List[Tuple[float, float]]:
    """Bring one record's glycated haemoglobins within reach of each other, in place.

    Args:
        encounters: The patient's whole record.

    Returns:
        One (was, now) for each reading moved.
    """
    readings = readings_of(encounters)
    moved = []
    while len(readings) > 1:
        # Worst first, but a reading its neighbours leave nowhere to go is not the end of the work:
        # the next one along may still be movable, and stopping there leaves the record as it was.
        beyond = sorted(range(len(readings)), key=lambda at: -_disagrees_by(readings, at))
        settled_one = False
        for at in beyond:
            if _disagrees_by(readings, at) <= 0:
                break
            metric = readings[at][1]
            was, now = _figure_of(metric), _brought_within(readings, at)
            if now == was:
                continue
            written = str(metric.get("observed_value") or "")
            metric["observed_value"] = written.replace(_as_written(was), _as_written(now), 1)
            moved.append((was, now))
            settled_one = True
            break
        if not settled_one:
            break
    return moved


def _cohort(path: Path, dry_run: bool) -> Tuple[int, int]:
    """Settle one cohort, returning (readings moved, patients)."""
    emr = json.loads(path.read_text(encoding="utf-8"))
    moved = patients = 0
    for encounters in emr.values():
        changed = settled(encounters)
        moved += len(changed)
        patients += bool(changed)
    if not dry_run:
        write(path, emr)
    return moved, patients


def main() -> None:
    """Hold every glycated haemoglobin to a rate a red cell can carry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    report = {}
    for cohort, filename in COHORT_FILES.items():
        moved, patients = _cohort(DATA_DIR / filename, arguments.dry_run)
        report[cohort] = {"readings moved": moved, "patients": patients}
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
