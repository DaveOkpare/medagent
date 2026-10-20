"""
Gives each of a hundred and seven acute decompensations its own observations.

A chronic illness that decompensates twice does not present twice with the same numbers. Fifty-one
runs of visits in the corpus do: a man with chronic peptic ulcer disease is admitted five times over
thirteen months, every one graded life-threatening, and every one records a blood pressure of
136/85, a pulse of 109, a respiratory rate of 18 and a saturation of 98 per cent. Three atrial
fibrillation crises read 87/53 and 105. Two dialysis admissions for fluid overload read 148/94 and
26. Each is a template filled once and reused, which is why the figures are identical to the digit
rather than merely close.

The first visit of each run keeps its reading, because it is the one everything else in the record
was written against. Each later one is moved by a few units -- a dozen millimetres of mercury at
most, a dozen beats, a few breaths, a point or two of saturation -- in a direction that keeps
whatever the reading was saying. A hypotensive crisis stays hypotensive and a hypertensive one
hypertensive; a saturation of 88 does not become 95 and a pulse of 109 does not fall to 70. The
derangement is the diagnosis, and only its exact value was invented.

The note is moved with the record, because the note quotes the same figures in its own words --
"BP 136/85 mmHg", "pulse 109 beats per minute", "SpO2 98 % on room air" -- and the corpus holds the
two to each other. Only the stable routine reviews are left alone: a well-controlled hypertensive
seen every six months at 130/80 is reading the same because nothing changed.

Usage:
    python src/sampling/let_no_two_crises_measure_the_same.py [--dry-run]
"""

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "viz"))

from data.corpus_files import write
import clinical_rules as viewer_rules

DATA_DIR = ROOT / "data"
EMR_FILES = {"main": "emr.json", "eval": "emr_eval.json"}

# A visit graded below this is a review rather than a crisis, and two reviews may read alike.
A_CRISIS_IS_GRADED = ("Severe", "Life Threatening")
# The observations a run is matched on. A crisis that shares all four with another is a template.
THE_READING = ("BP", "PR", "RR", "oxygen_saturation_pct")
# How far each observation may move, and the range it has to stay inside.
A_SYSTOLIC_MOVES_BY = (4, 12)
A_DIASTOLIC_MOVES_BY = (3, 8)
A_PULSE_MOVES_BY = (4, 12)
BREATHING_MOVES_BY = (1, 4)
SATURATION_MOVES_BY = (1, 3)
A_SYSTOLIC_STAYS_WITHIN = (60, 230)
A_DIASTOLIC_STAYS_WITHIN = (35, 140)
A_PULSE_STAYS_WITHIN = (35, 185)
BREATHING_STAYS_WITHIN = (8, 60)
SATURATION_STAYS_WITHIN = (70, 100)
# Where each reading sits relative to normal, so a move keeps what it was saying.
A_SYSTOLIC_IS_LOW_BELOW, A_SYSTOLIC_IS_HIGH_ABOVE = 100, 150
A_PULSE_IS_FAST_ABOVE, A_PULSE_IS_SLOW_BELOW = 100, 60
BREATHING_IS_FAST_ABOVE = 22
SATURATION_IS_LOW_BELOW = 94
# A saturation that was not full does not become full: a second crisis in the same lungs may be
# milder, but not well.
A_SATURATION_IS_FULL_AT = 97


def _steps(seed: str, span: Tuple[int, int]) -> int:
    """How far one observation moves, chosen stably from a seed, and in which direction."""
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    size = span[0] + int.from_bytes(digest[:2], "big") % (span[1] - span[0] + 1)
    return size if digest[2] % 2 else -size


def _kept(value: int, moved: int, inside: Tuple[int, int], low: Optional[int],
          high: Optional[int]) -> int:
    """One observation moved while it keeps saying what it said.

    Args:
        value: The reading as it stands.
        moved: Where the move would put it.
        inside: The range any reading of this kind sits in.
        low: The figure below which the reading is abnormally low, or `None`.
        high: The figure above which it is abnormally high, or `None`.

    Returns:
        The moved reading, pulled back where the move would have changed its meaning.
    """
    moved = max(inside[0], min(inside[1], moved))
    if low is not None and value < low:
        moved = min(moved, low - 1)
    if high is not None and value > high:
        moved = max(moved, high + 1)
    if low is not None and high is not None and low <= value <= high:
        moved = max(low, min(high, moved))
    return moved


def the_reading_moved(vitals: Dict[str, Any], seed: str) -> Dict[str, Any]:
    """One visit's observations, each moved a few units from where it stands.

    Args:
        vitals: The observations as the record holds them.
        seed: What the move belongs to, so it is the same on every run.

    Returns:
        The observations that changed, by name, empty where none could move.
    """
    moved: Dict[str, Any] = {}
    pressure = re.match(r"\s*(\d{2,3})\s*/\s*(\d{2,3})\s*$", str(vitals.get("BP") or ""))
    if pressure:
        systolic, diastolic = int(pressure.group(1)), int(pressure.group(2))
        now = (_kept(systolic, systolic + _steps(f"{seed}/systolic", A_SYSTOLIC_MOVES_BY),
                     A_SYSTOLIC_STAYS_WITHIN, A_SYSTOLIC_IS_LOW_BELOW, A_SYSTOLIC_IS_HIGH_ABOVE),
               _kept(diastolic, diastolic + _steps(f"{seed}/diastolic", A_DIASTOLIC_MOVES_BY),
                     A_DIASTOLIC_STAYS_WITHIN, None, None))
        if now != (systolic, diastolic) and now[0] > now[1] + 10:
            moved["BP"] = f"{now[0]}/{now[1]}"
    for name, span, inside, low, high in (
            ("PR", A_PULSE_MOVES_BY, A_PULSE_STAYS_WITHIN, A_PULSE_IS_SLOW_BELOW,
             A_PULSE_IS_FAST_ABOVE),
            ("RR", BREATHING_MOVES_BY, BREATHING_STAYS_WITHIN, None, BREATHING_IS_FAST_ABOVE),
            ("oxygen_saturation_pct", SATURATION_MOVES_BY, SATURATION_STAYS_WITHIN,
             SATURATION_IS_LOW_BELOW, None)):
        held = vitals.get(name)
        if not isinstance(held, (int, float)):
            continue
        value = int(held)
        now = _kept(value, value + _steps(f"{seed}/{name}", span), inside, low, high)
        if name == "oxygen_saturation_pct" and value < A_SATURATION_IS_FULL_AT:
            now = min(now, A_SATURATION_IS_FULL_AT)
        if now != value:
            moved[name] = now
    return moved


def the_runs_of_one_reading(encounters: Sequence[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Every run of two or more crises in one record that measure identically.

    Args:
        encounters: The record's visits.

    Returns:
        One list per run, oldest visit first, the first of each being the one that keeps its
        reading.
    """
    held: Dict[Tuple[str, ...], List[Dict[str, Any]]] = defaultdict(list)
    for encounter in encounters:
        if encounter["metadata"].get("severity") not in A_CRISIS_IS_GRADED:
            continue
        vitals = encounter.get("vitals") or {}
        if any(vitals.get(name) is None for name in THE_READING):
            continue
        held[tuple(str(vitals[name]) for name in THE_READING)].append(encounter)
    return [sorted(run, key=lambda entry: entry["metadata"]["event_index"])
            for run in held.values() if len(run) > 1]


def the_note_moved(note: Any, was: Dict[str, Any], now: Dict[str, Any]) -> int:
    """Rewrite every figure a note quotes for an observation that moved, in place.

    Args:
        note: The visit's note.
        was: The observations as they stood, by name.
        now: What they moved to, by name.

    Returns:
        How many passages changed.
    """
    changed = 0
    body = (note or {}).get("note")
    if not isinstance(body, dict):
        return 0
    for field, written in list(body.items()):
        if not isinstance(written, str):
            continue
        settled = written
        for name, instead in now.items():
            pattern = viewer_rules.AN_OBSERVATION_AS_A_NOTE_WRITES_IT.get(name)
            if pattern is None:
                continue
            spelt = str(was.get(name))
            settled = pattern.sub(
                lambda found, spelt=spelt, instead=instead: found.group(0).replace(
                    found.group(1), str(instead)) if _reads_as(found.group(1), spelt)
                else found.group(0), settled)
        if settled != written:
            body[field] = settled
            changed += 1
    return changed


def _reads_as(written: str, held: str) -> bool:
    """Whether a figure in a note is the one the record stores, whatever spacing it is written in."""
    return re.sub(r"\s+", "", written) == re.sub(r"\s+", "", held)


def the_crises_told_apart(mrn: str, encounters: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """Give each of one record's repeated crises its own observations, in place.

    Args:
        mrn: The patient's record number.
        encounters: Their visits, corrected in place.

    Returns:
        How many visits and how many passages changed.
    """
    counted = {"a crisis given observations of its own": 0,
               "a passage of a note moved with them": 0}
    for run in the_runs_of_one_reading(encounters):
        for encounter in run[1:]:
            vitals = encounter.get("vitals") or {}
            was = {name: vitals.get(name) for name in THE_READING}
            now = the_reading_moved(vitals, f"{mrn}/{encounter['metadata']['event_index']}")
            if not now:
                continue
            counted["a passage of a note moved with them"] += the_note_moved(
                encounter.get("note"), was, now)
            vitals.update(now)
            counted["a crisis given observations of its own"] += 1
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Tell one cohort's repeated crises apart."""
    name = EMR_FILES[cohort]
    emr = json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for mrn, encounters in emr.items():
        for field, how_many in the_crises_told_apart(mrn, encounters).items():
            counted[field] = counted.get(field, 0) + how_many
    counted = {field: how_many for field, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(DATA_DIR / name, emr)
    return counted


def main() -> None:
    """Let no two crises measure the same."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in EMR_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
