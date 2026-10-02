"""
Gives a bleed and a sepsis the blood count the diagnosis demands.

Sixty-odd admissions code a diagnosis that is defined by a deranged blood count and then report a
normal one. A bleeding peptic ulcer or an incomplete miscarriage with haemorrhage presents with a
haemoglobin of 12.4 g/dL; a sepsis presents with a white count of 8.9. Both figures are the corpus's
stock full blood count, the same numbers in hundreds of records, pasted into admissions that cannot
hold them. The diagnosis is the assertion and the count contradicts it.

Only the presenting draw is wrong. Where these admissions report a series, the later days already
fall the way treatment makes them fall -- a white count of 8.9 coming down to 7.2 over five days is
recovery, and recovery is right. What is wrong is where the series starts. So the presenting reading
is redrawn where the diagnosis puts it, reproducibly from the record number, and the rest of the
visit is scaled by the same multiplier so the admission keeps the shape it had.

A bleed inside the skull is left alone: the cranium is a closed space, and somebody can bleed into it
to the point of death with an untouched haemoglobin. A diagnosis coded `without haemorrhage` is not a
bleed and is left alone too. The haematocrit beside a redrawn haemoglobin is derived from it rather
than left to contradict it.

Nothing about the diagnosis moves. The record says a bleed, or a sepsis, and the numbers now agree.

Usage:
    python src/sampling/match_the_count_to_the_diagnosis.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.corpus_files import write
from sampling.hold_sickle_cell_haemoglobin import (
    HAEMOGLOBIN,
    LEADING_NUMBER,
    _as_written,
    _follow_with_the_haematocrit,
    _in_grams_per_decilitre,
    _value_of,
    _within_the_band,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

WHITE_CELL_COUNT = re.compile(
    r"^(?:wbc|white (?:blood )?cells?(?: count)?|total wbc|leu[ck]ocyte count)$", re.I)
# A diagnosis that is itself a bleed, as opposed to a note that merely mentions bleeding.
A_BLEED = re.compile(r"h(?:a)?emorrhage|bleeding (?:peptic )?ulcer|variceal bleed"
                     r"|gastrointestinal bleed|h(?:a)?ematemesis|melaena", re.I)
# ICD-10 codes peptic ulcer both ways, and the negated form is the commoner one.
EXPLICITLY_NOT_BLEEDING = re.compile(r"without h(?:a)?emorrhage", re.I)
# The cranium is a closed space: a bleed into it kills without touching the haemoglobin.
INSIDE_THE_SKULL = re.compile(r"intracranial|subarachnoid|intracerebral|subdural|extradural"
                              r"|h(?:a)?emorrhagic stroke", re.I)
SEPSIS = re.compile(r"septic shock|severe sepsis|\bsepsis\b|septic(?:aemia|emia)", re.I)

# Where a bleed big enough to bring somebody in leaves the haemoglobin, in g/dL.
AFTER_A_BLEED = (6.0, 9.5)
# A presenting haemoglobin at or above this is normal, so it contradicts the bleed.
NORMAL_HAEMOGLOBIN_FROM = 11.0
# Where a sepsis puts the white count, in x10^9/L.
IN_SEPSIS = (12.0, 22.0)
# The normal white count. A sepsis presenting inside this band contradicts itself; one presenting
# below it is leucopenic, which severe sepsis genuinely causes, so it is left alone.
NORMAL_WHITE_COUNT = (4.0, 11.0)
# A white count written per microlitre is a thousand times the figure reported per litre.
PER_MICROLITRE_ABOVE = 200.0
# The draw a patient arrives with. The corpus writes a single-draw visit with no day at all.
ON_ARRIVAL = (None, 1)


def coded_diagnoses(event: Dict[str, Any]) -> List[str]:
    """Every diagnosis this visit codes, which are assertions rather than prose.

    Args:
        event: One encounter.

    Returns:
        The diagnosis names, in the order the record holds them.
    """
    return [str(diagnosis.get("name") or "")
            for diagnosis in event["metadata"].get("diagnoses") or []]


def says_a_bleed(diagnoses: List[str]) -> bool:
    """Whether any one diagnosis asserts a bleed outside the skull."""
    return any(A_BLEED.search(diagnosis) and not EXPLICITLY_NOT_BLEEDING.search(diagnosis)
               and not INSIDE_THE_SKULL.search(diagnosis) for diagnosis in diagnoses)


def says_sepsis(diagnoses: List[str]) -> bool:
    """Whether any one diagnosis asserts a sepsis."""
    return any(SEPSIS.search(diagnosis) for diagnosis in diagnoses)


def _per_litre(value: float) -> float:
    """One white count in cells x10^9/L, whichever unit the report wrote it in."""
    return value / 1000.0 if value > PER_MICROLITRE_ABOVE else value


def _white_count_as_written(metric: Dict[str, Any], value: float) -> str:
    """One white count written back in the unit and shape the report used."""
    written = str(metric.get("observed_value") or "")
    unit = LEADING_NUMBER.sub("", written, count=1).strip()
    if (_value_of(metric) or 0.0) > PER_MICROLITRE_ABOVE:
        return f"{round(value * 1000):,} {unit}".strip()
    return f"{value:.1f} {unit}".strip()


def _readings_in(event: Dict[str, Any], named: re.Pattern) -> List[Tuple[Optional[int], Dict[str, Any]]]:
    """Every reading of one measure the visit reports, each with the day it was drawn.

    Args:
        event: One encounter.
        named: The pattern a metric's name must match.

    Returns:
        Pairs of day and metric, in the order the record holds them.
    """
    return [(panel.get("day"), metric)
            for panel in event.get("lab_results") or []
            for metric in panel.get("metrics") or []
            if named.match(str(metric.get("name") or "").strip()) and _value_of(metric) is not None]


def _settled_at(key: str, band: Tuple[float, float]) -> float:
    """Where in a band this visit's presenting reading is redrawn."""
    low, high = band
    return low + (high - low) * _within_the_band(key)


def _key_for(patient: Dict[str, Any], event: Dict[str, Any]) -> str:
    """The seed a visit's redraw is reproducible from."""
    return f"{patient.get('mrn_no')}|{event['metadata'].get('event_index')}"


def bled(patient: Dict[str, Any], events: List[Dict[str, Any]]) -> int:
    """Drop the presenting haemoglobin of every coded bleed that reports a normal one, in place.

    Args:
        patient: The patient, read for the record number the redraw is seeded from.
        events: The patient's encounters, corrected in place.

    Returns:
        How many readings were redrawn.
    """
    redrawn = 0
    for event in events:
        if not says_a_bleed(coded_diagnoses(event)):
            continue
        readings = _readings_in(event, HAEMOGLOBIN)
        arrival = next((metric for day, metric in readings if day in ON_ARRIVAL), None)
        if arrival is None:
            continue
        opening = _in_grams_per_decilitre(_value_of(arrival))
        if opening < NORMAL_HAEMOGLOBIN_FROM:
            continue
        scale = _settled_at(_key_for(patient, event), AFTER_A_BLEED) / opening
        for _, metric in readings:
            metric["observed_value"] = _as_written(
                metric, _in_grams_per_decilitre(_value_of(metric)) * scale)
            metric["is_abnormal"] = True
            redrawn += 1
        for panel in event.get("lab_results") or []:
            _follow_with_the_haematocrit(panel)
    return redrawn


def septic(patient: Dict[str, Any], events: List[Dict[str, Any]]) -> int:
    """Raise the presenting white count of every coded sepsis that reports a normal one, in place.

    Args:
        patient: The patient, read for the record number the redraw is seeded from.
        events: The patient's encounters, corrected in place.

    Returns:
        How many readings were redrawn.
    """
    normal_from, normal_to = NORMAL_WHITE_COUNT
    redrawn = 0
    for event in events:
        if not says_sepsis(coded_diagnoses(event)):
            continue
        readings = _readings_in(event, WHITE_CELL_COUNT)
        arrival = next((metric for day, metric in readings if day in ON_ARRIVAL), None)
        if arrival is None:
            continue
        opening = _per_litre(_value_of(arrival))
        if not normal_from < opening <= normal_to:
            continue
        scale = _settled_at(_key_for(patient, event), IN_SEPSIS) / opening
        for _, metric in readings:
            metric["observed_value"] = _white_count_as_written(
                metric, _per_litre(_value_of(metric)) * scale)
            metric["is_abnormal"] = True
            redrawn += 1
    return redrawn


def match_cohort(cohort: str, dry_run: bool) -> Counter:
    """Redraw every presenting count that contradicts its own diagnosis in one cohort.

    Args:
        cohort: `train` or `eval`.
        dry_run: When set, report without writing.

    Returns:
        Counts of readings redrawn, by patient.
    """
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    for patient in patients:
        events = emr.get(patient["mrn_no"]) or []
        redrawn = bled(patient, events) + septic(patient, events)
        if redrawn:
            tally[patient["mrn_no"]] = redrawn
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
    return tally


def main() -> None:
    """Gives a bleed and a sepsis the blood count the diagnosis demands."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = match_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} readings redrawn across {len(tally)} patients")
        for mrn, count in sorted(tally.items()):
            print(f"  {mrn}  {count}")


if __name__ == "__main__":
    main()
