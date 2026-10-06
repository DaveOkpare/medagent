"""
Holds a haemoglobin to the rate a marrow can change it at.

Ninety records swing a haemoglobin by six grams per decilitre or more inside a month with nothing to
explain it: one reports 7.2 and 14.6 on the same day, another climbs from 4.4 to 13.8 in thirty.
A marrow replaces about a gram a week when iron, folate and erythropoietin are all there, so an
unaided rise of nine grams takes a season rather than a month.

Two things do explain a jump, and both leave a mark. A transfusion raises a haemoglobin by about a
gram per unit within the hour; a haemorrhage drops it as fast as it bleeds. A visit recording either
is left exactly as it is, in both directions, because the record has already said what happened.
Every other reading is brought within reach of its neighbours.

Usage:
    python src/sampling/hold_the_haemoglobin_to_its_rate.py [--dry-run]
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
from sampling import hold_a_reading_to_its_rate as hold
from sampling.hold_a_reading_to_its_rate import Series

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

A_HAEMOGLOBIN = re.compile(r"^(?:haemoglobin|hemoglobin|hb)\b", re.I)
# A glycated haemoglobin, a haemoglobin fraction and a urine dipstick all have haemoglobin in the
# name, and none of them is the concentration in the blood.
NOT_THE_CONCENTRATION = re.compile(r"a1c|hba1|electrophoresis|fraction|urine|dipstick|free|plasma|"
                                   r"corpuscular|\bmch\b|%", re.I)
A_FIGURE = re.compile(r"^-?\d+(?:\.\d+)?")
# A haematocrit is the same measurement in another scale: the rule of three, which is why a report
# prints both. Moving the haemoglobin without it leaves the panel contradicting itself.
A_HAEMATOCRIT = re.compile(r"^\s*(?:h(?:a)?ematocrit|hct|pcv|packed cell volume)\b", re.I)
HAEMATOCRIT_PER_HAEMOGLOBIN = 3.0

# What a marrow does unaided: about a gram per decilitre a week, already the optimistic figure for a
# patient whose iron and folate have both been replaced.
MOVES_AT_MOST_PER_WEEK = 1.0
DAYS_PER_WEEK = 7.0
# How far two draws may differ for reasons that are not the marrow at all: the fluid the patient was
# given between them, which concentration and dilution move by about this much, plus the laboratory's
# own variation. Below this nothing is wrong, however close together the draws are.
VARIES_BETWEEN_TWO_DRAWS = 2.5
# What a laboratory reports at all: below the first figure the patient has exsanguinated, above the
# second it is a polycythaemia nobody in this corpus has.
A_REPORTABLE_HAEMOGLOBIN = (2.5, 19.0)

# What the record says when it has already explained a jump, in either direction.
ALREADY_EXPLAINED = re.compile(
    r"transfus|packed (?:red|cell)|whole blood|\bPRBC\b|cross-?match|"
    r"haemorrhage|hemorrhage|bleed|haematemesis|hematemesis|melaena|melena|"
    r"haematochezia|hematochezia|epistaxis|antepartum|postpartum h|ruptured|exsanguin", re.I)


def _figure_of(metric: Dict[str, Any]) -> Optional[float]:
    """The number a result was reported as."""
    found = A_FIGURE.match(str(metric.get("observed_value") or "").strip())
    return float(found.group(0)) if found else None


def is_the_concentration(name: str) -> bool:
    """Whether a result named for haemoglobin is the concentration in the blood."""
    return bool(A_HAEMOGLOBIN.match(name)) and not NOT_THE_CONCENTRATION.search(name)


def says_what_happened(encounter: Dict[str, Any]) -> bool:
    """Whether this visit records a transfusion or a bleed, either of which explains any move.

    Args:
        encounter: The visit, read for its note, its orders and its diagnoses.

    Returns:
        Whether the record has already accounted for a jump at this visit.
    """
    note = " ".join(str(value) for value in ((encounter.get("note") or {}).get("note") or {}).values()
                    if isinstance(value, str))
    ordered = " ; ".join(str(order.get("drug_name") or "") for order in encounter.get("medications") or [])
    named = " | ".join(item.get("name") or ""
                       for item in (encounter.get("metadata") or {}).get("diagnoses") or [])
    return bool(ALREADY_EXPLAINED.search(" ".join((note, ordered, named))))


def readings_of(encounters: List[Dict[str, Any]]) -> Tuple[List[Tuple[float, Dict[str, Any]]], List[bool]]:
    """Every blood haemoglobin in one record, oldest first, and what each visit explains.

    Args:
        encounters: The patient's whole record.

    Returns:
        (the readings as (days ago, metric), one flag per reading saying the visit explains a jump).
    """
    found = []
    for encounter in encounters:
        days = parse_date_offset_days_ago(str((encounter.get("metadata") or {}).get("date_offset") or ""))
        if days is None:
            continue
        explained = says_what_happened(encounter)
        for panel in encounter.get("lab_results") or []:
            for metric in panel.get("metrics") or []:
                if is_the_concentration(str(metric.get("name") or "")) and _figure_of(metric) is not None:
                    found.append(((days, metric), explained))
    found.sort(key=lambda item: -item[0][0])
    return [reading for reading, _ in found], [explained for _, explained in found]


def believable_move(apart_days: float) -> float:
    """How far a haemoglobin may move between two draws this far apart."""
    return VARIES_BETWEEN_TWO_DRAWS + MOVES_AT_MOST_PER_WEEK * max(apart_days, 0.0) / DAYS_PER_WEEK


def _rewritten(metric: Dict[str, Any], figure: float) -> None:
    """Put a new figure into a reading, keeping whatever text surrounded the old one."""
    was = _figure_of(metric)
    if was is None:
        return
    written = str(metric.get("observed_value") or "")
    metric["observed_value"] = written.replace(f"{was:g}", f"{figure:g}", 1)


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> List[Tuple[float, float]]:
    """Bring one record's haemoglobins within reach of each other, in place.

    Args:
        patient: The patient, read so the written note can be restated with the figures.
        encounters: The patient's whole record.

    Returns:
        One (was, now) for each reading moved.
    """
    readings, explained = readings_of(encounters)
    series = Series(readings, believable_move, A_REPORTABLE_HAEMOGLOBIN,
                    lambda metric: round(_figure_of(metric) or 0.0, 1),
                    lambda at: explained[at] if 0 <= at < len(explained) else False)
    moved = hold.settled(series, _rewritten)
    if moved:
        for encounter in encounters:
            _the_panel_restated(patient, encounter)
    return moved


def _the_panel_restated(patient: Dict[str, Any], encounter: Dict[str, Any]) -> None:
    """Bring each panel's haematocrit to its haemoglobin, and the written note to both."""
    from sampling.redraw_the_shared_panel import Restated, _figure_and_unit, _restate_the_timeline, _restate_throughout

    restated = []
    for panel in encounter.get("lab_results") or []:
        metrics = panel.get("metrics") or []
        haemoglobin = next((_figure_of(item) for item in metrics
                            if is_the_concentration(str(item.get("name") or ""))
                            and _figure_of(item) is not None), None)
        if haemoglobin is None:
            continue
        for metric in metrics:
            if not A_HAEMATOCRIT.match(str(metric.get("name") or "")):
                continue
            written = str(metric.get("observed_value") or "")
            figure, unit = _figure_and_unit(written)
            was = _figure_of(metric)
            if figure is None or was is None:
                continue
            now = f"{haemoglobin * HAEMATOCRIT_PER_HAEMOGLOBIN:.1f}"
            # The figure is replaced where it stands, so whatever spacing and unit the report used
            # around it survives.
            metric["observed_value"] = written.replace(f"{was:g}", now, 1)
            restated.append(Restated(("haematocrit", "hematocrit", "hct", "packed cell volume", "pcv"),
                                     unit, figure, now))
    if restated:
        _restate_throughout(encounter, restated)
        _restate_the_timeline(patient, encounter, restated)


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's haemoglobins."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    readings = people = 0
    for patient in patients:
        moved = settled(patient, emr.get(patient["mrn_no"]) or [])
        readings += len(moved)
        people += bool(moved)
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patients_file, patients)
    return {"readings held": readings, "patients": people}


def main() -> None:
    """Hold every haemoglobin to the rate a marrow can change it at."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
