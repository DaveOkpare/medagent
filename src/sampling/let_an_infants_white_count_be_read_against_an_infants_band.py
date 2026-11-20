"""Judge an infant's white cell count against an infant's band.

Nineteen white cell counts of eleven to fifteen in infants under a year are flagged raised, because
the band printed beside them is `4.0-11.0 x10^9/L`, an adult's. A one-day-old at 14.4, a
five-week-old at 13.5, a three-month-old at 12.7 and a ten-month-old at 13.2 all sit inside what a
baby's blood count runs at, and the repository's own child band for the analyte is
`5.0-15.0 x10^9/L` (`screening_bloods.CHILD_BANDS`), written for children under five in 38 panels as
`5-15` or `5.0-15.0`.

The band is what moves. The figures are the panel and the narrative both quote them -- "white cell
count fell from 21.4 to 10.5", "WBC 8.1" -- and a figure inside an infant's range makes the claim
the flag now makes. Every infant white count of a visit that holds one of the nineteen is moved to
the same band, so that one visit does not print two, and the flags follow it. Three results are
read low by an infant's floor of five where an adult's floor of four read them normal (4.2 to 4.7),
and each says so honestly: a count under five in an infant is a finding, and no sentence beside
them calls it normal.

One count is the exception. PT000225's admission note at ten weeks says "white cell count is
elevated, supporting bacterial infection" and codes a leukocytosis on a count of 14.1, which an
adult's band calls raised and an infant's does not. The note makes the claim twice and the panel
once, so the figure moves to the raised count the note describes, 16.2, and the highlight that
quotes it moves with it.

Left alone: a count above the infant's ceiling that an adult's band also calls raised (21.4, 22.6,
24.1) is a leukocytosis in an infant too, and the neonatal band `9-30` some panels print is
already an infant's.

Usage:
    python src/sampling/let_an_infants_white_count_be_read_against_an_infants_band.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from data.lab_values import outside_range, reading, the_scale_of
from sampling.follow_into_the_pilot_extract import follow_into_the_pilot_extract
from sampling.let_an_adults_result_be_judged_against_an_adults_band import (
    every_metric_of, the_age_at)
from sampling.restate_what_quotes_a_figure import (
    Restated, the_passages_restated, the_planned_entry)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# The count of white cells in the blood, as the corpus names it. A urine count per field and a
# leucocyte esterase carry the word and are not this measurement.
WHITE_CELL_COUNT = re.compile(
    r"^(?:white (?:blood )?cell count|wbc|wcc|white cells?|white blood cells?)"
    r"(?:\s*\(x?10\^9/L\))?$", re.I)
AN_ADULTS_WHITE_BAND = re.compile(
    r"^\s*4(?:\.0)?\s*[-‐-—]\s*1[01](?:\.0)?\s*x\s*10\s*\^?\s*(?:9|⁹)\s*/L\s*$")
# The exponent a blood count is written on. A cerebrospinal or urine count per field or per
# microlitre carries the same name and is another measurement.
BILLIONS_PER_LITRE = "9"
# The band the repository writes for a child's white cell count, in the spelling most panels use.
AN_INFANTS_WHITE_BAND = "5-15 x10^9/L"
# Below this a patient is an infant.
AN_INFANT_IS_UNDER_YEARS = 1.0
# How a note names a white count, for restating a figure written in words.
A_PASSAGE_NAMES_THE_WHITE_COUNT = r"(?:white (?:blood )?cell count|white cells?|WBC|WCC)"


class AsTheFigureIsRaised(NamedTuple):
    """A count the note itself calls raised, and the raised count it should hold."""

    mrn: str
    index: int
    was: float
    now: float


AS_THE_FIGURE_IS_RAISED = (AsTheFigureIsRaised("PT000225", 5, 14.1, 16.2),)

# What was measured, so that a test can hold the corpus to it.
COUNTS_AN_ADULTS_BAND_CALLED_RAISED = 19
VISITS_THEY_SIT_IN = 15
COUNTS_AN_INFANTS_FLOOR_READS_LOW = 3
COUNTS_ON_THOSE_VISITS = 61


def the_white_counts_of(visit: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every count of white cells in the blood a visit reports, in place.

    Args:
        visit: The visit.

    Returns:
        The metrics, as the visit holds them.
    """
    return [metric for metric in every_metric_of(visit)
            if WHITE_CELL_COUNT.match(str(metric.get("name") or "").strip())
            and the_scale_of(str(metric.get("observed_value") or "")) == BILLIONS_PER_LITRE]


def _is_printed_for_an_infant(metric: Dict[str, Any]) -> bool:
    """Whether a count already carries the band this pass writes."""
    return metric.get("reference_range") == AN_INFANTS_WHITE_BAND


def _calls_a_normal_count_raised(metric: Dict[str, Any]) -> bool:
    """Whether the band printed beside a count calls it raised and an infant's band would not."""
    if not AN_ADULTS_WHITE_BAND.match(str(metric.get("reference_range") or "")):
        return False
    written = metric.get("observed_value")
    return bool(metric.get("is_abnormal")) and outside_range(written, AN_INFANTS_WHITE_BAND) is False


def it_reads_an_infants_count_as_an_adults(patient: Dict[str, Any], visit: Dict[str, Any]) -> bool:
    """Whether an infant's visit prints an adult's band beside a count an infant's band explains.

    That is a count an adult's band calls raised and an infant's does not, or a count printed
    against an adult's band in a visit whose other counts already carry the infant's.

    Args:
        patient: The patient, read for their age.
        visit: The visit.

    Returns:
        `True` where it does.
    """
    if the_age_at(patient, visit) >= AN_INFANT_IS_UNDER_YEARS:
        return False
    counts = the_white_counts_of(visit)
    on_an_adults = [metric for metric in counts
                    if AN_ADULTS_WHITE_BAND.match(str(metric.get("reference_range") or ""))]
    return bool(on_an_adults) and (any(_calls_a_normal_count_raised(metric) for metric in counts)
                                   or any(_is_printed_for_an_infant(metric) for metric in counts))


def the_band_brought_to_the_infant(patient: Dict[str, Any], visit: Dict[str, Any]) -> Dict[str, int]:
    """Read every white count of one infant's visit against an infant's band, in place.

    Args:
        patient: The patient.
        visit: The visit, whose counts are rewritten.

    Returns:
        How many counts changed band, and how many of those changed their flag.
    """
    counted = {"counts moved to the infant's band": 0, "flags that followed": 0,
               "counts called raised that are not": 0}
    if not it_reads_an_infants_count_as_an_adults(patient, visit):
        return counted
    for metric in the_white_counts_of(visit):
        if not AN_ADULTS_WHITE_BAND.match(str(metric.get("reference_range") or "")):
            continue
        was_raised = _calls_a_normal_count_raised(metric)
        metric["reference_range"] = AN_INFANTS_WHITE_BAND
        counted["counts moved to the infant's band"] += 1
        flag = outside_range(metric.get("observed_value"), AN_INFANTS_WHITE_BAND)
        if flag is not None and flag != metric.get("is_abnormal"):
            metric["is_abnormal"] = flag
            counted["flags that followed"] += 1
        counted["counts called raised that are not"] += was_raised
    return counted


def the_figure_raised(patient: Dict[str, Any], visit: Dict[str, Any],
                      row: AsTheFigureIsRaised) -> bool:
    """Raise one count to what its own note describes, and restate what quotes it, in place.

    Args:
        patient: The patient, whose planned timeline quotes the count.
        visit: The visit, whose note quotes it.
        row: The count and the figure it should hold.

    Returns:
        Whether a count moved, which is `False` once it already reads the new figure.
    """
    for metric in the_white_counts_of(visit):
        if reading(metric.get("observed_value")) != row.was:
            continue
        unit = re.sub(r"^\s*-?\d[\d,]*(?:\.\d+)?", "", str(metric["observed_value"]))
        metric["observed_value"] = f"{row.now}{unit}"
        metric["is_abnormal"] = bool(outside_range(metric["observed_value"],
                                                   metric.get("reference_range")))
        moved = Restated(A_PASSAGE_NAMES_THE_WHITE_COUNT, row.was, str(row.now))
        planned = the_planned_entry(patient, visit["metadata"].get("event_index"))
        for holder in (visit.get("note"), planned):
            the_passages_restated(holder, [moved])
        return True
    return False


def _the_record_settled(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> Dict[str, int]:
    """Settle one record's infant white counts, in place."""
    totals: Dict[str, int] = {}
    for visit in visits:
        index = (visit.get("metadata") or {}).get("event_index")
        counted = the_band_brought_to_the_infant(patient, visit)
        raised = sum(the_figure_raised(patient, visit, row) for row in AS_THE_FIGURE_IS_RAISED
                     if row.mrn == patient["mrn_no"] and row.index == index)
        counted["counts raised to the figure their note describes"] = raised
        for kind, count in counted.items():
            totals[kind] = totals.get(kind, 0) + count
        totals["visits"] = totals.get("visits", 0) + bool(counted["counts moved to the infant's band"])
    return totals


def the_extract_settled(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> int:
    """Settle one record of the pilot extract, which holds only the visits a session cites.

    Args:
        patient: The extract's copy of the patient.
        visits: The visits it holds.

    Returns:
        How many things changed.
    """
    return sum(_the_record_settled(patient, visits).values())


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's infant white counts."""
    patients_file, chart_file = COHORT_FILES[cohort]
    patients = read(DATA_DIR / patients_file)
    charts = read(DATA_DIR / chart_file)
    totals: Dict[str, int] = {}
    for patient in patients:
        for kind, count in _the_record_settled(patient, charts.get(patient["mrn_no"]) or []).items():
            totals[kind] = totals.get(kind, 0) + count
    if not dry_run:
        write(DATA_DIR / chart_file, charts)
        write(DATA_DIR / patients_file, patients)
    return totals


def main() -> None:
    """Judge an infant's white cell count against an infant's band."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    report: Dict[str, Any] = {cohort: _cohort(cohort, arguments.dry_run)
                              for cohort in COHORT_FILES}
    report["pilot extract"] = follow_into_the_pilot_extract(the_extract_settled,
                                                            arguments.dry_run)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
