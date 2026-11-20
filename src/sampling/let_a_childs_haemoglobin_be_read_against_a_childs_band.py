"""Judge a child's haemoglobin against a child's band, and bring the figure no child has down to one.

`let_a_childs_blood_count_be_a_childs` moved 112 children's counts into the range a child of that
age has and left the adult band printed beside them, on the reasoning that a figure inside a child's
range is inside the adult one too. Two things that reasoning did not cover are left in 26 visits.

    A figure above anything a child of that age has              23 visits
        A seven-year-old at 16.0 g/dL, an eight-year-old at 16.0 on three visits, a four-year-old at
        15.8, a nine-year-old at 17.1: each is inside `11.5-16.5` and each is the stock normal an
        adult man's count is pasted in as. The earlier pass took figures from twelve down; these are
        the ones in the ceiling it did not name. Each reading of such a visit above the child's band moves
        into it at one place, a draw the record already placed inside the band standing where it is, the red cells follow it as the arithmetic of a blood count requires, and
        every sentence that quoted it is restated. Where a red cell count or a haematocrit then
        sits outside the adult range printed beside it, the range is the child's published
        interval for the age, as `let_a_childs_blood_count_be_a_childs` did for twenty-two lines.
    A count the adult band calls low and a child's does not         3 visits
        A three-month-old's 10.6, a ten-month-old's 11.2 and an eleven-year-old's 11.5 and 11.7 are
        flagged low by a floor of 11.5 that no infant's reaches. The band moves, the flag follows it.

Every haemoglobin of a visit that holds one of these is judged against the one band, the child's
for the age as this corpus writes it: `10.5-13.5` to six months, `11.0-13.5` to a year,
`11.5-13.5` to five, `11.5-14.5` to twelve. A band quoted beside a figure follows it.

Left alone, and measured: 351 other haemoglobins in 222 visits of children between a month and
twelve that print the adult band and sit inside what a child of that age has. The band is the
corpus's convention for a child's count, the flag agrees with it and nothing contradicts it. A
newborn's count of 15.8 in its first month is a newborn's. A red cell count a hundredth or two
under its printed range, after a haemoglobin moves over an adult-sized cell volume, is flagged low
and is left, as the earlier pass left four.

Usage:
    python src/sampling/let_a_childs_haemoglobin_be_read_against_a_childs_band.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from data.lab_values import outside_range
from sampling.draw_the_blood_count_from_its_parts import (
    a_reproducible_fraction, the_line_restated, the_lines_of, the_red_cells_redrawn)
from sampling.follow_into_the_pilot_extract import follow_into_the_pilot_extract
from sampling.hold_sickle_cell_haemoglobin import PER_LITRE_ABOVE
from sampling.let_a_mans_haemoglobin_be_read_against_a_mans_band import (
    the_figure_of, the_figures_spelled_both_ways, the_haemoglobins_of, the_quoted_band_followed)
from sampling.let_an_adults_result_be_judged_against_an_adults_band import the_age_at
from sampling.redraw_the_shared_panel import _restate_the_timeline, _restate_throughout

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# An adult's band as this corpus prints it, which a child's count is not judged against.
AN_ADULTS_BAND = re.compile(
    r"^\s*(?:11\.5|12|12\.0|13|13\.0|13\.5)\s*[-‑–]\s*(?:15|15\.5|16|16\.5|17|17\.5)"
    r"\s*(?:g/dL)?\s*$")
A_DASH = "[-‑–]"
# Where in the child's band a moved figure lands, from the band's lower limit.
FROM_A_QUARTER_UP = 0.25
UP_TO_THREE_QUARTERS = 0.75


class AChildsBand(NamedTuple):
    """The haemoglobin band the corpus writes for children of one age, and the most any has.

    Attributes:
        from_age: The age in years the band starts at.
        until_age: The age in years it stops before.
        band: The band as it is printed.
        ceiling: The figure above which no child of that age is.
    """

    from_age: float
    until_age: float
    band: str
    ceiling: float


# A newborn in its first month is read against none: its count runs to eighteen and above.
THE_CORPUS_WRITES_FOR_CHILDREN = (
    AChildsBand(1 / 12, 0.5, "10.5-13.5 g/dL", 16.5),
    AChildsBand(0.5, 1.0, "11.0-13.5 g/dL", 14.5),
    AChildsBand(1.0, 5.0, "11.5-13.5 g/dL", 14.5),
    AChildsBand(5.0, 12.0, "11.5-14.5 g/dL", 15.5),
)

# The published intervals for a child's red cells, by the age in years each starts at, which this
# corpus already writes beside a child's count and which a count redrawn from a child's haemoglobin
# is read against.
A_CHILDS_RED_CELL_COUNT = ((0.0, "3.1-4.5 x10^12/L"), (0.5, "3.6-5.2 x10^12/L"),
                           (2.0, "3.7-5.3 x10^12/L"), (6.0, "4.0-5.2 x10^12/L"))
A_CHILDS_HAEMATOCRIT = ((0.0, "33-39 %"), (2.0, "34-40 %"), (6.0, "35-45 %"))

# What was measured, so that a test can hold the corpus to it.
VISITS_WITH_A_FIGURE_NO_CHILD_HAS = 23
VISITS_WITH_A_LOW_FLAG_NO_CHILD_EARNS = 3


def the_band_for(age: float) -> Optional[AChildsBand]:
    """The child's band for an age, or `None` for a newborn or anyone twelve or older.

    Args:
        age: The age in years.

    Returns:
        The band, or `None`.
    """
    return next((one for one in THE_CORPUS_WRITES_FOR_CHILDREN
                 if one.from_age <= age < one.until_age), None)


def _the_band_written_like(band: str, like: str) -> str:
    """A band written with the dash the band it replaces used."""
    dash = next((mark for mark in ("‑", "–") if mark in like), "-")
    return band.replace("-", dash)


def it_has_a_figure_no_child_has(children_band: AChildsBand, visit: Dict[str, Any]) -> bool:
    """Whether a visit holds a haemoglobin above anything a child of this age has.

    Args:
        children_band: The band for the age.
        visit: The visit.

    Returns:
        `True` where it does.
    """
    return any(figure > children_band.ceiling
               for figure in map(the_figure_of, the_haemoglobins_of(visit)) if figure is not None)


def it_is_called_low_by_an_adults_floor(children_band: AChildsBand, visit: Dict[str, Any]) -> bool:
    """Whether a visit holds a count flagged abnormal that a child's band calls normal.

    Args:
        children_band: The band for the age.
        visit: The visit.

    Returns:
        `True` where it does.
    """
    return any(metric.get("is_abnormal") and outside_range(
        metric.get("observed_value"), children_band.band) is False
        for metric in the_haemoglobins_of(visit))


def the_child_in_the_class(patient: Dict[str, Any], visit: Dict[str, Any]) -> Optional[AChildsBand]:
    """The child's band a visit should be read against, or `None` where it is not in the class.

    Args:
        patient: The patient, read for their age.
        visit: The visit.

    Returns:
        The band, where the visit holds a count above any child's, whatever band is printed beside
        it, or prints an adult's band beside a count that only that band calls low.
    """
    band = the_band_for(the_age_at(patient, visit))
    if band is None:
        return None
    if it_has_a_figure_no_child_has(band, visit):
        return band
    on_an_adults = any(AN_ADULTS_BAND.match(str(one.get("reference_range") or ""))
                       for one in the_haemoglobins_of(visit))
    return band if on_an_adults and it_is_called_low_by_an_adults_floor(band, visit) else None


def the_upper_limit_of(band: AChildsBand) -> float:
    """The upper limit of a child's band, as a figure.

    Args:
        band: The band.

    Returns:
        The limit in g/dL.
    """
    return float(band.band.replace(" g/dL", "").split("-")[1])


def _the_target(patient: Dict[str, Any], visit: Dict[str, Any], band: AChildsBand) -> float:
    """Where a visit's figures above the ceiling land inside the child's band, reproducibly."""
    low, high = (float(part) for part in band.band.replace(" g/dL", "").split("-"))
    key = f"{patient.get('mrn_no')}|{(visit.get('metadata') or {}).get('event_index')}"
    share = FROM_A_QUARTER_UP + (UP_TO_THREE_QUARTERS - FROM_A_QUARTER_UP) * a_reproducible_fraction(
        key, "child")
    return low + (high - low) * share


def the_range_a_child_of_this_age_has(age: float, ranges: Tuple[Tuple[float, str], ...]) -> str:
    """The published interval for an age, from a table of the age each one starts at.

    Args:
        age: The age in years.
        ranges: Pairs of the age each interval starts at and the interval.

    Returns:
        The interval for the age.
    """
    return [written for starts, written in ranges if age >= starts][-1]


def _the_derived_range_brought_to_the_child(age: float, line: Any, name: str) -> None:
    """Write the child's range over an adult's beside a red cell line the count now puts outside it."""
    ranges = A_CHILDS_HAEMATOCRIT if name == "haematocrit" else A_CHILDS_RED_CELL_COUNT
    flag = outside_range(line.metric.get("observed_value"), line.metric.get("reference_range"))
    if flag:
        line.metric["reference_range"] = the_range_a_child_of_this_age_has(age, ranges)


def the_figures_moved_into_a_childs_range(patient: Dict[str, Any], visit: Dict[str, Any],
                                          band: AChildsBand) -> int:
    """Bring a visit's haemoglobins above the ceiling down to one a child of this age has.

    The readings the record already placed inside the child's band stand. Every reading above its
    upper limit moves, so that a visit that opens on a figure no child has does not go on to
    report a run of mildly raised ones. The red cells are
    redrawn from the figure each count now holds, and every sentence that quoted a moved figure is
    restated.

    Args:
        patient: The patient.
        visit: The visit, rewritten in place.
        band: The child's band for the age.

    Returns:
        How many haemoglobins moved.
    """
    target, age = _the_target(patient, visit, band), the_age_at(patient, visit)
    restated, moved = [], 0
    for position, panel in enumerate(visit.get("lab_results") or []):
        line = the_lines_of(panel.get("metrics") or []).get("haemoglobin")
        if line is None or line.figure >= PER_LITRE_ABOVE or line.figure <= the_upper_limit_of(band):
            continue
        item = the_line_restated(line, target)
        if item is not None:
            restated.append(item)
            moved += 1
        # The lines cache their figure, so the count is read again before its red cells follow it.
        key = f"{patient.get('mrn_no')}:{(visit.get('metadata') or {}).get('event_index')}:{position}"
        lines = the_lines_of(panel.get("metrics") or [])
        restated += the_red_cells_redrawn(lines, key)
        for name in ("haematocrit", "red cells"):
            if name in lines:
                _the_derived_range_brought_to_the_child(age, lines[name], name)
    restated = the_figures_spelled_both_ways(restated)
    _restate_throughout(visit, restated)
    _restate_the_timeline(patient, visit, restated)
    return moved


def the_band_brought_to_the_child(patient: Dict[str, Any], visit: Dict[str, Any],
                                  band: AChildsBand) -> Dict[str, int]:
    """Judge every haemoglobin of a child's visit against the child's band, in place.

    Args:
        patient: The patient, whose planned entry follows.
        visit: The visit.
        band: The child's band for the age.

    Returns:
        How many results changed band, and how many flags followed.
    """
    was_printed, flags, changed = [], 0, 0
    for metric in the_haemoglobins_of(visit):
        printed = str(metric.get("reference_range") or "")
        if not AN_ADULTS_BAND.match(printed):
            continue
        was_printed.append(printed)
        metric["reference_range"] = _the_band_written_like(band.band, printed)
        changed += 1
        flag = outside_range(metric.get("observed_value"), band.band)
        if flag is not None and flag != metric.get("is_abnormal"):
            metric["is_abnormal"] = flag
            flags += 1
    note = (visit.get("note") or {}).get("note") or {}
    for field, written in list(note.items()):
        if isinstance(written, str):
            settled = written
            for printed in was_printed:
                settled = the_quoted_band_followed(settled, printed, band.band)
            note[field] = settled
    return {"haemoglobins read against a child's band": changed, "flags that followed": flags}


def _the_derived_lines_flagged(visit: Dict[str, Any]) -> None:
    """Settle the flag of every red cell line of a visit against the range printed beside it."""
    for panel in visit.get("lab_results") or []:
        for line in the_lines_of(panel.get("metrics") or []).values():
            flag = outside_range(line.metric.get("observed_value"),
                                 line.metric.get("reference_range"))
            if flag is not None:
                line.metric["is_abnormal"] = flag


def _the_record_settled(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> Dict[str, int]:
    """Settle every child's haemoglobin of one record that is read against an adult's band."""
    totals: Dict[str, int] = {}
    for visit in visits:
        band = the_child_in_the_class(patient, visit)
        if band is None:
            continue
        counted = {}
        if it_has_a_figure_no_child_has(band, visit):
            counted["haemoglobins moved into a child's range"] = \
                the_figures_moved_into_a_childs_range(patient, visit, band)
            counted["visits with a figure no child has"] = 1
        else:
            counted["visits called low by an adult's floor"] = 1
        counted.update(the_band_brought_to_the_child(patient, visit, band))
        _the_derived_lines_flagged(visit)
        for kind, count in counted.items():
            totals[kind] = totals.get(kind, 0) + count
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
    """Settle one cohort."""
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
    """Judge a child's haemoglobin against a child's band."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    report: Dict[str, Any] = {cohort: _cohort(cohort, arguments.dry_run)
                              for cohort in COHORT_FILES}
    report["pilot extract"] = follow_into_the_pilot_extract(the_extract_settled,
                                                            arguments.dry_run)
    print(json.dumps(report, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
