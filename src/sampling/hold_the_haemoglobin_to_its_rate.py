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
import hashlib
import json
import re
import sys
from pathlib import Path
from collections import Counter
from typing import Any, Dict, Iterator, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling import hold_a_reading_to_its_rate as hold
from sampling.what_the_record_denies import reported_in
from sampling.hold_a_reading_to_its_rate import Series
from sampling.hold_sickle_cell_haemoglobin import (
    A_NORMAL_HAEMOGLOBIN_FROM,
    A_PASSAGE_NAMES_THE_HAEMOGLOBIN,
    NOT_THE_CONCENTRATION_IN_PROSE,
)
from sampling.restate_what_quotes_a_figure import (
    Restated,
    the_passages_restated,
    the_planned_entry,
    the_substitutions_in,
)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

A_HAEMOGLOBIN = re.compile(r"^(?:haemoglobin|hemoglobin|hb)\b", re.I)
# A glycated haemoglobin, a haemoglobin fraction and a urine dipstick all have haemoglobin in the
# name, and none of them is the concentration in the blood.
NOT_THE_CONCENTRATION = re.compile(r"a1c|hba1|electrophoresis|fraction|urine|dipstick|free|plasma|"
                                   r"corpuscular|\bmch\b|%", re.I)
A_FIGURE = re.compile(r"^-?\d+(?:\.\d+)?")
A_UNIT_FOLLOWS = re.compile(r"[A-Za-z%/\u00b7\u00b0].*$")
# A haematocrit is the same measurement in another scale, which is why a report prints both. Moving
# the haemoglobin without it leaves the panel contradicting itself.
A_HAEMATOCRIT = re.compile(r"^\s*(?:h(?:a)?ematocrit|hct|pcv|packed cell volume)\b", re.I)
A_CONCENTRATION = re.compile(r"^mean cell h(?:a)?emoglobin concentration|^mchc\b", re.I)
# The rule of three, which is the ratio only on average. Forcing every panel to it exactly makes the
# haemoglobin concentration inside the red cell the same in every patient alive, and leaves eleven
# records sharing a haematocrit of 34.2 because they share a haemoglobin of 11.4. Where the panel
# reports that concentration, it is what sets the ratio; where it does not, the ratio the panel
# already had is kept, and only a ratio outside what a body does is brought inside.
HAEMATOCRIT_PER_HAEMOGLOBIN = 3.0
A_RATIO_A_BODY_REACHES = (2.70, 3.45)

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
# How far inside the bound a clamped reading is allowed to land. Clamping every impossible figure to
# exactly 19.0 puts a spike on the bound and makes blood counts across patients look copied, so each
# lands at its own point just inside, reproducibly from the figure it had.
JUST_INSIDE_THE_BOUND = 0.8

# What the record says when it has already explained a jump, in either direction.
ALREADY_EXPLAINED = re.compile(
    r"transfus|packed (?:red|cell)|whole blood|\bPRBC\b|cross-?match|"
    r"haemorrhage|hemorrhage|bleed|haematemesis|hematemesis|melaena|melena|"
    r"haematochezia|hematochezia|epistaxis|antepartum|postpartum h|ruptured|exsanguin", re.I)


# What a report states a blood haemoglobin in. Eighty-five readings are labelled grams per litre
# while carrying a grams-per-decilitre figure, and 18.3 g/L is a tenth of any haemoglobin a living
# patient has; another three hundred and fifty-seven state no unit at all. Both read as g/dL to
# every pass that only takes the leading figure, so the label is what is wrong, not the number.
AS_A_REPORT_STATES_IT = "g/dL"
A_FIGURE_IN_DECILITRES = (2.5, 25.0)
MISLABELLED = re.compile(r"^\s*g\s*/\s*l\s*$", re.I)


def the_unit_put_right(metric: Dict[str, Any]) -> bool:
    """State one reading in the unit its own figure is in, in place.

    Args:
        metric: The reading, corrected in place.

    Returns:
        Whether the unit was put right.
    """
    written = str(metric.get("observed_value") or "").strip()
    figure = _figure_of(metric)
    if figure is None or not A_FIGURE_IN_DECILITRES[0] <= figure <= A_FIGURE_IN_DECILITRES[1]:
        return False
    stated = A_UNIT_FOLLOWS.search(written)
    if stated and not MISLABELLED.match(stated.group(0)):
        return False
    metric["observed_value"] = f"{figure:g} {AS_A_REPORT_STATES_IT}"
    return True


def _the_figure_written(metric: Dict[str, Any]) -> str:
    """The figure a reading opens with, as the report wrote it."""
    found = A_FIGURE.match(str(metric.get("observed_value") or "").strip())
    return found.group(0) if found else ""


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
    # A visit recording no bleeding is not a visit recording a bleed. Counted as one, a thousand
    # ordinary histories -- "no melaena, no haematemesis, no bleeding" is how every one is taken --
    # licensed every jump in the corpus, and this sweep held nothing at all.
    return reported_in(" ".join((note, ordered, named)), ALREADY_EXPLAINED)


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


def concentrations_in(encounters: List[Dict[str, Any]]) -> Iterator[Dict[str, Any]]:
    """Every blood haemoglobin in a record, whichever panel reported it.

    Args:
        encounters: The patient's whole record.

    Yields:
        One reading at a time.
    """
    return (metric for encounter in encounters
            for panel in encounter.get("lab_results") or []
            for metric in panel.get("metrics") or []
            if is_the_concentration(str(metric.get("name") or "")))


def believable_move(apart_days: float) -> float:
    """How far a haemoglobin may move between two draws this far apart.

    The larger of the two explanations, not their sum. Adding them allowed six and a half grams in a
    month -- a month of marrow at its best plus a whole draw's worth of variation on top -- which is
    how a haemoglobin of 13.4 came to be 19.9 twenty-nine days later with nothing recorded between.
    """
    return max(VARIES_BETWEEN_TWO_DRAWS, MOVES_AT_MOST_PER_WEEK * max(apart_days, 0.0) / DAYS_PER_WEEK)


def _written_as(metric: Dict[str, Any], figure: str) -> None:
    """Put a new figure into a reading, keeping the unit and spacing that followed the old one.

    The figure is replaced by position, not by matching its text. Replacing "39" with "39.0" inside
    "39 %" gives "39.0 %", and doing it again gives "39.0.0 %": a run of this pass over its own
    output appended a decimal place every time, which is how 2,476 haematocrits came to read
    "39.0.0.0.0 %".
    """
    written = str(metric.get("observed_value") or "").strip()
    if A_FIGURE.match(written) is None:
        return
    # The unit is what follows, from its first letter or sign onward. Keeping everything after the
    # figure instead would carry a stray ".0" along as though it were part of the unit, which is
    # what left 212 haematocrits reading "39.0.0 %" after the first repair.
    unit = A_UNIT_FOLLOWS.search(written)
    metric["observed_value"] = f"{figure} {unit.group(0).strip()}".strip() if unit else figure


def _rewritten(metric: Dict[str, Any], figure: float) -> None:
    """Put a new figure into a reading, written as a report writes this measurement."""
    _written_as(metric, f"{figure:g}")


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]],
            tally: Counter) -> List[Tuple[float, float]]:
    """Bring one record's haemoglobins within reach of each other, in place.

    Args:
        patient: The patient, read so the written note can be restated with the figures.
        encounters: The patient's whole record.
        tally: Counter of what else was corrected alongside, updated in place.

    Returns:
        One (was, now) for each reading moved.
    """
    readings, explained = readings_of(encounters)
    series = Series(readings, believable_move, A_REPORTABLE_HAEMOGLOBIN,
                    lambda metric: round(_figure_of(metric) or 0.0, 1),
                    lambda at: explained[at] if 0 <= at < len(explained) else False)
    # Captured before anything moves: once the haemoglobin has been rewritten, the ratio a panel
    # shows is the new haemoglobin against the old haematocrit, which is not a ratio at all.
    ratios = {id(panel): _the_ratio_shown_by(panel) for encounter in encounters
              for panel in encounter.get("lab_results") or []}
    held = {id(metric): _figure_of(metric) for metric in concentrations_in(encounters)}
    moved = hold.settled(series, _rewritten)
    _spread_off_the_bounds(readings)
    for _, metric in readings:
        # Written afresh whether the figure moved or not, so a value another pass left malformed is
        # put back into the shape a report writes.
        _rewritten(metric, _figure_of(metric) or 0.0)
    # The haematocrit follows the haemoglobin whether this pass moved one or another pass did: the
    # two are one measurement in different scales, and any pass that touches either breaks the pair.
    for encounter in encounters:
        _the_panel_restated(patient, encounter, ratios)
        tally["passages restated to the reading now reported"] += _the_haemoglobin_restated(
            patient, encounter, held)
    return moved


def _spread_off_the_bounds(readings: List[Tuple[float, Dict[str, Any]]]) -> None:
    """Move any reading sitting exactly on a bound to its own point just inside it.

    Args:
        readings: The readings, whose figures are rewritten in place.
    """
    low, high = A_REPORTABLE_HAEMOGLOBIN
    for _, metric in readings:
        figure = _figure_of(metric)
        if figure is None or figure not in (low, high):
            continue
        inside = _a_reproducible_fraction(str(metric.get("name") or "") + str(figure)) * JUST_INSIDE_THE_BOUND
        _rewritten(metric, round(figure + inside if figure == low else figure - inside, 1))


def _a_reproducible_fraction(key: str) -> float:
    """A number between nought and one, the same every time for the same key."""
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]
    return int(digest, 16) / 0xFFFFFFFF


def _the_panel_restated(patient: Dict[str, Any], encounter: Dict[str, Any],
                        ratios: Dict[int, Optional[float]]) -> None:
    """Bring each panel's haematocrit to its haemoglobin, and the written note to both."""
    from sampling.redraw_the_shared_panel import Restated, _figure_and_unit, _restate_the_timeline, _restate_throughout

    restated = []
    for panel in encounter.get("lab_results") or []:
        metrics = panel.get("metrics") or []
        haemoglobin = next((_figure_of(item) for item in metrics
                            if is_the_concentration(str(item.get("name") or ""))
                            and _figure_of(item) is not None), None)
        if haemoglobin is None or haemoglobin <= 0:
            continue
        ratio = ratios.get(id(panel)) or HAEMATOCRIT_PER_HAEMOGLOBIN
        for metric in metrics:
            if not A_HAEMATOCRIT.match(str(metric.get("name") or "")):
                continue
            figure, unit = _figure_and_unit(str(metric.get("observed_value") or ""))
            if figure is None:
                continue
            now = f"{haemoglobin * ratio:.1f}"
            _written_as(metric, now)
            restated.append(Restated(("haematocrit", "hematocrit", "hct", "packed cell volume", "pcv"),
                                     unit, figure, now))
    if restated:
        _restate_throughout(encounter, restated)
        _restate_the_timeline(patient, encounter, restated)


def _the_haemoglobin_restated(patient: Dict[str, Any], encounter: Dict[str, Any],
                              held: Dict[int, Optional[float]]) -> int:
    """Bring every passage quoting one visit's haemoglobin to the figure its report now holds.

    The haematocrit beside it is carried through by the panel restatement, which knows a quotation
    by the measurement named in front of it. A haemoglobin is recognised the same way and never by
    its unit: twelve measurements in this corpus are written in grams per decilitre, the mean cell
    haemoglobin concentration and a glucose among them, so a figure is this reading only where the
    passage says it is.

    Args:
        patient: The patient, whose planned timeline quotes the reports.
        encounter: The visit, read for what its reports now hold.
        held: What each reading held before it moved, by the identity of the reading.

    Returns:
        How many passages were restated.
    """
    moved = []
    for metric in concentrations_in([encounter]):
        was = held.get(id(metric))
        if was is not None:
            moved.append(Restated(A_PASSAGE_NAMES_THE_HAEMOGLOBIN, was,
                                  _the_figure_written(metric),
                                  NOT_THE_CONCENTRATION_IN_PROSE, A_NORMAL_HAEMOGLOBIN_FROM))
    settled, _ = the_substitutions_in(moved)
    if not settled:
        return 0
    restated = the_passages_restated(encounter.get("note") or {}, settled)
    planned = the_planned_entry(patient, (encounter.get("metadata") or {}).get("event_index"))
    if planned is not None:
        restated += the_passages_restated(planned, settled)
    return restated


def _the_ratio_shown_by(panel: Dict[str, Any]) -> Optional[float]:
    """How many points of haematocrit this panel puts on each gram of haemoglobin.

    The panel's own mean cell haemoglobin concentration answers where it reports one, because that
    is what the ratio is. Failing that the ratio the panel already shows is kept, and only a ratio
    no body reaches is brought inside what one does.

    Args:
        panel: One report, read as it stands before anything is rewritten.

    Returns:
        The ratio, or `None` where the panel shows no haemoglobin to take one against.
    """
    metrics = panel.get("metrics") or []
    found = lambda pattern: next((_figure_of(item) for item in metrics
                                  if pattern(str(item.get("name") or ""))
                                  and _figure_of(item) is not None), None)
    concentration = found(lambda name: bool(A_CONCENTRATION.match(name)))
    if concentration:
        return 100.0 / concentration
    haemoglobin = found(is_the_concentration)
    haematocrit = found(lambda name: bool(A_HAEMATOCRIT.match(name)))
    if not haemoglobin or haematocrit is None:
        return None
    low, high = A_RATIO_A_BODY_REACHES
    return min(high, max(low, haematocrit / haemoglobin))


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's haemoglobins."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    for patient in patients:
        encounters = emr.get(patient["mrn_no"]) or []
        # Before anything is compared: a figure read without its unit is compared against a scale
        # it was never in, and the rate this pass holds readings to is a rate in g/dL a week.
        tally["units put right"] += sum(the_unit_put_right(metric)
                                        for metric in concentrations_in(encounters))
        moved = settled(patient, encounters, tally)
        tally["readings held"] += len(moved)
        tally["patients"] += bool(moved)
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patients_file, patients)
    return {name: count for name, count in tally.items() if count}


def main() -> None:
    """Hold every haemoglobin to the rate a marrow can change it at."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
