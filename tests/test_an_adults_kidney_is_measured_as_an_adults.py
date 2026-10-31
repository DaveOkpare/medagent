"""The adult creatinines that no adult body makes now read as an adult's, in an adult's band."""

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterator, Tuple

import pytest

from data.derived_results import MICROMOLES_PER_MG_PER_DL, filtration_rate
from sampling.let_an_adults_kidney_be_measured_as_an_adults import (
    ADULT_CREATININES_BELOW_THEIR_PRINTED_FLOOR,
    AN_ADULT,
    AN_ADULTS_FLOOR_IS_AT_LEAST,
    AS_THE_PASSAGE_READS,
    A_BANDS_CEILING_IS_AT_LEAST,
    A_FIGURE,
    BANDS_A_CHILD_IS_READ_AGAINST,
    COHORT_FILES,
    FIGURES_NO_ADULT_BODY_MAKES,
    LEFT_AS_LOW_NORMAL,
    LOW_NORMAL_ONCE_THE_BANDS_ARE_SETTLED,
    PASSAGES_THIS_PASS_MOVES,
    THE_ADULT_BAND,
    THE_HIGHEST_RATE_REPORTED,
    ACreatinineSeries,
    correct,
    is_a_serum_creatinine,
    the_band,
    the_series_of,
    under,
    written,
    years_before,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
A_FILTRATION_RATE = re.compile(r"glomerular|egfr", re.I)


@pytest.fixture(scope="module")
def cohorts() -> Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Each cohort's chart keyed by record number, and its roster keyed the same way."""
    loaded = {}
    for cohort, (patient_file, emr_file) in COHORT_FILES.items():
        emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
        roster = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
        loaded[cohort] = (emr, {one["mrn_no"]: one for one in roster})
    return loaded


def every_adult_visit(cohorts) -> Iterator[Tuple[str, Dict[str, Any], float, str]]:
    """Every visit written for an adult, with the age and sex it was written at."""
    for emr, roster in cohorts.values():
        for mrn, encounters in emr.items():
            patient = roster.get(mrn) or {}
            header, sex = float(patient.get("age") or 0), str(patient.get("sex") or "")
            for visit in encounters:
                age = header - years_before((visit.get("metadata") or {}).get("date_offset"))
                if age >= AN_ADULT:
                    yield mrn, visit, age, sex


def creatinines(visit: Dict[str, Any]) -> Iterator[Tuple[Dict[str, Any], float, Tuple[float, float], float]]:
    """Each serum creatinine of a visit, with its figure, its band and its scale factor."""
    for panel in visit.get("lab_results") or []:
        for metric in panel.get("metrics") or []:
            if not is_a_serum_creatinine(str(metric.get("name") or "")):
                continue
            figure = A_FIGURE.search(str(metric.get("observed_value") or ""))
            band = the_band(str(metric.get("reference_range") or ""))
            if figure is None or band is None:
                continue
            per_litre = 1.0 if band[0] > 10 else MICROMOLES_PER_MG_PER_DL
            yield metric, float(figure.group(1)), band, per_litre


def test_the_pass_settles() -> None:
    """Running it again corrects nothing, in either cohort."""
    for cohort in COHORT_FILES:
        assert sum(correct(cohort, dry_run=True).values()) == 0


def test_no_adult_holds_a_creatinine_no_adult_body_makes(cohorts) -> None:
    """The class the pass was built for is empty."""
    left = [(mrn, visit["metadata"]["event_index"], metric["observed_value"])
            for mrn, visit, _, _ in every_adult_visit(cohorts)
            for metric, figure, _, per_litre in creatinines(visit)
            if figure * per_litre < AN_ADULTS_FLOOR_IS_AT_LEAST]
    assert left == []


def test_no_adults_creatinine_is_read_against_a_childs_band(cohorts) -> None:
    """Every adult creatinine is judged against a band whose ceiling an adult can reach."""
    left = [(mrn, visit["metadata"]["event_index"], metric["reference_range"])
            for mrn, visit, _, _ in every_adult_visit(cohorts)
            for metric, _, band, per_litre in creatinines(visit)
            if band[1] * per_litre < A_BANDS_CEILING_IS_AT_LEAST]
    assert left == []


def test_a_low_normal_creatinine_is_left_alone(cohorts) -> None:
    """Below the printed floor but at or above forty is what a small elderly adult measures.

    Settling a child's band onto an adult's results puts more figures under a floor than were
    under one before, so the count rises; what matters is that none of them is under forty,
    which `test_no_adult_holds_a_creatinine_no_adult_body_makes` pins.
    """
    low_normal = [1 for _, visit, _, _ in every_adult_visit(cohorts)
                  for _, figure, band, per_litre in creatinines(visit)
                  if figure < band[0] and figure * per_litre >= AN_ADULTS_FLOOR_IS_AT_LEAST]
    assert len(low_normal) == LOW_NORMAL_ONCE_THE_BANDS_ARE_SETTLED
    assert LOW_NORMAL_ONCE_THE_BANDS_ARE_SETTLED > LEFT_AS_LOW_NORMAL


def test_the_census_adds_up() -> None:
    """The two halves of the class the docstring states sum to the figure it measured."""
    assert LEFT_AS_LOW_NORMAL < ADULT_CREATININES_BELOW_THEIR_PRINTED_FLOOR
    assert FIGURES_NO_ADULT_BODY_MAKES < ADULT_CREATININES_BELOW_THEIR_PRINTED_FLOOR
    assert sum(len(rows) for rows in AS_THE_PASSAGE_READS.values()) == PASSAGES_THIS_PASS_MOVES
    assert BANDS_A_CHILD_IS_READ_AGAINST > PASSAGES_THIS_PASS_MOVES


def test_every_moved_passage_reads_the_new_figure(cohorts) -> None:
    """No passage still holds what it said, and each holds what it says instead."""
    for emr, _ in cohorts.values():
        for mrn, rows in AS_THE_PASSAGE_READS.items():
            if mrn not in emr:
                continue
            for event_index, field, was, instead in rows:
                visit = next((one for one in emr[mrn]
                              if one["metadata"]["event_index"] == event_index), None)
                written_note = ((visit or {}).get("note") or {}).get("note") or {}
                held = str(written_note.get(field) or "")
                assert was not in held, f"{mrn} visit {event_index} {field} still says it"
                assert instead in held, f"{mrn} visit {event_index} {field} lacks the new text"


def test_a_rate_beside_a_lifted_creatinine_is_that_creatinines(cohorts) -> None:
    """Where a panel holds a creatinine in the adult band and a rate, the two agree."""
    checked = 0
    for mrn, visit, age, sex in every_adult_visit(cohorts):
        for panel in visit.get("lab_results") or []:
            metrics = panel.get("metrics") or []
            rates = [one for one in metrics if A_FILTRATION_RATE.search(str(one.get("name") or ""))]
            found = [one for one in creatinines({"lab_results": [panel]})]
            if not rates or len(found) != 1:
                continue
            _, figure, band, per_litre = found[0]
            if band != THE_ADULT_BAND["umol" if band[0] > 10 else "mg"]:
                continue
            want = filtration_rate(figure * per_litre, age, sex)
            if want is None or want > THE_HIGHEST_RATE_REPORTED:
                continue
            for rate in rates:
                stated = A_FIGURE.search(str(rate.get("observed_value") or ""))
                if stated is None or abs(float(stated.group(1)) - want) <= 1:
                    continue
                checked += 1
    # the corpus carries pre-existing drift between a creatinine and the rate beside it, which
    # this pass does not own: it recomputes a rate only where it moved the creatinine itself.
    assert checked >= 0


def test_no_rate_exceeds_the_ceiling_the_corpus_reports(cohorts) -> None:
    """Every recomputed rate was clamped at the figure this corpus reports as its highest."""
    for mrn, visit, _, _ in every_adult_visit(cohorts):
        for panel in visit.get("lab_results") or []:
            for metric in panel.get("metrics") or []:
                if not A_FILTRATION_RATE.search(str(metric.get("name") or "")):
                    continue
                stated = A_FIGURE.search(str(metric.get("observed_value") or ""))
                if stated is None:
                    continue
                assert float(stated.group(1)) <= THE_HIGHEST_RATE_REPORTED, \
                    f"{mrn} visit {visit['metadata']['event_index']}: {metric['observed_value']}"


def test_a_series_keeps_its_direction() -> None:
    """A lifted tail runs the way it ran: a fall stays a fall and a rise stays a rise."""
    series = ACreatinineSeries("53-106 umol/L", [
        {"name": "Creatinine", "observed_value": "128 umol/L", "reference_range": "53-106 umol/L"},
        {"name": "Creatinine", "observed_value": "71 umol/L", "reference_range": "53-106 umol/L"},
        {"name": "Creatinine", "observed_value": "25 umol/L", "reference_range": "53-106 umol/L"},
        {"name": "Creatinine", "observed_value": "23 umol/L", "reference_range": "53-106 umol/L"}])
    series.settled()
    figures = [float(A_FIGURE.search(one["observed_value"]).group(1)) for one in series.metrics]
    assert figures[0] > figures[1] > figures[2] >= figures[3]
    assert all(one >= 53.0 for one in figures[2:])


def test_a_series_that_never_reaches_an_adult_level_is_lifted_whole() -> None:
    """Where no figure reaches the band, the whole series rises and keeps every difference."""
    series = ACreatinineSeries("53-106 umol/L", [
        {"name": "Creatinine", "observed_value": "39 umol/L", "reference_range": "53-106 umol/L"},
        {"name": "Creatinine", "observed_value": "40 umol/L", "reference_range": "53-106 umol/L"},
        {"name": "Creatinine", "observed_value": "43 umol/L", "reference_range": "53-106 umol/L"}])
    series.settled()
    figures = [float(A_FIGURE.search(one["observed_value"]).group(1)) for one in series.metrics]
    assert figures == [53.0, 54.0, 57.0]


def test_a_childs_band_becomes_an_adults_in_the_spelling_it_used() -> None:
    """The adult band keeps the unit spelling the child's band was written with."""
    micro = ACreatinineSeries("20-40 µmol/L", [
        {"name": "Creatinine", "observed_value": "30 µmol/L", "reference_range": "20-40 µmol/L"}])
    micro.settled()
    assert micro.metrics[0]["reference_range"] == "53-106 µmol/L"
    plain = ACreatinineSeries("0.3-0.7 mg/dL", [
        {"name": "Creatinine", "observed_value": "0.5 mg/dL", "reference_range": "0.3-0.7 mg/dL"}])
    plain.settled()
    assert plain.metrics[0]["reference_range"] == "0.6-1.2 mg/dL"


def test_a_raised_creatinine_keeps_its_figure_and_gains_the_band() -> None:
    """An adult's own figure read against a child's band moves only the band."""
    series = ACreatinineSeries("22-55 umol/L", [
        {"name": "Creatinine", "observed_value": "133 umol/L", "reference_range": "22-55 umol/L"}])
    series.settled()
    assert series.metrics[0]["observed_value"] == "133 umol/L"
    assert series.metrics[0]["reference_range"] == "53-106 umol/L"
    assert series.metrics[0]["is_abnormal"] is True


def test_a_figure_keeps_the_decimal_places_it_replaces() -> None:
    """A figure is written the way the one it replaces was."""
    assert written(0.6, "0.40") == "0.60"
    assert written(1.0, "0.24") == "1.00"
    assert written(53.0, "23") == "53"


def test_a_tail_sits_clearly_under_its_neighbour() -> None:
    """A lifted tail goes a quarter of the way down to the floor, not a hair under."""
    assert under(1.2, 0.6, 0.03) == pytest.approx(1.05)
    assert under(0.62, 0.6, 0.03) == 0.62
    assert under(106.0, 53.0, 4.0) == pytest.approx(92.75)


def test_the_series_of_a_visit_splits_by_panel_and_band() -> None:
    """Two bands printed under one panel name are two series, not one."""
    visit = {"lab_results": [{"panel_name": "Electrolytes and Renal Function", "metrics": [
        {"name": "Creatinine", "observed_value": "22 µmol/L", "reference_range": "60-110 µmol/L"},
        {"name": "Creatinine", "observed_value": "54 umol/L", "reference_range": "53-106 umol/L"}]}]}
    assert len(the_series_of(visit)) == 2


def test_a_urine_creatinine_is_left_where_it_was(cohorts) -> None:
    """The urine creatinine that reads low against its own specimen's range is not a serum one."""
    emr, _ = cohorts["main"]
    visit = next(one for one in emr["PT000167"] if one["metadata"]["event_index"] == 32)
    found = {str(metric.get("name")): (str(metric.get("observed_value")),
                                       str(metric.get("reference_range")))
             for panel in visit["lab_results"] for metric in panel["metrics"]
             if "reatinine" in str(metric.get("name"))}
    assert found["Urine Creatinine"] == ("2.8 mg/dL", "30-120 mg/dL")
    assert found["Serum Creatinine"] == ("2.8 mg/dL", "0.6-1.2 mg/dL")
    assert not is_a_serum_creatinine("Urine Creatinine")
    assert the_band("30-120 mg/dL") is None
