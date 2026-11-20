"""An infant's white cell count is judged against an infant's band, not an adult's.

Covers `let_an_infants_white_count_be_read_against_an_infants_band`.
"""

from functools import lru_cache
from pathlib import Path

from data.corpus_files import read
from data.lab_values import outside_range
from sampling.let_an_adults_result_be_judged_against_an_adults_band import the_age_at
from sampling.let_an_infants_white_count_be_read_against_an_infants_band import (
    AN_INFANTS_WHITE_BAND,
    AS_THE_FIGURE_IS_RAISED,
    COHORT_FILES,
    COUNTS_AN_ADULTS_BAND_CALLED_RAISED,
    COUNTS_AN_INFANTS_FLOOR_READS_LOW,
    VISITS_THEY_SIT_IN,
    AsTheFigureIsRaised,
    it_reads_an_infants_count_as_an_adults,
    the_band_brought_to_the_infant,
    the_figure_raised,
    the_white_counts_of,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
ADULTS_BAND = "4.0-11.0 x10^9/L"


def _count(value, band=ADULTS_BAND, flag=True, name="White Blood Cell Count"):
    return {"name": name, "observed_value": f"{value} x10^9/L", "reference_range": band,
            "is_abnormal": flag}


def _visit(*counts):
    return {"metadata": {"event_index": 1, "date_offset": "-1 month"},
            "lab_results": [{"panel_name": "Full Blood Count", "metrics": list(counts)}],
            "note": {"note": {"assessment": "White cell count 13.0 x10^9/L, a leukocytosis."}}}


def _patient(age=0.5):
    return {"mrn_no": "X", "age": age, "expected_event_timeline": []}


@lru_cache(maxsize=None)
def _every_record():
    """Each cohort's patients and charts, as (patient, visit) pairs."""
    pairs = []
    for patients_file, chart_file in COHORT_FILES.values():
        charts = read(DATA_DIR / chart_file)
        for patient in read(DATA_DIR / patients_file):
            pairs.extend((patient, visit) for visit in charts.get(patient["mrn_no"]) or [])
    return tuple(pairs)


def test_an_adults_band_beside_a_normal_infant_count_is_the_fault():
    visit = _visit(_count(13.0))
    assert it_reads_an_infants_count_as_an_adults(_patient(0.5), visit)


def test_an_adult_is_left_on_an_adults_band():
    assert not it_reads_an_infants_count_as_an_adults(_patient(30.0), _visit(_count(13.0)))


def test_a_count_an_infant_also_has_raised_is_not_the_fault():
    assert not it_reads_an_infants_count_as_an_adults(_patient(0.5), _visit(_count(22.6)))


def test_a_count_already_in_an_infants_band_is_not_the_fault():
    visit = _visit(_count(13.0, band=AN_INFANTS_WHITE_BAND, flag=False))
    assert not it_reads_an_infants_count_as_an_adults(_patient(0.5), visit)


def test_a_urine_white_count_is_not_a_white_cell_count():
    visit = _visit(_count(13.0, name="White Blood Cells (urine microscopy)"))
    assert the_white_counts_of(visit) == []


def test_every_count_of_the_visit_moves_to_one_band():
    visit = _visit(_count(13.0), _count(8.0, flag=False))
    the_band_brought_to_the_infant(_patient(), visit)
    assert {metric["reference_range"] for metric in the_white_counts_of(visit)} == {
        AN_INFANTS_WHITE_BAND}


def test_the_flag_follows_the_band_in_both_directions():
    visit = _visit(_count(13.0), _count(4.6, flag=False))
    the_band_brought_to_the_infant(_patient(), visit)
    assert [metric["is_abnormal"] for metric in the_white_counts_of(visit)] == [False, True]


def test_a_count_above_an_infants_ceiling_stays_raised():
    visit = _visit(_count(13.0), _count(21.6))
    the_band_brought_to_the_infant(_patient(), visit)
    assert the_white_counts_of(visit)[1]["is_abnormal"] is True


def test_a_second_run_changes_nothing():
    visit = _visit(_count(13.0), _count(4.6, flag=False))
    the_band_brought_to_the_infant(_patient(), visit)
    assert sum(the_band_brought_to_the_infant(_patient(), visit).values()) == 0


def test_a_count_the_note_calls_raised_is_raised_and_the_note_follows():
    visit = _visit(_count(14.1))
    note = visit["note"]["note"]
    note["assessment"] = "White cell count 14.1 x10^9/L is elevated."
    the_band_brought_to_the_infant(_patient(), visit)
    assert the_figure_raised(_patient(), visit, AsTheFigureIsRaised("X", 1, 14.1, 16.2))
    assert the_white_counts_of(visit)[0]["is_abnormal"] is True
    assert note["assessment"] == "White cell count 16.2 x10^9/L is elevated."


def test_a_raised_figure_that_is_already_raised_is_not_raised_again():
    visit = _visit(_count(16.2, band=AN_INFANTS_WHITE_BAND))
    assert not the_figure_raised(_patient(), visit, AsTheFigureIsRaised("X", 1, 14.1, 16.2))


def test_no_infant_in_the_corpus_has_a_normal_count_called_raised_by_an_adults_band():
    found = [(patient["mrn_no"], visit["metadata"]["event_index"])
             for patient, visit in _every_record()
             if it_reads_an_infants_count_as_an_adults(patient, visit)]
    assert found == []


def test_every_infant_white_count_in_a_moved_visit_agrees_with_its_own_band():
    wrong = []
    for patient, visit in _every_record():
        counts = the_white_counts_of(visit)
        if the_age_at(patient, visit) >= 1.0 or not any(
                metric["reference_range"] == AN_INFANTS_WHITE_BAND for metric in counts):
            continue
        wrong.extend((patient["mrn_no"], metric["observed_value"]) for metric in counts
                     if outside_range(metric["observed_value"], metric["reference_range"])
                     is not metric["is_abnormal"])
    assert wrong == []


def test_the_visits_the_pass_moved_hold_one_band_each():
    moved = 0
    for patient, visit in _every_record():
        bands = {metric["reference_range"] for metric in the_white_counts_of(visit)}
        if AN_INFANTS_WHITE_BAND in bands and the_age_at(patient, visit) < 1.0:
            moved += len(bands) == 1
    assert moved >= VISITS_THEY_SIT_IN


def test_the_census_the_docstring_states_adds_up():
    assert COUNTS_AN_INFANTS_FLOOR_READS_LOW < COUNTS_AN_ADULTS_BAND_CALLED_RAISED
    assert len(AS_THE_FIGURE_IS_RAISED) == 1


def test_the_one_count_the_note_calls_raised_reads_raised_in_the_panel():
    row = AS_THE_FIGURE_IS_RAISED[0]
    for patient, visit in _every_record():
        if patient["mrn_no"] == row.mrn and visit["metadata"]["event_index"] == row.index:
            metric = the_white_counts_of(visit)[0]
            assert metric["observed_value"].startswith(str(row.now))
            assert metric["is_abnormal"] is True
