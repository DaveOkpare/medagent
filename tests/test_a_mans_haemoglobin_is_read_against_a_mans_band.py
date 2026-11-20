"""A man's haemoglobin is judged against a man's band, and the prose that quotes it follows.

Covers `let_a_mans_haemoglobin_be_read_against_a_mans_band`.
"""

from functools import lru_cache
from pathlib import Path

from data.corpus_files import read
from data.lab_values import outside_range
from sampling.let_a_mans_haemoglobin_be_read_against_a_mans_band import (
    A_MANS_BAND,
    A_MANS_FLOOR,
    COHORT_FILES,
    RESULTS_IN_THE_CLASS,
    VISITS_IN_THE_CLASS,
    VISITS_WHOSE_NOTE_CALLS_IT_NORMAL,
    how_the_visit_is_settled,
    it_is_a_generic_band,
    the_band_brought_to_the_man,
    the_figure_moved_into_a_mans_range,
    the_figure_of,
    the_haemoglobins_of,
    the_visit_is_a_mans_in_the_class,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
GENERIC = "11.5-16.5 g/dL"


def _haemoglobin(value, band=GENERIC, flag=False, unit="g/dL"):
    return {"name": "Haemoglobin", "observed_value": f"{value} {unit}", "reference_range": band,
            "is_abnormal": flag}


def _visit(*metrics, assessment="", highlights=None):
    return {"metadata": {"event_index": 1, "date_offset": "-1 month"},
            "lab_results": [{"panel_name": "Full Blood Count", "metrics": list(metrics)}],
            "note": {"note": {"assessment": assessment}}}


def _patient(sex="M", age=40.0, highlights=None):
    entry = {"event_index": 1, "key_highlights": {"lab_highlights": highlights or []},
             "encounter_summary": ""}
    return {"mrn_no": "X", "sex": sex, "age": age, "expected_event_timeline": [entry]}


@lru_cache(maxsize=None)
def _every_record():
    """Each cohort's patients with their charts, as (patient, visit) pairs."""
    pairs = []
    for patients_file, chart_file in COHORT_FILES.values():
        charts = read(DATA_DIR / chart_file)
        for patient in read(DATA_DIR / patients_file):
            pairs.extend((patient, visit) for visit in charts.get(patient["mrn_no"]) or [])
    return tuple(pairs)


def test_the_generic_band_and_a_womans_band_are_not_a_mans():
    assert it_is_a_generic_band(_haemoglobin(12, GENERIC))
    assert it_is_a_generic_band(_haemoglobin(12, "12.0-16.0 g/dL"))


def test_a_mans_own_band_is_not_generic():
    assert not it_is_a_generic_band(_haemoglobin(12, "13.0-17.0 g/dL"))
    assert not it_is_a_generic_band(_haemoglobin(12, "13.5-17.5 g/dL"))


def test_a_band_that_names_an_age_or_a_sex_is_left_alone():
    assert not it_is_a_generic_band(_haemoglobin(12, "11.5-15.5 g/dL (age 8)"))
    assert not it_is_a_generic_band(_haemoglobin(12, "12.0-16.0 g/dL (female)"))


def test_a_man_at_twelve_against_the_generic_band_is_the_class():
    assert the_visit_is_a_mans_in_the_class(_patient(), _visit(_haemoglobin(12.4)))


def test_a_woman_at_twelve_is_not_the_class():
    assert not the_visit_is_a_mans_in_the_class(_patient("F"), _visit(_haemoglobin(12.4)))


def test_a_boy_at_twelve_is_not_the_class():
    assert not the_visit_is_a_mans_in_the_class(_patient(age=9.0), _visit(_haemoglobin(12.4)))


def test_a_man_at_thirteen_is_not_the_class():
    assert not the_visit_is_a_mans_in_the_class(_patient(), _visit(_haemoglobin(13.0)))


def test_a_man_at_twelve_nine_is_the_class_and_at_thirteen_is_not():
    assert the_visit_is_a_mans_in_the_class(_patient(), _visit(_haemoglobin(12.9)))
    assert not the_visit_is_a_mans_in_the_class(_patient(), _visit(_haemoglobin(13.0)))


def test_a_count_already_flagged_is_not_the_class():
    assert not the_visit_is_a_mans_in_the_class(_patient(), _visit(_haemoglobin(9.0, flag=True)))


def test_a_count_in_grams_per_litre_is_not_read_as_a_haemoglobin_of_one_hundred_and_twenty():
    visit = _visit(_haemoglobin(120, "110-150 g/L", unit="g/L"))
    assert the_haemoglobins_of(visit) == []


def test_a_note_that_calls_the_count_normal_moves_the_figure():
    visit = _visit(_haemoglobin(12.8), assessment="Full blood count within normal limits "
                                                  "(haemoglobin 12.8 g/dL, platelets 260).")
    assert how_the_visit_is_settled(_patient(), visit) == "figure"


def test_a_note_that_says_anaemia_moves_the_band():
    visit = _visit(_haemoglobin(11.9), assessment="Haemoglobin dropped to 11.9 g/dL, a mild "
                                                  "anaemia of chronic disease.")
    assert how_the_visit_is_settled(_patient(), visit) == "band"


def test_a_note_that_says_nothing_moves_the_band():
    assert how_the_visit_is_settled(_patient(), _visit(_haemoglobin(12.0))) == "band"


def test_the_band_moves_and_the_flag_follows():
    visit = _visit(_haemoglobin(12.4))
    the_band_brought_to_the_man(_patient(), visit)
    metric = visit["lab_results"][0]["metrics"][0]
    assert (metric["reference_range"], metric["is_abnormal"]) == (A_MANS_BAND, True)


def test_the_figure_does_not_move_with_its_band():
    visit = _visit(_haemoglobin(12.4))
    the_band_brought_to_the_man(_patient(), visit)
    assert visit["lab_results"][0]["metrics"][0]["observed_value"] == "12.4 g/dL"


def test_every_haemoglobin_of_the_visit_reads_one_band():
    visit = _visit(_haemoglobin(12.4), _haemoglobin(14.0))
    the_band_brought_to_the_man(_patient(), visit)
    assert {m["reference_range"] for m in the_haemoglobins_of(visit)} == {A_MANS_BAND}


def test_a_count_between_thirteen_and_seventeen_stays_normal_under_a_mans_band():
    visit = _visit(_haemoglobin(12.4), _haemoglobin(16.8, flag=True))
    the_band_brought_to_the_man(_patient(), visit)
    assert [m["is_abnormal"] for m in the_haemoglobins_of(visit)] == [True, False]


def test_a_band_quoted_beside_the_figure_follows_with_its_own_dash():
    visit = _visit(_haemoglobin(12.0), assessment="Hb 12.0 g/dL (11.5‑16.5), WBC 3.5.")
    the_band_brought_to_the_man(_patient(), visit)
    assert visit["note"]["note"]["assessment"] == "Hb 12.0 g/dL (13.0‑17.0), WBC 3.5."


def test_a_count_called_normal_beside_its_figure_is_called_low_and_the_figure_stays():
    visit = _visit(_haemoglobin(12.4), assessment="Haemoglobin 12.4 g/dL (normal), WBC 7.")
    the_band_brought_to_the_man(_patient(), visit)
    assert visit["note"]["note"]["assessment"] == "Haemoglobin 12.4 g/dL (low), WBC 7."


def test_a_normal_that_belongs_to_another_figure_is_not_called_low():
    visit = _visit(_haemoglobin(12.4), assessment="Haemoglobin 15.0 g/dL (normal).")
    the_band_brought_to_the_man(_patient(), visit)
    assert visit["note"]["note"]["assessment"] == "Haemoglobin 15.0 g/dL (normal)."


def test_a_planned_highlight_that_said_the_count_was_normal_says_it_was_mildly_low():
    patient = _patient(highlights=["Full Blood Count: within normal limits", "Urea: normal"])
    the_band_brought_to_the_man(patient, _visit(_haemoglobin(12.4)))
    assert patient["expected_event_timeline"][0]["key_highlights"]["lab_highlights"] == [
        "Full Blood Count: Hemoglobin 12.4 g/dL (mild anemia)", "Urea: normal"]


def test_a_second_run_changes_nothing():
    visit = _visit(_haemoglobin(12.4), assessment="Haemoglobin 12.4 g/dL (normal).")
    patient = _patient(highlights=["Full Blood Count: within normal limits"])
    the_band_brought_to_the_man(patient, visit)
    assert not the_visit_is_a_mans_in_the_class(patient, visit)


def test_a_figure_moved_into_a_mans_range_is_at_or_above_the_floor_and_normal():
    visit = _visit(_haemoglobin(12.4), assessment="Full blood count normal, Hb 12.4 g/dL.")
    the_figure_moved_into_a_mans_range(_patient(), visit)
    metric = visit["lab_results"][0]["metrics"][0]
    assert the_figure_of(metric) >= A_MANS_FLOOR
    assert outside_range(metric["observed_value"], metric["reference_range"]) is False


def test_a_series_keeps_its_shape_when_it_moves():
    visit = _visit(_haemoglobin(11.5))
    visit["lab_results"] += [{"panel_name": "Full Blood Count", "metrics": [_haemoglobin(12.0)]},
                             {"panel_name": "Full Blood Count", "metrics": [_haemoglobin(11.8)]}]
    the_figure_moved_into_a_mans_range(_patient(), visit)
    figures = [the_figure_of(m) for m in the_haemoglobins_of(visit)]
    assert figures[0] < figures[2] < figures[1]


def test_a_note_that_writes_twelve_point_zero_for_a_panel_twelve_is_restated():
    visit = _visit(_haemoglobin(12), assessment="Haemoglobin 12.0 g/dL, normal.")
    the_figure_moved_into_a_mans_range(_patient(), visit)
    assert "12.0" not in visit["note"]["note"]["assessment"]


def test_no_man_in_the_corpus_has_a_haemoglobin_under_thirteen_called_normal_on_a_generic_band():
    found = [(patient["mrn_no"], visit["metadata"]["event_index"])
             for patient, visit in _every_record() if the_visit_is_a_mans_in_the_class(patient, visit)]
    assert found == []


def test_every_haemoglobin_in_a_visit_moved_to_a_mans_band_agrees_with_its_flag():
    disagreeing = []
    for patient, visit in _every_record():
        for metric in the_haemoglobins_of(visit):
            if metric["reference_range"] == A_MANS_BAND and patient["sex"] == "M":
                if outside_range(metric["observed_value"], A_MANS_BAND) is not metric["is_abnormal"]:
                    disagreeing.append((patient["mrn_no"], metric["observed_value"]))
    assert disagreeing == []


def test_the_census_the_docstring_states_is_consistent():
    assert VISITS_WHOSE_NOTE_CALLS_IT_NORMAL < VISITS_IN_THE_CLASS < RESULTS_IN_THE_CLASS
