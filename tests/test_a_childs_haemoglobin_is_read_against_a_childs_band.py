"""A child's haemoglobin is judged against a child's band, and no child carries a man's figure.

Covers `let_a_childs_haemoglobin_be_read_against_a_childs_band`.
"""

from functools import lru_cache
from pathlib import Path

from data.corpus_files import read
from data.lab_values import outside_range
from sampling.let_a_childs_haemoglobin_be_read_against_a_childs_band import (
    COHORT_FILES,
    THE_CORPUS_WRITES_FOR_CHILDREN,
    VISITS_WITH_A_FIGURE_NO_CHILD_HAS,
    VISITS_WITH_A_LOW_FLAG_NO_CHILD_EARNS,
    it_has_a_figure_no_child_has,
    it_is_called_low_by_an_adults_floor,
    the_band_brought_to_the_child,
    the_band_for,
    the_child_in_the_class,
    the_figures_moved_into_a_childs_range,
    the_range_a_child_of_this_age_has,
    the_upper_limit_of,
)
from sampling.let_an_adults_result_be_judged_against_an_adults_band import the_age_at
from sampling.let_a_mans_haemoglobin_be_read_against_a_mans_band import (
    the_figure_of,
    the_haemoglobins_of,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
ADULTS = "11.5-16.5 g/dL"


def _haemoglobin(value, band=ADULTS, flag=False):
    return {"name": "Haemoglobin", "observed_value": f"{value} g/dL", "reference_range": band,
            "is_abnormal": flag}


def _panel(*metrics):
    return {"panel_name": "Full Blood Count", "metrics": list(metrics)}


def _visit(*panels, assessment=""):
    return {"metadata": {"event_index": 1, "date_offset": "-1 month"},
            "lab_results": list(panels), "note": {"note": {"assessment": assessment}}}


def _patient(age):
    return {"mrn_no": "X", "sex": "M", "age": age,
            "expected_event_timeline": [{"event_index": 1, "key_highlights": {}}]}


@lru_cache(maxsize=None)
def _every_record():
    """Each cohort's patients with their charts, as (patient, visit) pairs."""
    pairs = []
    for patients_file, chart_file in COHORT_FILES.values():
        charts = read(DATA_DIR / chart_file)
        for patient in read(DATA_DIR / patients_file):
            pairs.extend((patient, visit) for visit in charts.get(patient["mrn_no"]) or [])
    return tuple(pairs)


def test_a_newborn_in_its_first_month_has_no_childs_band():
    assert the_band_for(0.05) is None


def test_the_bands_follow_the_age_the_corpus_writes_them_for():
    assert [the_band_for(age).band for age in (0.2, 0.7, 2.0, 8.0)] == [
        "10.5-13.5 g/dL", "11.0-13.5 g/dL", "11.5-13.5 g/dL", "11.5-14.5 g/dL"]


def test_a_band_starts_at_its_first_day_and_ends_before_the_next():
    assert the_band_for(0.5).band == "11.0-13.5 g/dL" and the_band_for(5.0).band == "11.5-14.5 g/dL"


def test_nobody_of_twelve_has_a_childs_band():
    assert the_band_for(12.0) is None


def test_the_bands_are_contiguous():
    edges = [(one.from_age, one.until_age) for one in THE_CORPUS_WRITES_FOR_CHILDREN]
    assert all(left[1] == right[0] for left, right in zip(edges, edges[1:]))


def test_the_published_interval_for_an_age_is_the_last_one_that_has_started():
    ranges = ((0.0, "a"), (2.0, "b"), (6.0, "c"))
    assert [the_range_a_child_of_this_age_has(age, ranges) for age in (0.0, 1.9, 2.0, 11.0)] == [
        "a", "a", "b", "c"]


def test_a_seven_year_old_at_sixteen_has_a_figure_no_child_has():
    band = the_band_for(7.0)
    assert it_has_a_figure_no_child_has(band, _visit(_panel(_haemoglobin(16.0))))


def test_a_seven_year_old_at_fifteen_exactly_does_not():
    band = the_band_for(7.0)
    assert not it_has_a_figure_no_child_has(band, _visit(_panel(_haemoglobin(15.0))))


def test_a_ten_month_old_at_eleven_two_flagged_low_is_called_low_only_by_the_adult_floor():
    band = the_band_for(0.8)
    assert it_is_called_low_by_an_adults_floor(
        band, _visit(_panel(_haemoglobin(11.2, flag=True))))


def test_a_child_already_on_a_childs_band_at_a_normal_figure_is_not_in_the_class():
    visit = _visit(_panel(_haemoglobin(13.0, band="11.5-14.5 g/dL")))
    assert the_child_in_the_class(_patient(7.0), visit) is None


def test_a_figure_no_child_has_is_in_the_class_whatever_band_is_printed_beside_it():
    visit = _visit(_panel(_haemoglobin(16.0, band="11.5-14.5 g/dL", flag=True)))
    assert the_child_in_the_class(_patient(7.0), visit) is not None


def test_an_adult_is_not_in_the_class():
    assert the_child_in_the_class(_patient(30.0), _visit(_panel(_haemoglobin(16.0)))) is None


def test_a_child_at_a_normal_figure_beside_an_adults_band_is_left_alone():
    assert the_child_in_the_class(_patient(7.0), _visit(_panel(_haemoglobin(13.0)))) is None


def test_the_band_written_over_an_adults_keeps_the_dash_the_adults_was_written_with():
    visit = _visit(_panel(_haemoglobin(12.0, band="11.5‑16.5 g/dL")))
    the_band_brought_to_the_child(_patient(7.0), visit, the_band_for(7.0))
    assert visit["lab_results"][0]["metrics"][0]["reference_range"] == "11.5‑14.5 g/dL"


def test_the_flag_follows_the_childs_band():
    visit = _visit(_panel(_haemoglobin(11.2, flag=True)))
    the_band_brought_to_the_child(_patient(0.8), visit, the_band_for(0.8))
    assert visit["lab_results"][0]["metrics"][0]["is_abnormal"] is False


def test_a_quoted_band_follows_the_figure():
    visit = _visit(_panel(_haemoglobin(12.0)), assessment="Hb 12.0 g/dL (11.5-16.5), WBC 7.")
    the_band_brought_to_the_child(_patient(7.0), visit, the_band_for(7.0))
    assert visit["note"]["note"]["assessment"] == "Hb 12.0 g/dL (11.5-14.5), WBC 7."


def test_a_moved_figure_lands_inside_the_childs_band_and_is_normal():
    visit = _visit(_panel(_haemoglobin(16)), assessment="Haemoglobin 16 g/dL in a child.")
    the_figures_moved_into_a_childs_range(_patient(7.0), visit, the_band_for(7.0))
    metric = visit["lab_results"][0]["metrics"][0]
    low, high = 11.5, the_upper_limit_of(the_band_for(7.0))
    assert low <= the_figure_of(metric) <= high


def test_a_moved_figure_is_restated_in_the_note():
    visit = _visit(_panel(_haemoglobin(16)), assessment="Haemoglobin 16 g/dL in a child.")
    the_figures_moved_into_a_childs_range(_patient(7.0), visit, the_band_for(7.0))
    assert "16 g/dL" not in visit["note"]["note"]["assessment"]


def test_a_draw_the_record_placed_inside_the_childs_band_stands():
    visit = _visit(_panel(_haemoglobin(16)), _panel(_haemoglobin(12.4)))
    the_figures_moved_into_a_childs_range(_patient(7.0), visit, the_band_for(7.0))
    assert visit["lab_results"][1]["metrics"][0]["observed_value"] == "12.4 g/dL"


def test_every_reading_above_the_upper_limit_moves_not_only_those_above_the_ceiling():
    visit = _visit(_panel(_haemoglobin(16)), _panel(_haemoglobin(14.8)))
    the_figures_moved_into_a_childs_range(_patient(7.0), visit, the_band_for(7.0))
    assert max(the_figure_of(m) for m in the_haemoglobins_of(visit)) <= 14.5


def test_a_moved_haematocrit_and_cell_count_are_not_left_on_an_adults_range_they_leave():
    panel = _panel(_haemoglobin(16), {"name": "Haematocrit", "observed_value": "47 %",
                                      "reference_range": "40-52 %", "is_abnormal": False},
                   {"name": "Mean Cell Haemoglobin Concentration",
                    "observed_value": "34 g/dL", "reference_range": "32-36 g/dL",
                    "is_abnormal": False},
                   {"name": "Mean Cell Volume", "observed_value": "88 fL",
                    "reference_range": "80-100 fL", "is_abnormal": False})
    visit = _visit(panel)
    the_figures_moved_into_a_childs_range(_patient(7.0), visit, the_band_for(7.0))
    haematocrit = visit["lab_results"][0]["metrics"][1]
    assert outside_range(haematocrit["observed_value"], haematocrit["reference_range"]) is False


def test_no_child_in_the_corpus_is_left_with_a_figure_no_child_has_beside_an_adults_band():
    found = [(patient["mrn_no"], visit["metadata"]["event_index"])
             for patient, visit in _every_record() if the_child_in_the_class(patient, visit)]
    assert found == []


def test_no_haemoglobin_of_a_child_over_a_month_old_is_above_the_most_a_child_of_that_age_has():
    found = []
    for patient, visit in _every_record():
        band = the_band_for(the_age_at(patient, visit))
        if band is not None and it_has_a_figure_no_child_has(band, visit):
            found.append((patient["mrn_no"], visit["metadata"]["event_index"]))
    assert found == []


def test_every_child_haemoglobin_on_a_childs_band_agrees_with_its_flag():
    disagreeing = []
    bands = {one.band for one in THE_CORPUS_WRITES_FOR_CHILDREN}
    for patient, visit in _every_record():
        for metric in the_haemoglobins_of(visit):
            if metric["reference_range"] in bands:
                if outside_range(metric["observed_value"], metric["reference_range"]) \
                        is not metric["is_abnormal"]:
                    disagreeing.append((patient["mrn_no"], metric["observed_value"]))
    assert disagreeing == []


def test_the_census_the_docstring_states_adds_up():
    assert VISITS_WITH_A_FIGURE_NO_CHILD_HAS + VISITS_WITH_A_LOW_FLAG_NO_CHILD_EARNS == 26
