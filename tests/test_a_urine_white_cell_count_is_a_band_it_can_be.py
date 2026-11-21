"""A urine white cell count is a band it can be, and a range its own.

Covers `let_a_urine_white_cell_count_be_a_band_it_can_be`.
"""

import re
from functools import lru_cache
from pathlib import Path

from data.corpus_files import read
from sampling.let_a_urine_white_cell_count_be_a_band_it_can_be import (
    A_BAND_WITH_A_RANDOM_FLOOR, MARKED_PYURIA, correct, the_bands_of_the_visit_settled,
    the_ranges_of_the_visit_settled)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"


def _visit(value, name="White cells", reference="0-5/hpf", prose=""):
    metric = {"name": name, "observed_value": value, "reference_range": reference, "is_abnormal": True}
    return {"metadata": {"event_index": 1},
            "lab_results": [{"panel_name": "Urinalysis", "metrics": [metric]}],
            "note": {"note": {"assessment": prose}}}


def _patient(highlight=""):
    return {"expected_event_timeline": [{"event_index": 1, "encounter_summary": highlight,
                                         "key_highlights": {"lab_highlights": [highlight]}}]}


def _metric(visit):
    return visit["lab_results"][0]["metrics"][0]


def test_a_band_with_a_random_floor_becomes_marked_pyuria():
    visit = _visit("17-50/hpf")
    assert the_bands_of_the_visit_settled(visit) == 1
    assert _metric(visit)["observed_value"] == MARKED_PYURIA


def test_an_inverted_band_becomes_marked_pyuria():
    visit = _visit("53-50/hpf")
    the_bands_of_the_visit_settled(visit)
    assert _metric(visit)["observed_value"] == MARKED_PYURIA


def test_marked_pyuria_is_left_as_it_is_and_settles():
    visit = _visit(MARKED_PYURIA)
    assert the_bands_of_the_visit_settled(visit) == 0


def test_a_floor_count_and_a_single_figure_are_left_alone():
    for written in (">120/hpf", "30 cells/hpf", "12 /hpf"):
        assert the_bands_of_the_visit_settled(_visit(written)) == 0


def test_a_red_cell_count_is_not_a_white_cell_count():
    visit = _visit("17-50/hpf", name="Red blood cells")
    assert the_bands_of_the_visit_settled(visit) == 0


def test_a_quoted_band_follows_in_the_note_and_the_timeline():
    visit = _visit("19-50/hpf", prose="pyuria (WBC 17‑50/hpf)")
    patient = _patient("White cells 19-50/hpf")
    assert correct(patient, [visit])["passages quoting a band restated"] == 3
    assert visit["note"]["note"]["assessment"] == "pyuria (WBC 25‑50/hpf)"
    assert patient["expected_event_timeline"][0]["encounter_summary"] == "White cells 25-50/hpf"


def test_a_range_with_a_stray_tail_loses_it():
    visit = _visit("15-20", name="White Blood Cells (WBC/hpf)", reference="0-5 -20")
    assert the_ranges_of_the_visit_settled(visit) == 1
    assert _metric(visit)["reference_range"] == "0-5/hpf"


def test_a_range_that_already_names_its_unit_is_left_alone():
    assert the_ranges_of_the_visit_settled(_visit("2", reference="0-5/hpf")) == 0


def test_a_bare_range_beside_a_name_that_says_per_field_takes_the_unit():
    visit = _visit("3", name="Red blood cells (per high power field)", reference="0-3")
    assert the_ranges_of_the_visit_settled(visit) == 1
    assert _metric(visit)["reference_range"] == "0-3/hpf"


def test_a_bare_range_beside_a_name_that_says_nothing_of_a_field_is_left_alone():
    assert the_ranges_of_the_visit_settled(_visit("3", name="Haemoglobin", reference="11-16")) == 0


@lru_cache(maxsize=None)
def _every_metric():
    found = []
    for charts_file in ("emr.json", "emr_eval.json"):
        for visits in read(DATA_DIR / charts_file).values():
            for visit in visits:
                found += [metric for panel in visit["lab_results"] for metric in panel["metrics"]]
    return tuple(found)


def test_no_stored_white_cell_count_has_a_random_floor():
    random_floor = [metric for metric in _every_metric()
                    if re.search("white|wbc", metric["name"], re.I)
                    and A_BAND_WITH_A_RANDOM_FLOOR.match(str(metric["observed_value"]))
                    and metric["observed_value"] != MARKED_PYURIA]
    assert random_floor == []


def test_no_stored_range_ends_in_a_stray_tail_or_lacks_its_per_field_unit():
    stale = [m for m in _every_metric() if re.search(r"/hpf|\bhpf\b|high power field", m["name"], re.I)
             and re.match(r"^\d+-\d+(?:\s+-\d+)?$", str(m["reference_range"]))]
    assert stale == []
