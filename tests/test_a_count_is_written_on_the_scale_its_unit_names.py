"""A blood count is written on the scale its unit names, and three lab slips are repaired.

Covers `let_a_count_be_written_on_the_scale_its_unit_names` and `let_three_more_lab_slips_be_repaired`.
"""

from functools import lru_cache
from pathlib import Path

from data.corpus_files import read
from sampling.let_a_count_be_written_on_the_scale_its_unit_names import (
    correct, the_count_settled)
from sampling.let_three_more_lab_slips_be_repaired import (
    the_albumins_in_grams_per_litre, the_concentrations_in_their_own_unit,
    the_volumes_in_a_band_that_reads)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"


def _metric(name, value, reference, flag=False):
    return {"name": name, "observed_value": value, "reference_range": reference, "is_abnormal": flag}


def _visit(*metrics):
    return {"metadata": {"event_index": 1}, "lab_results": [{"metrics": list(metrics)}],
            "note": {"note": {"objective": ""}}}


def test_a_per_litre_count_with_a_per_microlitre_figure_is_divided_by_a_thousand():
    metric = _metric("WBC", "18000 x10^9/L", "4500-11500 x10^9/L")
    assert the_count_settled(metric) == 1
    assert (metric["observed_value"], metric["reference_range"], metric["is_abnormal"]) == (
        "18.0 x10^9/L", "4.5-11.5 x10^9/L", True)


def test_the_band_keeps_the_dash_it_was_written_with():
    metric = _metric("White Blood Cell Count", "12314 x10^9/L", "6000‑17500 x10^9/L")
    the_count_settled(metric)
    assert metric["reference_range"] == "6.0‑17.5 x10^9/L"
    assert metric["is_abnormal"] is False


def test_a_stray_group_is_dropped_and_the_band_gets_the_unit():
    metric = _metric("Platelets", "250000 ,000 /µL", "150000-400000")
    the_count_settled(metric)
    assert (metric["observed_value"], metric["reference_range"]) == (
        "250000 /µL", "150000-400000 /µL")


def test_a_real_thousands_separator_is_not_a_stray_group():
    metric = _metric("Platelets", "150,000 /µL", "150,000-400,000 /µL")
    assert the_count_settled(metric) == 0


def test_a_count_already_on_its_own_scale_settles():
    for metric in (_metric("WBC", "11.7 x10^9/L", "4.0-11.0 x10^9/L"),
                   _metric("Platelets", "350 x10^9/L", "150-450 x10^9/L")):
        assert the_count_settled(metric) == 0


def test_a_metric_that_is_not_a_count_is_left_alone():
    assert the_count_settled(_metric("Lymphocytes", "18000 x10^9/L", "")) == 0


def test_a_count_quoted_in_the_note_follows_the_panel():
    visit = _visit(_metric("White Blood Cell Count", "11695 ,000 /µL", "4000-11000"))
    visit["note"]["note"]["objective"] = "white cells of 11,274/µL and platelets of 250,000/µL"
    correct({"expected_event_timeline": []}, [visit])
    assert visit["note"]["note"]["objective"] == "white cells of 11,695/µL and platelets of 250,000/µL"


@lru_cache(maxsize=None)
def _every_metric():
    found = []
    for charts_file in ("emr.json", "emr_eval.json"):
        for visits in read(DATA_DIR / charts_file).values():
            for visit in visits:
                found += [m for panel in visit["lab_results"] for m in panel["metrics"]]
    return tuple(found)


def test_no_stored_count_is_written_on_a_scale_its_unit_does_not_name():
    assert [m for m in _every_metric() if the_count_settled(dict(m))] == []


def test_a_concentration_in_grams_per_litre_moves_to_decilitres():
    visit = _visit(_metric("Mean Cell Haemoglobin Concentration", "33.7 g/L", "32-36 g/L"))
    assert the_concentrations_in_their_own_unit(visit) == 1
    metric = visit["lab_results"][0]["metrics"][0]
    assert (metric["observed_value"], metric["reference_range"]) == ("33.7 g/dL", "32-36 g/dL")


def test_an_albumin_in_the_wrong_unit_moves_and_its_flag_is_read_again():
    visit = _visit(_metric("Albumin", "38 g/dL", "3.5-5.0 g/dL", True),
                   _metric("Albumin", "30 g/dL", "3.5-5.0 g/dL", True))
    assert the_albumins_in_grams_per_litre(visit) == 2
    flags = [m["is_abnormal"] for m in visit["lab_results"][0]["metrics"]]
    assert flags == [False, True]


def test_an_inverted_volume_band_becomes_the_adult_band():
    visit = _visit(_metric("Mean Cell Volume", "98 fL", "77-76.6 fL", True),
                   _metric("Mean Cell Volume", "78 fL", "77-76.6 fL", True))
    assert the_volumes_in_a_band_that_reads(visit) == 2
    assert [m["is_abnormal"] for m in visit["lab_results"][0]["metrics"]] == [False, True]


def test_no_stored_band_runs_backwards():
    from data.lab_values import BAND
    for metric in _every_metric():
        found = BAND.match(str(metric["reference_range"]))
        if found and not str(metric["reference_range"]).lstrip().startswith("-"):
            assert float(found.group(1).replace(",", "")) <= float(found.group(2).replace(",", "")), metric


def test_no_stored_concentration_is_in_grams_per_litre():
    assert [m for m in _every_metric()
            if m["name"] == "Mean Cell Haemoglobin Concentration" and "g/L" in str(m["observed_value"])] == []


def test_no_stored_albumin_in_decilitres_holds_a_per_litre_figure():
    assert [m for m in _every_metric() if m["name"] == "Albumin"
            and str(m["observed_value"]).endswith("g/dL")
            and float(str(m["observed_value"]).split()[0]) > 10] == []
