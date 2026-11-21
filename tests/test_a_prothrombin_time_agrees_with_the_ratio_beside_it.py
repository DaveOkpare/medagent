"""A prothrombin time agrees with the ratio printed beside it.

Covers `let_a_prothrombin_time_agree_with_the_ratio_beside_it`.
"""

from functools import lru_cache
from pathlib import Path

from data.corpus_files import read
from sampling.let_a_prothrombin_time_agree_with_the_ratio_beside_it import (
    WHAT_A_PAIR_MAY_DIFFER_BY, correct, the_pair_disagrees, the_pairs_of, the_time_the_ratio_implies,
    the_time_written)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"


def _panel(seconds, ratio, time_flag=False, band="11-13.5 sec", unit="sec"):
    return {"panel_name": "Coagulation Screen", "metrics": [
        {"name": "PT", "observed_value": f"{seconds} {unit}", "reference_range": band, "is_abnormal": time_flag},
        {"name": "INR", "observed_value": str(ratio), "reference_range": "0.8-1.2", "is_abnormal": ratio > 1.2}]}


def _visit(panel, objective=""):
    return {"metadata": {"event_index": 1}, "lab_results": [panel], "note": {"note": {"objective": objective}}}


def test_a_ratio_implies_a_time_to_the_half_second():
    assert the_time_the_ratio_implies(1.0) == 12.5
    assert the_time_the_ratio_implies(1.9) == 24.0
    assert the_time_the_ratio_implies(6.2) == 77.5


def test_a_normal_time_beside_a_high_ratio_disagrees():
    time, ratio = the_pairs_of(_panel(12.5, 1.9))[0]
    assert the_pair_disagrees(time, ratio)


def test_a_pair_within_the_margin_agrees():
    time, ratio = the_pairs_of(_panel(14.4, 1.2))[0]
    assert not the_pair_disagrees(time, ratio)
    time, ratio = the_pairs_of(_panel(12.0, 1.0))[0]
    assert abs(1.0 - 12.0 / 12.5) < WHAT_A_PAIR_MAY_DIFFER_BY and not the_pair_disagrees(time, ratio)


def test_the_time_is_written_in_its_own_unit_and_flagged_again():
    panel = _panel(12.5, 1.9)
    time, ratio = the_pairs_of(panel)[0]
    assert the_time_written(time, ratio) == ("12.5", "24")
    assert (time["observed_value"], time["is_abnormal"]) == ("24 sec", True)


def test_a_panel_with_no_inr_or_no_time_has_no_pair():
    assert the_pairs_of({"metrics": [{"name": "PT", "observed_value": "12 s"}]}) == []
    assert the_pairs_of({"metrics": []}) == []


def test_a_result_that_is_not_a_figure_is_not_a_disagreement():
    panel = _panel(12.5, 1.9)
    panel["metrics"][1]["observed_value"] = "pending"
    time, ratio = the_pairs_of(panel)[0]
    assert not the_pair_disagrees(time, ratio)


def test_a_quoted_time_follows_the_panel_and_a_second_run_settles():
    visit = _visit(_panel(28, 6.2, True, "11-15 sec"), "Labs: INR 6.2, PT 28 sec, aPTT 45 sec")
    patient = {"expected_event_timeline": []}
    assert correct(patient, [visit]) == {"prothrombin times brought to their ratio": 1,
                                         "passages quoting a time restated": 1}
    assert visit["note"]["note"]["objective"] == "Labs: INR 6.2, PT 77.5 sec, aPTT 45 sec"
    assert correct(patient, [visit]) == {}


def test_a_figure_that_is_not_the_time_is_not_restated():
    visit = _visit(_panel(28, 6.2, True, "11-15 sec"), "aPTT 28 sec, INR 6.2")
    correct({"expected_event_timeline": []}, [visit])
    assert visit["note"]["note"]["objective"] == "aPTT 28 sec, INR 6.2"


@lru_cache(maxsize=None)
def _every_panel():
    panels = []
    for charts_file in ("emr.json", "emr_eval.json"):
        for chart in read(DATA_DIR / charts_file).values():
            panels += [panel for visit in chart for panel in visit["lab_results"]]
    return tuple(panels)


def test_no_stored_coagulation_panel_holds_a_time_its_ratio_denies():
    assert [pair for panel in _every_panel() for pair in the_pairs_of(panel)
            if the_pair_disagrees(*pair)] == []


def test_two_draws_that_read_the_same_ratio_are_kept_two_readings():
    from sampling.let_a_prothrombin_time_agree_with_the_ratio_beside_it import the_repeats_kept_apart

    first, second = _panel(12.5, 1.57, True), _panel(12.4, 1.57, True)
    visit = {"metadata": {"event_index": 1}, "lab_results": [first, second], "note": {"note": {"objective": ""}}}
    correct({"expected_event_timeline": []}, [visit])
    times = [panel["metrics"][0]["observed_value"] for panel in visit["lab_results"]]
    assert times == ["19.5 sec", "19 sec"]
    assert the_repeats_kept_apart(visit) == 0
