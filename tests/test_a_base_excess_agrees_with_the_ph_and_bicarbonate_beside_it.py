"""A base excess agrees with the pH and the bicarbonate beside it.

Covers `let_a_base_excess_agree_with_the_ph_and_bicarbonate_beside_it`.
"""

from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from data.corpus_files import read
from sampling.let_a_base_excess_agree_with_the_ph_and_bicarbonate_beside_it import (
    WHAT_A_BASE_EXCESS_MAY_DIFFER_BY, correct, the_base_excess_of, the_base_excess_written,
    the_panel_settled)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"


def _gas(ph, bicarbonate, excess, flag=False):
    return {"panel_name": "Arterial Blood Gas", "metrics": [
        {"name": "pH", "observed_value": str(ph), "reference_range": "7.35-7.45", "is_abnormal": True},
        {"name": "HCO3", "observed_value": f"{bicarbonate} mmol/L", "reference_range": "22-26 mmol/L", "is_abnormal": True},
        {"name": "Base excess", "observed_value": f"{excess} mmol/L", "reference_range": "-2 to +2 mmol/L",
         "is_abnormal": flag}]}


def _excess(panel):
    return panel["metrics"][2]


def test_a_normal_gas_has_a_base_excess_of_nothing():
    assert abs(the_base_excess_of(7.40, 24.4)) < 1e-9


def test_a_deep_acidosis_has_a_deep_deficit():
    assert round(the_base_excess_of(6.88, 10.1)) == -20


def test_a_base_excess_the_pair_denies_is_recomputed_and_flagged():
    panel = _gas(6.88, 10.1, -1)
    assert the_panel_settled(panel) == 1
    assert (_excess(panel)["observed_value"], _excess(panel)["is_abnormal"]) == ("-20 mmol/L", True)


def test_a_base_excess_within_the_margin_is_left_alone():
    panel = _gas(7.19, 20.6, -8)
    assert the_panel_settled(panel) == 0
    assert _excess(panel)["observed_value"] == "-8 mmol/L"


def test_a_margin_is_the_margin_the_module_names():
    assert abs(the_base_excess_of(7.19, 20.6) - -8) < WHAT_A_BASE_EXCESS_MAY_DIFFER_BY


def test_a_result_written_with_a_decimal_and_a_plus_keeps_both():
    assert the_base_excess_written("-17.4 mmol/L", -25.5) == "-25.5 mmol/L"
    assert the_base_excess_written("+2 mmol/L", 3.2) == "+3 mmol/L"
    assert the_base_excess_written("2 mmol/L", 3.2) == "3 mmol/L"


def test_a_panel_with_no_base_excess_is_not_that_gas():
    panel = _gas(6.88, 10.1, -1)
    panel["metrics"].pop()
    assert the_panel_settled(panel) == 0


def test_a_result_that_is_not_a_figure_is_left_alone():
    panel = _gas(6.88, 10.1, "not reported")
    assert the_panel_settled(panel) == 0


def test_a_second_run_changes_nothing():
    visit = {"metadata": {"event_index": 1}, "lab_results": [_gas(7.05, 13.3, -1)]}
    assert correct({}, [visit]) == {"base excesses recomputed": 1}
    assert correct({}, [visit]) == {}


@lru_cache(maxsize=None)
def _every_panel():
    panels = []
    for charts_file in ("emr.json", "emr_eval.json"):
        for chart in read(DATA_DIR / charts_file).values():
            panels += [panel for visit in chart for panel in visit["lab_results"]]
    return tuple(panels)


def test_no_stored_gas_holds_a_base_excess_its_ph_and_bicarbonate_deny():
    assert [panel for panel in _every_panel() if the_panel_settled(deepcopy(panel))] == []
