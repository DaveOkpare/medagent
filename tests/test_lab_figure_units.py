"""Giving back the unit to a lab result recorded as a bare figure."""

import json
import re
from pathlib import Path
from typing import Any, Dict

import pytest

from sampling.let_every_lab_figure_carry_its_unit import (
    A_BARE_FIGURE,
    A_BOUND_THEN_ITS_UNIT,
    A_FIGURE_THEN_ITS_UNIT,
    A_RANGE_THEN_ITS_UNIT,
    CARRIES_NO_UNIT,
    COHORT_FILES,
    THE_NAME_STATES_THE_UNIT,
    every_metric,
    given_its_unit,
    the_unit_for,
    the_unit_in,
    the_units_the_corpus_uses,
)


def metric(name: str, value: str, reference: str = "") -> Dict[str, Any]:
    return {"name": name, "observed_value": value, "reference_range": reference}


def records(*metrics: Dict[str, Any]) -> Dict[str, Any]:
    return {"PT000001": [{"lab_results": [{"panel_name": "p", "metrics": list(metrics)}]}]}


@pytest.mark.parametrize("value", ["586", " 7.35 ", "-2.5", "1.020"])
def test_a_bare_figure_is_recognised(value: str) -> None:
    assert A_BARE_FIGURE.match(value)


@pytest.mark.parametrize("value", ["586 umol/L", "7.4 mmol/L", "Positive", "4.8 x10^9/L"])
def test_a_figure_with_a_unit_is_not_bare(value: str) -> None:
    assert not A_BARE_FIGURE.match(value)


def test_a_range_names_its_unit_only_after_both_figures() -> None:
    assert the_unit_in("44-97 umol/L", A_RANGE_THEN_ITS_UNIT) == "umol/L"
    assert the_unit_in("0.6-1.2 mg/dL", A_RANGE_THEN_ITS_UNIT) == "mg/dL"


def test_a_range_with_no_unit_names_none() -> None:
    """"3.5-5.0" must not read as 3.5 measured in units of "0"."""
    assert the_unit_in("3.5-5.0", A_RANGE_THEN_ITS_UNIT) is None
    assert the_unit_in("44-97", A_RANGE_THEN_ITS_UNIT) is None
    assert the_unit_in("135‑145", A_RANGE_THEN_ITS_UNIT) is None


def test_a_bound_names_its_unit() -> None:
    assert the_unit_in(">90 mL/min/1.73m2", A_BOUND_THEN_ITS_UNIT) == "mL/min/1.73m2"
    assert the_unit_in("<0.6", A_BOUND_THEN_ITS_UNIT) is None


def test_a_value_names_its_own_unit() -> None:
    assert the_unit_in("586 umol/L", A_FIGURE_THEN_ITS_UNIT) == "umol/L"
    assert the_unit_in("4.8 x10^9/L (60 %)", A_FIGURE_THEN_ITS_UNIT) == "x10^9/L (60 %)"
    assert the_unit_in("586", A_FIGURE_THEN_ITS_UNIT) is None


@pytest.mark.parametrize("name", [
    "pH", "pH (venous)", "Venous pH", "Specific Gravity", "Urine Specific Gravity", "INR",
    "PT/INR", "International Normalised Ratio", "Anion Gap", "Neutrophil-lymphocyte ratio",
    "Reticulocyte index", "Glasgow coma score",
])
def test_a_dimensionless_test_is_left_bare(name: str) -> None:
    assert CARRIES_NO_UNIT.search(name)
    assert the_unit_for(metric(name, "1.2", "0.8-1.2"), {}, {}) is None


@pytest.mark.parametrize("name", [
    "Sodium (mmol/L)", "Creatinine (mg/dL)", "eGFR (mL/min/1.73m2)", "Platelets (x10^9/L)",
    "aPTT (seconds)", "Parasite count per µL",
])
def test_a_test_naming_its_own_unit_is_left_bare(name: str) -> None:
    assert THE_NAME_STATES_THE_UNIT.search(name)
    assert the_unit_for(metric(name, "138", "135-145"), {}, {}) is None


@pytest.mark.parametrize("name", ["Sodium", "Creatinine", "Bicarbonate", "Mean Cell Volume"])
def test_a_test_that_needs_a_unit_is_not_left_bare(name: str) -> None:
    assert not CARRIES_NO_UNIT.search(name)
    assert not THE_NAME_STATES_THE_UNIT.search(name)


def test_the_unit_comes_from_the_results_own_reference_range_first() -> None:
    by_scale = {("Creatinine", "44-97"): "wrong"}
    assert the_unit_for(metric("Creatinine", "586", "44-97 umol/L"), by_scale, {}) == "umol/L"


def test_the_unit_comes_from_another_result_on_the_same_scale() -> None:
    corpus = records(metric("Creatinine", "88 µmol/L", "44-97"),
                     metric("Creatinine", "586", "44‑97"))
    by_scale, by_test = the_units_the_corpus_uses((corpus,))
    assert the_unit_for(metric("Creatinine", "586", "44-97"), by_scale, by_test) == "µmol/L"


def test_a_scale_is_recognised_however_its_range_is_punctuated() -> None:
    corpus = records(metric("Creatinine", "88 µmol/L", "44 - 97 umol/L"))
    by_scale, _ = the_units_the_corpus_uses((corpus,))
    assert by_scale[("Creatinine", "44-97")] == "µmol/L"


def test_the_unit_falls_back_to_the_one_the_corpus_uses_for_the_test() -> None:
    corpus = records(metric("Ferritin", "40 ng/mL", "30-400 ng/mL"))
    by_scale, by_test = the_units_the_corpus_uses((corpus,))
    assert the_unit_for(metric("Ferritin", "55", "nothing like a range"),
                        by_scale, by_test) == "ng/mL"


@pytest.mark.parametrize("name,unit", [
    ("FiO2", "%"), ("FiO₂", "%"), ("Units requested", "units"), ("Cl-", "mmol/L"),
    ("K+", "mmol/L"),
])
def test_the_few_the_corpus_never_names_are_named_outright(name: str, unit: str) -> None:
    assert the_unit_for(metric(name, "21", "Not stated"), {}, {}) == unit


def test_the_unit_is_written_onto_the_value() -> None:
    given = metric("Creatinine", "586", "44-97 umol/L")
    assert given_its_unit(given, {}, {}) == "umol/L"
    assert given["observed_value"] == "586 umol/L"


def test_a_value_that_already_has_a_unit_is_left_alone() -> None:
    given = metric("Creatinine", "586 umol/L", "44-97 umol/L")
    assert given_its_unit(given, {}, {}) is None
    assert given["observed_value"] == "586 umol/L"


def test_writing_it_twice_changes_nothing_the_second_time() -> None:
    given = metric("Creatinine", "586", "44-97 umol/L")
    assert given_its_unit(given, {}, {})
    assert given_its_unit(given, {}, {}) is None


def test_the_table_is_read_before_anything_is_written() -> None:
    """A figure given a unit on this run must not teach the next figure a unit learned from itself."""
    corpus = records(metric("Novel", "5", "1-9"), metric("Novel", "7", "1-9"))
    by_scale, by_test = the_units_the_corpus_uses((corpus,))
    assert ("Novel", "1-9") not in by_scale
    assert "Novel" not in by_test


def test_no_lab_figure_in_the_corpus_still_needs_a_unit() -> None:
    loaded = {name: json.loads(Path(f"src/data/{name}").read_text()) for name in COHORT_FILES}
    by_scale, by_test = the_units_the_corpus_uses(tuple(loaded.values()))
    needing = []
    for emr in loaded.values():
        for found in every_metric(emr):
            if not A_BARE_FIGURE.match(str(found.get("observed_value") or "")):
                continue
            name = str(found.get("name") or "").strip()
            if CARRIES_NO_UNIT.search(name) or THE_NAME_STATES_THE_UNIT.search(name):
                continue
            if the_unit_for(found, by_scale, by_test) is None:
                needing.append(name)
    assert not needing, sorted(set(needing))


def test_the_creatinine_that_made_a_filtration_rate_look_wrong_now_reads_in_micromoles() -> None:
    held = json.loads(Path("src/data/emr_eval.json").read_text())["EV000010"]
    values = {str(found.get("observed_value")) for encounter in held
              for panel in encounter.get("lab_results") or []
              for found in panel.get("metrics") or []
              if str(found.get("name")) == "Creatinine" and "586" in str(found.get("observed_value"))}
    assert values and all(re.search(r"mol/L", value) for value in values), values
