"""Every reference range states the unit of the result it is judged against.

Covers `let_every_range_carry_the_unit_its_result_does`, and carries the audit itself: no range in
either cohort is written as bare limits beside a result that states its unit, and a range reads the
same whichever dash it is written with.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from data.lab_values import BAND, ONE_SIDED, outside_range
from sampling.let_every_range_carry_the_unit_its_result_does import (
    the_limits_without_a_unit, the_range_given_its_unit, the_unit_the_result_carries)

THE_CHARTS = {name: json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
              for name in ("emr", "emr_eval")}
A_NON_BREAKING_HYPHEN = chr(0x2011)
# A range that opens with a limit and then the non-breaking hyphen, as against one that carries the
# hyphen somewhere in its own words.
A_LIMIT_THEN_A_NON_BREAKING_HYPHEN = re.compile(r"^\s*[-+]?\d[\d,]*(?:\.\d+)?\s*" + chr(0x2011))
# A range whose second limit carries a sign, as a base excess's does.
A_SIGNED_BAND = re.compile(r"^\s*[-+]?\d[\d,]*(?:\.\d+)?\s*(?:[-\u2010-\u2014]|to)\s*[-+]\d")


def the_results_of(chart):
    """Every reading in one chart, with the patient and visit it was drawn at."""
    for mrn, events in chart.items():
        for event in events:
            at = (event.get("metadata") or {}).get("event_index")
            for panel in event.get("lab_results") or []:
                for metric in panel.get("metrics") or []:
                    yield mrn, at, metric


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_range_is_bare_beside_a_result_that_states_its_unit(cohort):
    bare = [(mrn, at, metric.get("name"), metric.get("observed_value"),
             metric.get("reference_range"))
            for mrn, at, metric in the_results_of(THE_CHARTS[cohort])
            if the_limits_without_a_unit(metric) is not None
            and the_unit_the_result_carries(metric) is not None]
    assert bare == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_every_range_written_with_a_non_breaking_hyphen_can_be_read(cohort):
    """Only a range whose limits use it. `O-` is a blood group and `<5 mIU/mL (non-pregnant)`
    carries the hyphen in its own words, and neither is a band to read."""
    unreadable = [(mrn, at, metric.get("reference_range"))
                  for mrn, at, metric in the_results_of(THE_CHARTS[cohort])
                  if A_LIMIT_THEN_A_NON_BREAKING_HYPHEN.match(
                      str(metric.get("reference_range") or ""))
                  and BAND.match(str(metric.get("reference_range"))) is None]
    assert unreadable == []


@pytest.mark.parametrize("dash", ["-", chr(0x2010), chr(0x2011), chr(0x2012), chr(0x2013),
                                  chr(0x2014), " to "])
def test_a_range_reads_the_same_whichever_dash_it_is_written_with(dash):
    assert outside_range("150 mmol/L", f"135{dash}145 mmol/L") is True
    assert outside_range("138 mmol/L", f"135{dash}145 mmol/L") is False


@pytest.mark.parametrize("result, abnormal", [
    ("0 mmol/L", False), ("+2 mmol/L", False), ("-2 mmol/L", False),
    ("+3 mmol/L", True), ("-10 mmol/L", True),
])
def test_a_base_excess_is_read_against_a_band_signed_on_both_sides(result, abnormal):
    assert outside_range(result, "-2 to +2 mmol/L") is abnormal


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_signed_band_is_left_unreadable(cohort):
    unreadable = [(mrn, at, metric.get("name"), metric.get("reference_range"))
                  for mrn, at, metric in the_results_of(THE_CHARTS[cohort])
                  if A_SIGNED_BAND.match(str(metric.get("reference_range") or ""))
                  and BAND.match(str(metric.get("reference_range"))) is None]
    assert unreadable == []


@pytest.mark.parametrize("result, unit", [
    ("138 mmol/L", "mmol/L"),
    ("5,800 cells/uL (neutrophils 95%)", "cells/uL"),
    ("0.12 x10^9/L (1%)", "x10^9/L"),
    (">90 mL/min/1.73m2", "mL/min/1.73m2"),
    ("1:160 (rising titer)", None),
    ("7.35", None),
    ("Positive", None),
])
def test_the_unit_a_result_has_to_lend(result, unit):
    assert the_unit_the_result_carries({"observed_value": result}) == unit


@pytest.mark.parametrize("band, limits", [
    ("135-145", "135-145"),
    ("135" + chr(0x2011) + "145", "135" + chr(0x2011) + "145"),
    (">90", ">90"),
    ("135-145 mmol/L", None),
    ("Not stated", None),
])
def test_the_limits_of_a_range_that_states_no_unit(band, limits):
    assert the_limits_without_a_unit({"reference_range": band}) == limits


def test_a_bare_range_takes_the_unit_beside_it():
    reading = {"name": "Sodium", "observed_value": "138 mmol/L", "reference_range": "135-145"}
    assert the_range_given_its_unit(reading)
    assert reading["reference_range"] == "135-145 mmol/L"


def test_a_range_that_already_states_its_unit_is_left_alone():
    assert not the_range_given_its_unit(
        {"name": "Sodium", "observed_value": "138 mmol/L", "reference_range": "135-145 mmol/L"})


def test_a_result_with_no_unit_lends_none():
    reading = {"name": "pH", "observed_value": "7.35", "reference_range": "7.35-7.45"}
    assert not the_range_given_its_unit(reading)
    assert reading["reference_range"] == "7.35-7.45"
