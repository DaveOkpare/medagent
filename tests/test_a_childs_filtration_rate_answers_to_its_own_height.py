"""A child's filtration rate is computed from the height their own chart records.

Thirteen panels in three records reported Schwartz's rate on the median height for the age in the
header, implying a constant of 51 to 57 rather than 36.5.
"""

import json
import pathlib

import clinical_rules as viewer_rules
from data.lab_values import outside_range
from data.paediatric_reference import ADULT_FROM_AGE, SCHWARTZ_CONSTANT, filtration_rate
from sampling.let_a_childs_filtration_rate_answer_to_its_own_height import (
    IT_IS_A_FILTRATION_RATE,
    PANELS_SCALED_FROM_ANOTHER_HEIGHT,
    RECORDS_THEY_SIT_IN,
    THE_LARGEST_CONSTANT_IN_USE,
    the_constant_implied,
    the_creatinine_of,
    the_figure_in,
    the_rate_settled,
    the_rates_scaled_from_another_height,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json"),
           "eval": ("patient_eval.json", "emr_eval.json")}
# The three records the drift sat in, which is where a rate should now be Schwartz exactly.
WHOSE_RATES_MOVED = ("PT000521", "PT000553", "EV000187")
WHAT_ROUNDING_TO_A_WHOLE_RATE_ALLOWS = 1.0


def _cohort(cohort):
    patients_file, emr_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")))


def _children():
    for cohort in COHORTS:
        patients, emr = _cohort(cohort)
        for patient in patients:
            age, mrn = patient.get("age"), str(patient["mrn_no"])
            if isinstance(age, (int, float)) and age < ADULT_FROM_AGE and mrn in emr:
                yield mrn, age, emr[mrn]


def test_no_childs_rate_is_scaled_from_a_height_its_chart_does_not_hold():
    for mrn, age, encounters in _children():
        assert not list(the_rates_scaled_from_another_height(encounters, age)), mrn


def test_every_moved_rate_is_schwartz_on_its_own_panel():
    moved = 0
    for mrn, _, encounters in _children():
        if mrn not in WHOSE_RATES_MOVED:
            continue
        for encounter in encounters:
            height = (encounter.get("vitals") or {}).get("height_cm")
            for panel in encounter.get("lab_results") or ():
                creatinine = the_creatinine_of(panel)
                if not creatinine or not height:
                    continue
                for metric in panel.get("metrics") or ():
                    if not IT_IS_A_FILTRATION_RATE.search(str(metric.get("name") or "")):
                        continue
                    held = the_figure_in(str(metric.get("observed_value") or ""))
                    wanted = filtration_rate(creatinine, height)
                    assert abs(held - wanted) <= WHAT_ROUNDING_TO_A_WHOLE_RATE_ALLOWS, \
                        (mrn, held, wanted)
                    moved += 1
    assert moved == PANELS_SCALED_FROM_ANOTHER_HEIGHT


def test_every_moved_rate_is_flagged_against_its_own_band():
    for mrn, _, encounters in _children():
        if mrn not in WHOSE_RATES_MOVED:
            continue
        for encounter in encounters:
            for panel in encounter.get("lab_results") or ():
                for metric in panel.get("metrics") or ():
                    if not IT_IS_A_FILTRATION_RATE.search(str(metric.get("name") or "")):
                        continue
                    assert bool(metric.get("is_abnormal")) == \
                        outside_range(str(metric["observed_value"]),
                                      str(metric["reference_range"])), mrn


def test_a_rate_at_the_reported_ceiling_is_left_alone():
    """PT000160 holds 120 against five falling creatinines, which is a ceiling, not a computation."""
    encounters = [{"vitals": {"height_cm": 70.1},
                   "lab_results": [{"metrics": [
                       {"name": "Creatinine", "observed_value": "30 µmol/L",
                        "reference_range": "<70 µmol/L"},
                       {"name": "Estimated Glomerular Filtration Rate",
                        "observed_value": f"{viewer_rules.THE_HIGHEST_RATE_REPORTED:g} "
                                          "ml/min/1.73m2",
                        "reference_range": ">90 ml/min/1.73m2"}]}]}]
    assert not list(the_rates_scaled_from_another_height(encounters, 1.58))


def test_a_rate_on_the_other_published_constant_is_left_alone():
    """Counahan and Barratt's constant is in use in a dozen records and is not a drift."""
    height, creatinine = 69.5, 35.0
    rate = THE_LARGEST_CONSTANT_IN_USE * height / creatinine
    encounters = [{"vitals": {"height_cm": height},
                   "lab_results": [{"metrics": [
                       {"name": "Creatinine", "observed_value": f"{creatinine:g} µmol/L",
                        "reference_range": "14-35 umol/L"},
                       {"name": "Estimated Glomerular Filtration Rate",
                        "observed_value": f"{rate:.0f} mL/min/1.73m2",
                        "reference_range": ">90 mL/min/1.73m2"}]}]}]
    assert not list(the_rates_scaled_from_another_height(encounters, 1.77))


def test_an_adults_rate_is_not_read_on_a_childs_equation():
    encounters = [{"vitals": {"height_cm": 171.0},
                   "lab_results": [{"metrics": [
                       {"name": "Creatinine", "observed_value": "300 µmol/L",
                        "reference_range": "60-110 umol/L"},
                       {"name": "eGFR", "observed_value": "18 mL/min/1.73m2",
                        "reference_range": ">90 mL/min/1.73m2"}]}]}]
    assert not list(the_rates_scaled_from_another_height(encounters, ADULT_FROM_AGE))


def test_the_constant_a_schwartz_rate_implies_is_schwartzs():
    assert the_constant_implied(filtration_rate(50.0, 100.0), 50.0, 100.0) == SCHWARTZ_CONSTANT


def test_a_settled_rate_moves_nothing():
    metric = {"name": "eGFR", "observed_value": "42 mL/min/1.73m2",
              "reference_range": ">90 mL/min/1.73m2", "is_abnormal": True}
    assert the_rate_settled(metric, 41.6) == 0


def test_a_rate_with_no_figure_is_left_alone():
    metric = {"name": "eGFR", "observed_value": "Not stated",
              "reference_range": ">90 mL/min/1.73m2", "is_abnormal": False}
    assert the_rate_settled(metric, 41.6) == 0
    assert metric["observed_value"] == "Not stated"


def test_the_census_counts_the_records():
    assert len(WHOSE_RATES_MOVED) == RECORDS_THEY_SIT_IN
