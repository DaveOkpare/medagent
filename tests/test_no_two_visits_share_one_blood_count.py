"""No two visits report the same blood count, and the eval cohort keeps its own.

One hundred and eighty-two blood counts were reported line for line at more than one visit,
fifty-six of them across the train and eval cohorts. Two hundred and seventeen counts were redrawn,
each with the salt raised until it landed on a count no visit in either cohort holds.
"""

import copy
import json
import pathlib
from collections import defaultdict

from data.lab_values import outside_range
from sampling.draw_the_blood_count_from_its_parts import A_BLOOD_COUNT, the_lines_of
from sampling.let_no_two_visits_share_one_blood_count import (
    AVisitsCount,
    COUNTS_SHARED_BY_MORE_THAN_ONE_VISIT,
    ENOUGH_LINES_TO_IDENTIFY_A_COUNT,
    OF_THOSE_SHARED_ACROSS_THE_COHORTS,
    THE_COHORT_THAT_KEEPS_ITS_COUNT,
    the_count_that_moves,
    the_flags_settled,
    the_signature_of,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json"),
           "eval": ("patient_eval.json", "emr_eval.json")}


def _cohort(cohort):
    patients_file, emr_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")))


def _the_signatures():
    """Every blood count's identifying lines, and the cohorts reporting it."""
    held = defaultdict(list)
    for cohort in COHORTS:
        _, emr = _cohort(cohort)
        for mrn, encounters in emr.items():
            for encounter in encounters:
                for panel in encounter.get("lab_results") or ():
                    if not A_BLOOD_COUNT.search(str(panel.get("panel_name") or "")):
                        continue
                    signature = the_signature_of(panel.get("metrics") or [])
                    if signature is not None:
                        held[signature].append((cohort, mrn))
    return held


def test_no_two_visits_report_the_same_blood_count():
    shared = {k: v for k, v in _the_signatures().items() if len(v) > 1}
    assert shared == {}


def test_no_blood_count_is_shared_across_the_cohorts():
    held = _the_signatures()
    crossing = [v for v in held.values() if len({one[0] for one in v}) > 1]
    assert crossing == []


def test_the_class_the_docstring_counted_is_what_it_says():
    assert COUNTS_SHARED_BY_MORE_THAN_ONE_VISIT == 182
    assert OF_THOSE_SHARED_ACROSS_THE_COHORTS == 56


def test_every_metric_still_agrees_with_its_own_reference_range():
    # The machinery that writes a figure does not touch the flag beside it, and a redrawn
    # haematocrit can cross its range.
    for cohort in COHORTS:
        _, emr = _cohort(cohort)
        for mrn, encounters in emr.items():
            for encounter in encounters:
                for panel in encounter.get("lab_results") or ():
                    for metric in panel.get("metrics") or ():
                        abnormal = outside_range(metric.get("observed_value"),
                                                 metric.get("reference_range"))
                        if abnormal is None:
                            continue
                        assert abnormal == bool(metric.get("is_abnormal")), (
                            f"{mrn} {metric.get('name')}")


def test_every_blood_count_still_satisfies_its_own_arithmetic():
    for cohort in COHORTS:
        _, emr = _cohort(cohort)
        for mrn, encounters in emr.items():
            for encounter in encounters:
                for panel in encounter.get("lab_results") or ():
                    if not A_BLOOD_COUNT.search(str(panel.get("panel_name") or "")):
                        continue
                    lines = the_lines_of(panel.get("metrics") or [])
                    if not {"haemoglobin", "haematocrit", "concentration"} <= set(lines):
                        continue
                    implied = lines["haemoglobin"].figure * 100.0 / lines["concentration"].figure
                    assert abs(implied - lines["haematocrit"].figure) <= 0.6, (
                        f"{mrn}: {implied:.2f} against {lines['haematocrit'].figure}")


def test_the_eval_visit_is_the_one_that_stays():
    shared = (AVisitsCount("main", "PT000001", 1, 0),
              AVisitsCount("eval", "EV000001", 2, 0))
    assert the_count_that_moves(shared) == [AVisitsCount("main", "PT000001", 1, 0)]


def test_within_one_cohort_the_earliest_stays():
    shared = (AVisitsCount("main", "PT000009", 4, 0),
              AVisitsCount("main", "PT000002", 7, 0))
    assert the_count_that_moves(shared) == [AVisitsCount("main", "PT000009", 4, 0)]


def test_a_panel_with_too_few_lines_is_not_compared():
    assert the_signature_of([{"name": "Haemoglobin", "observed_value": "12 g/dL"}]) is None
    assert the_signature_of([]) is None


def test_a_panel_with_enough_lines_is_compared():
    metrics = [{"name": "Haemoglobin", "observed_value": "12 g/dL"},
               {"name": "Haematocrit", "observed_value": "36 %"},
               {"name": "Red Blood Cell Count", "observed_value": "4.2 x10^12/L"},
               {"name": "Mean Cell Volume", "observed_value": "86 fL"}]
    signature = the_signature_of(metrics)
    assert signature is not None
    assert len(signature) >= ENOUGH_LINES_TO_IDENTIFY_A_COUNT


def test_the_same_panel_gives_the_same_signature():
    metrics = [{"name": "Haemoglobin", "observed_value": "12 g/dL"},
               {"name": "Haematocrit", "observed_value": "36 %"},
               {"name": "Red Blood Cell Count", "observed_value": "4.2 x10^12/L"},
               {"name": "Mean Cell Volume", "observed_value": "86 fL"}]
    assert the_signature_of(metrics) == the_signature_of(copy.deepcopy(metrics))


def test_a_flag_that_already_agrees_is_left_alone():
    metrics = [{"name": "Haemoglobin", "observed_value": "12 g/dL",
                "reference_range": "11-15 g/dL", "is_abnormal": False}]
    assert the_flags_settled(metrics) == 0


def test_a_flag_that_disagrees_moves_once():
    metrics = [{"name": "Haemoglobin", "observed_value": "9 g/dL",
                "reference_range": "11-15 g/dL", "is_abnormal": False}]
    assert the_flags_settled(metrics) == 1
    assert metrics[0]["is_abnormal"] is True
    assert the_flags_settled(metrics) == 0


def test_a_metric_with_no_readable_range_is_left_alone():
    metrics = [{"name": "Haemoglobin", "observed_value": "12 g/dL", "is_abnormal": True}]
    assert the_flags_settled(metrics) == 0
    assert metrics[0]["is_abnormal"] is True


def test_the_cohort_that_keeps_its_count_is_the_held_out_one():
    assert THE_COHORT_THAT_KEEPS_ITS_COUNT == "eval"
