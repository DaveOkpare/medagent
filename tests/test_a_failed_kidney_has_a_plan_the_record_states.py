"""A kidney that has failed has a plan the record actually states.

Twelve records carried a settled failure and said nothing about it. Eleven gained the decision as
a comorbidity line, because not one of them holds a visit whose own reason is the kidney; the
twelfth was a different fault and gained the illness its list never named.
"""

import json
import pathlib

from sampling.let_a_failed_kidney_have_a_plan_the_record_states import (
    AS_THE_DECISION_READS,
    A_FAILED_KIDNEY,
    A_SETTLED_FAILURE_RUNS_FOR_DAYS,
    THE_NEPHRITIS_THE_LIST_OWES,
    WHOSE_NEPHRITIS_IS_UNNAMED,
    it_holds_a_settled_failure,
    the_records_that_say_nothing_about_it,
    the_rates_in,
    the_visits_whose_reason_is_the_kidney,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json"),
           "eval": ("patient_eval.json", "emr_eval.json")}
# The one record left silent, and why: its kidney failed four months ago, which is not yet a
# settled failure, and what it was missing was the illness rather than the plan.
WHOSE_FAILURE_IS_TOO_NEW_TO_PLAN_FOR = {WHOSE_NEPHRITIS_IS_UNNAMED}


def _cohort(cohort):
    patients_file, emr_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")))


def test_no_record_with_a_settled_failure_says_nothing_about_it():
    silent = set()
    for cohort in COHORTS:
        patients, emr = _cohort(cohort)
        silent |= set(the_records_that_say_nothing_about_it(patients, emr))
    assert silent <= WHOSE_FAILURE_IS_TOO_NEW_TO_PLAN_FOR, silent


def test_every_decision_now_reads_the_way_it_was_asked_to():
    for row in AS_THE_DECISION_READS:
        _, emr = _cohort(row.cohort)
        visit = next(one for one in emr[row.mrn]
                     if one["metadata"]["event_index"] == row.at)
        written = str(visit["note"]["note"]["assessment"])
        assert row.decision.strip() in written, (row.mrn, row.at)
        assert row.after in written, (row.mrn, row.at)


def test_each_decision_follows_the_sentence_it_was_written_after():
    for row in AS_THE_DECISION_READS:
        _, emr = _cohort(row.cohort)
        visit = next(one for one in emr[row.mrn]
                     if one["metadata"]["event_index"] == row.at)
        written = str(visit["note"]["note"]["assessment"])
        assert written.index(row.after) < written.index(row.decision.strip())


def test_no_two_decisions_are_the_same_sentence():
    """Written from each patient's circumstances, not from one template."""
    assert len({row.decision for row in AS_THE_DECISION_READS}) == len(AS_THE_DECISION_READS)


def test_every_decision_sits_on_a_visit_that_codes_the_failure():
    for row in AS_THE_DECISION_READS:
        _, emr = _cohort(row.cohort)
        visit = next(one for one in emr[row.mrn]
                     if one["metadata"]["event_index"] == row.at)
        coded = " ".join(str(one.get("name")) for one in visit["metadata"]["diagnoses"] or ())
        assert "kidney" in coded.lower(), (row.mrn, row.at, coded)


# The one record of the twelve that holds a kidney-reason visit at all, and it is an acute
# pyelonephritis rather than a review of the failure.
WHOSE_ONE_KIDNEY_VISIT_IS_AN_INFECTION = "PT000175"


def test_almost_none_of_the_records_holds_a_visit_whose_reason_is_the_kidney():
    """The finding that decided where the decision had to go."""
    for row in AS_THE_DECISION_READS:
        _, emr = _cohort(row.cohort)
        held = the_visits_whose_reason_is_the_kidney(emr[row.mrn])
        if row.mrn == WHOSE_ONE_KIDNEY_VISIT_IS_AN_INFECTION:
            assert len(held) == 1, row.mrn
            continue
        assert held == [], row.mrn


def test_the_record_whose_nephritis_was_unnamed_now_names_it():
    patients, _ = _cohort("main")
    held = next(one for one in patients
                if str(one["mrn_no"]) == WHOSE_NEPHRITIS_IS_UNNAMED)
    assert THE_NEPHRITIS_THE_LIST_OWES in held["medical_conditions"]


def _a_visit(offset, at, rate=None):
    panels = ([{"panel_name": "Renal", "metrics": [
        {"name": "Estimated Glomerular Filtration Rate",
         "observed_value": f"{rate} mL/min/1.73m2"}]}] if rate is not None else [])
    return {"metadata": {"date_offset": offset, "event_index": at, "mrn_no": "PT000000"},
            "lab_results": panels}


def test_a_visit_reports_the_rates_its_panels_hold():
    assert the_rates_in(_a_visit("-1 days", 1, 12)) == [12.0]
    assert the_rates_in(_a_visit("-1 days", 1)) == []


def test_three_readings_a_year_apart_are_a_settled_failure():
    assert it_holds_a_settled_failure([_a_visit("-500 days", 1, 12),
                                       _a_visit("-300 days", 2, 11),
                                       _a_visit("-100 days", 3, 10)])


def test_two_readings_are_not_a_settled_failure():
    assert not it_holds_a_settled_failure([_a_visit("-500 days", 1, 12),
                                           _a_visit("-100 days", 2, 11)])


def test_three_readings_inside_a_year_are_not_a_settled_failure():
    assert not it_holds_a_settled_failure([_a_visit("-200 days", 1, 12),
                                           _a_visit("-150 days", 2, 11),
                                           _a_visit("-100 days", 3, 10)])


def test_a_working_kidney_between_them_is_an_injury_twice():
    assert not it_holds_a_settled_failure([_a_visit("-500 days", 1, 12),
                                           _a_visit("-300 days", 2, 95),
                                           _a_visit("-100 days", 3, 10),
                                           _a_visit("-50 days", 4, 11)])


def test_the_thresholds_are_the_ones_the_docstring_states():
    assert A_FAILED_KIDNEY == 15.0
    assert A_SETTLED_FAILURE_RUNS_FOR_DAYS == 365
