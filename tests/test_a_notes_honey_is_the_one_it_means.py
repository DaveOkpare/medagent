"""A note's honey is the one it means: the food, or the colour of a crust.

Nine plans stated the patient's own age as the threshold, two recommended honey to an infant on the
ground that the infant was over a year old, and one narrative called a crust its own crust.
"""

import json
import pathlib
import re

from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.let_a_notes_honey_be_the_one_it_means import (
    AS_AN_INFANTS_PLAN_READS,
    AS_THE_CAVEAT_READS,
    AS_THE_CRUST_IS_DESCRIBED,
    CAVEATS_STATING_THE_PATIENTS_OWN_AGE,
    CRUSTS_DESCRIBED_AS_THEIR_OWN_CRUST,
    PLANS_GIVING_IT_TO_AN_INFANT,
    WHEN_HONEY_BECOMES_SAFE_IN_MONTHS,
    WHERE_A_COURSE_IS_NARRATED,
    WHERE_THE_PLAN_IS,
    the_caveat_settled,
    the_crust_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json"),
           "eval": ("patient_eval.json", "emr_eval.json")}
IT_MENTIONS_HONEY = re.compile(r"[^.;\n]{0,110}\bhoney\b[^.;\n]{0,110}", re.I)
A_YEAR_THRESHOLD = re.compile(r"(?:>|over|>=|≥|aged?\s*>?)\s*(\d+)\s*(?:year|yr)", re.I)
IT_WITHHOLDS_HONEY = re.compile(r"not appropriate|not applicable|under 1 year|avoid", re.I)
# The colour of an impetigo crust, which is not the food and carries no age restriction.
IT_DESCRIBES_A_CRUST = re.compile(r"honey[\s\u2011-]*(?:crust|colou?r)", re.I)
MONTHS_IN_A_YEAR = 12
DAYS_PER_YEAR = 365.25


def _cohort(cohort):
    patients_file, emr_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")))


def _age_at(age, encounter):
    offset = (encounter.get("metadata") or {}).get("date_offset")
    days = parse_date_offset_days_ago(offset) if offset else 0
    return age - (days or 0) / DAYS_PER_YEAR


def _every_mention():
    for cohort in COHORTS:
        patients, emr = _cohort(cohort)
        for patient in patients:
            age, mrn = patient.get("age"), str(patient["mrn_no"])
            if not isinstance(age, (int, float)):
                continue
            for encounter in emr.get(mrn) or ():
                for written in ((encounter.get("note") or {}).get("note") or {}).values():
                    if not isinstance(written, str):
                        continue
                    for found in IT_MENTIONS_HONEY.finditer(written):
                        if IT_DESCRIBES_A_CRUST.search(found.group(0)):
                            continue
                        yield mrn, _age_at(age, encounter), found.group(0)


def test_no_caveat_on_honey_states_a_threshold_that_is_not_one_year():
    for mrn, _, clause in _every_mention():
        said = A_YEAR_THRESHOLD.search(clause)
        if said:
            assert int(said.group(1)) == WHEN_HONEY_BECOMES_SAFE_IN_MONTHS / MONTHS_IN_A_YEAR, \
                (mrn, clause)


def test_no_plan_recommends_honey_to_an_infant():
    for mrn, age, clause in _every_mention():
        if age >= WHEN_HONEY_BECOMES_SAFE_IN_MONTHS / MONTHS_IN_A_YEAR:
            continue
        assert IT_WITHHOLDS_HONEY.search(clause), (mrn, round(age, 2), clause)


def test_every_moved_clause_reads_as_measured():
    for row in AS_THE_CAVEAT_READS + AS_AN_INFANTS_PLAN_READS:
        _, emr = _cohort(row.cohort)
        encounter = next(one for one in emr[row.mrn]
                         if (one.get("metadata") or {}).get("event_index") == row.at)
        written = ((encounter.get("note") or {}).get("note") or {})[WHERE_THE_PLAN_IS]
        assert row.instead in written, row.mrn
        assert row.was not in written, row.mrn


def test_an_infants_plan_states_the_restriction_rather_than_the_recommendation():
    for row in AS_AN_INFANTS_PLAN_READS:
        assert IT_WITHHOLDS_HONEY.search(row.instead), row.mrn
        assert not A_YEAR_THRESHOLD.search(row.instead) or "under" in row.instead, row.mrn


def test_a_settled_clause_moves_nothing():
    for row in AS_THE_CAVEAT_READS + AS_AN_INFANTS_PLAN_READS:
        _, emr = _cohort(row.cohort)
        assert the_caveat_settled(emr[row.mrn], row) == 0, row.mrn


def test_a_plan_holding_neither_clause_is_refused():
    import pytest

    row = AS_THE_CAVEAT_READS[0]
    encounters = [{"metadata": {"event_index": row.at},
                   "note": {"note": {WHERE_THE_PLAN_IS: "Rest and warm fluids."}}}]
    with pytest.raises(ValueError):
        the_caveat_settled(encounters, row)


def test_the_restriction_stated_and_applied_is_left_alone():
    """PT000100's plan offers honey "only if >1 year old (not applicable now)" at two months."""
    held = [clause for mrn, _, clause in _every_mention() if mrn == "PT000100"]
    assert any("not applicable" in clause for clause in held)


def test_no_crust_is_described_as_its_own_crust():
    for row in AS_THE_CRUST_IS_DESCRIBED:
        _, emr = _cohort(row.cohort)
        encounter = next(one for one in emr[row.mrn]
                         if (one.get("metadata") or {}).get("event_index") == row.at)
        written = ((encounter.get("note") or {}).get("note") or {})[WHERE_A_COURSE_IS_NARRATED]
        assert row.instead in written, row.mrn
        assert row.was not in written, row.mrn
        assert the_crust_settled(emr[row.mrn], row) == 0, row.mrn


def test_the_census_counts_every_clause():
    assert len(AS_THE_CAVEAT_READS) == CAVEATS_STATING_THE_PATIENTS_OWN_AGE
    assert len(AS_AN_INFANTS_PLAN_READS) == PLANS_GIVING_IT_TO_AN_INFANT
    assert len(AS_THE_CRUST_IS_DESCRIBED) == CRUSTS_DESCRIBED_AS_THEIR_OWN_CRUST
    assert len({(row.mrn, row.at) for row in AS_THE_CAVEAT_READS + AS_AN_INFANTS_PLAN_READS}) == \
        CAVEATS_STATING_THE_PATIENTS_OWN_AGE + PLANS_GIVING_IT_TO_AN_INFANT
