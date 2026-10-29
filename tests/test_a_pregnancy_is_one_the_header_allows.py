"""A pregnancy on a chart is one the record's own header allows.

Covers `let_a_pregnancy_be_one_the_header_allows`: the hundred and twenty-seven visits coding an
incidental pregnancy, the five the arithmetic faults, the three of those the record answers, and
the two it does not.
"""

import json
import pathlib
import re

import pytest

from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.let_a_pregnancy_be_one_the_header_allows import (
    AS_THE_HEADER_SHOULD_READ,
    AS_THE_PREGNANCY_IS_WITHDRAWN,
    A_HEADER_SAYING_SHE_IS_PREGNANT,
    A_PREGNANCY_RUNS_WEEKS,
    DIAGNOSES_WITHDRAWN,
    HEADERS_THE_RECORD_MOVED,
    OF_THOSE_THE_ARITHMETIC_AND_THE_HEADER_AGREE_ON,
    OF_THOSE_THE_ARITHMETIC_FAULTS,
    OF_THOSE_THE_RECORD_ANSWERS,
    VISITS_CODING_AN_INCIDENTAL_PREGNANCY,
    the_visit_at,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORT_FILES = (("patients.json", "emr.json"), ("patient_eval.json", "emr_eval.json"))
A_GESTATION_NAMED = re.compile(r"\((\d{1,2}) ?weeks'? gestation\)")
DAYS_PER_WEEK = 7.0
SHE_IS_NOT_PREGNANT_NOW = "History of prior pregnancy (not currently pregnant or breastfeeding)"
# The records whose own pages answer the arithmetic: an ectopic that ended the pregnancy, and two
# readings at term in a record that says she is breastfeeding after delivery.
THE_RECORD_ANSWERS_FOR = {"PT000371", "PT000502"}
A_COHORT_WORTH_TRUSTING = 1900


def the_cohorts():
    """Every cohort as its patients and their charts."""
    for patient_file, chart_file in COHORT_FILES:
        yield (json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8")),
               json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8")))


def the_visits_coding_an_incidental_pregnancy():
    """Each visit coding an incidental pregnancy, with the weeks it would now be at."""
    for patients, charts in the_cohorts():
        for patient in patients:
            header = str(patient.get("pregnancy_status") or "")
            for visit in charts.get(patient["mrn_no"]) or []:
                metadata = visit.get("metadata") or {}
                for coded in metadata.get("diagnoses") or []:
                    named = A_GESTATION_NAMED.search(str(coded.get("name") or ""))
                    if named is None:
                        continue
                    since = (parse_date_offset_days_ago(
                        str(metadata.get("date_offset") or "")) or 0.0) / DAYS_PER_WEEK
                    yield (patient["mrn_no"], metadata["event_index"], header,
                           int(named.group(1)) + since)


def test_the_audit_reads_the_cohorts_rather_than_finding_none():
    assert sum(len(patients) for patients, _ in the_cohorts()) >= A_COHORT_WORTH_TRUSTING


def test_the_class_is_the_size_the_docstring_states():
    found = list(the_visits_coding_an_incidental_pregnancy())
    assert len(found) == VISITS_CODING_AN_INCIDENTAL_PREGNANCY - DIAGNOSES_WITHDRAWN


def test_no_header_denies_a_pregnancy_the_arithmetic_says_is_still_running():
    """Except where the record itself answers: an ectopic that ended it, a reading at term."""
    faulted = {mrn for mrn, _, header, weeks in the_visits_coding_an_incidental_pregnancy()
               if weeks <= A_PREGNANCY_RUNS_WEEKS and header == SHE_IS_NOT_PREGNANT_NOW}
    assert faulted - THE_RECORD_ANSWERS_FOR == set()


def test_the_records_whose_own_pages_answer_the_arithmetic_are_left_alone():
    answered = {mrn for mrn, _, _, weeks in the_visits_coding_an_incidental_pregnancy()
                if weeks <= A_PREGNANCY_RUNS_WEEKS} & THE_RECORD_ANSWERS_FOR
    assert answered == THE_RECORD_ANSWERS_FOR


def test_the_census_the_docstring_states_adds_up():
    assert (OF_THOSE_THE_ARITHMETIC_AND_THE_HEADER_AGREE_ON + OF_THOSE_THE_ARITHMETIC_FAULTS
            == VISITS_CODING_AN_INCIDENTAL_PREGNANCY)
    assert (OF_THOSE_THE_RECORD_ANSWERS + DIAGNOSES_WITHDRAWN + HEADERS_THE_RECORD_MOVED
            == OF_THOSE_THE_ARITHMETIC_FAULTS)
    assert len(AS_THE_PREGNANCY_IS_WITHDRAWN) == DIAGNOSES_WITHDRAWN
    assert len(AS_THE_HEADER_SHOULD_READ) == HEADERS_THE_RECORD_MOVED


def test_the_withdrawn_pregnancy_is_off_the_visit_that_coded_it():
    charts = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    for row in AS_THE_PREGNANCY_IS_WITHDRAWN:
        visit = the_visit_at(charts.get(row.mrn), row.index)
        names = [str(one.get("name") or "")
                 for one in (visit.get("metadata") or {}).get("diagnoses") or []]
        assert row.diagnosis not in names
        assert names, "the visit still codes what it was there for"


def test_the_withdrawn_pregnancy_was_named_nowhere_else_in_its_record():
    """The phrase is a shared template, so the reading is of that record and not of the corpus."""
    charts = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    patients = {one["mrn_no"]: one for one in
                json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))}
    seeds = json.loads((DATA_DIR / "session_seeds.json").read_text(encoding="utf-8"))
    for row in AS_THE_PREGNANCY_IS_WITHDRAWN:
        for held in (charts.get(row.mrn), patients.get(row.mrn), seeds.get(row.mrn)):
            said = json.dumps(held, ensure_ascii=False).lower()
            assert "gestation" not in said
            assert "incidental" not in said


def test_the_moved_header_says_she_is_pregnant():
    patients = {one["mrn_no"]: one for one in
                json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))}
    for row in AS_THE_HEADER_SHOULD_READ:
        assert patients[row.mrn]["pregnancy_status"] == row.instead
        assert row.instead == A_HEADER_SAYING_SHE_IS_PREGNANT


def test_the_moved_header_belongs_to_the_record_whose_prose_rests_on_it():
    """Three sentences of her admission rest on the gestation, which is why the header moved."""
    charts = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    for row in AS_THE_HEADER_SHOULD_READ:
        said = json.dumps(charts[row.mrn], ensure_ascii=False).lower()
        assert "gestation" in said
        assert "antenatal" in said


def test_a_row_naming_a_visit_the_chart_does_not_hold_is_refused():
    from sampling.let_a_pregnancy_be_one_the_header_allows import _cohort
    assert the_visit_at([], 1) is None
