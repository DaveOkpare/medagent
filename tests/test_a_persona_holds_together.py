"""No record's persona fields contradict each other.

Covers `let_a_persona_hold_together`, and carries the audit itself: in neither cohort does
`audit_persona_realism` fault a record's household against its age, its marital status against its
age, or its occupation against the education recorded behind it.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.audit_persona_realism import check_age_marital_status, check_household_age
from sampling.let_a_persona_hold_together import (
    AS_THE_PERSONA_HOLDS_TOGETHER, COHORT_FILES, holds_together)

THE_RECORDS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
               for cohort, filename in COHORT_FILES.items()}
A_RECORD_WORTH_TRUSTING = {"train": 1400, "eval": 400}
A_SECONDARY_SCHOOL_STUDENT = "Secondary school student"
# What a tertiary education rules out: being a student at the school it comes after.
AN_EDUCATION_AFTER_SCHOOL = "Tertiary"


@pytest.mark.parametrize("cohort", sorted(THE_RECORDS))
def test_the_audit_reads_the_records_rather_than_finding_none(cohort):
    assert len(THE_RECORDS[cohort]) >= A_RECORD_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_RECORDS))
def test_no_childs_household_implies_a_spouse(cohort):
    faulted = [(patient["mrn_no"], fault) for patient in THE_RECORDS[cohort]
               for fault in [check_household_age(
                   float(patient.get("age") or 0),
                   str((patient.get("sociocultural") or {}).get("household_structure") or ""))]
               if fault]
    assert faulted == []


@pytest.mark.parametrize("cohort", sorted(THE_RECORDS))
def test_no_childs_marital_status_is_faulted(cohort):
    faulted = [(patient["mrn_no"], fault) for patient in THE_RECORDS[cohort]
               for fault in [check_age_marital_status(
                   float(patient.get("age") or 0), str(patient.get("marital_status") or ""))]
               if fault]
    assert faulted == []


@pytest.mark.parametrize("cohort", sorted(THE_RECORDS))
def test_no_secondary_school_student_already_has_a_tertiary_education(cohort):
    both = [patient["mrn_no"] for patient in THE_RECORDS[cohort]
            if str(patient.get("occupation") or "") == A_SECONDARY_SCHOOL_STUDENT
            and AN_EDUCATION_AFTER_SCHOOL
            in str((patient.get("sociocultural") or {}).get("education_level") or "")]
    assert both == []


@pytest.mark.parametrize("cohort", sorted(AS_THE_PERSONA_HOLDS_TOGETHER))
def test_every_measured_record_already_holds_together(cohort):
    by_record = {patient["mrn_no"]: patient for patient in THE_RECORDS[cohort]}
    assert all(holds_together(by_record[row.mrn], row) is False
               for row in AS_THE_PERSONA_HOLDS_TOGETHER[cohort])


@pytest.mark.parametrize("said", ["Single", "single", "Single (minor)",
                                  "Not applicable (child)", "N/A"])
def test_a_child_said_to_be_unmarried_is_not_faulted(said):
    assert check_age_marital_status(7, said) is None


@pytest.mark.parametrize("said", ["Married", "Widowed", "Divorced", "Cohabiting"])
def test_a_child_said_to_be_married_is_faulted(said):
    assert check_age_marital_status(7, said) is not None


def test_an_adults_marital_status_is_never_faulted_for_their_age():
    assert check_age_marital_status(34, "Married") is None


def test_a_field_recording_neither_reading_is_refused():
    row = AS_THE_PERSONA_HOLDS_TOGETHER["train"][0]
    patient = {"sociocultural": {row.field: "Lives alone"}}
    with pytest.raises(ValueError, match="records household_structure"):
        holds_together(patient, row)


def test_a_field_inside_the_sociocultural_block_is_written_there():
    row = AS_THE_PERSONA_HOLDS_TOGETHER["train"][0]
    patient = {"sociocultural": {row.field: row.was}}
    assert holds_together(patient, row) is True
    assert patient["sociocultural"][row.field] == row.instead


def test_a_field_at_the_top_of_a_record_is_written_there():
    row = next(one for one in AS_THE_PERSONA_HOLDS_TOGETHER["train"] if one.inside is None)
    patient = {row.field: row.was}
    assert holds_together(patient, row) is True
    assert patient[row.field] == row.instead
