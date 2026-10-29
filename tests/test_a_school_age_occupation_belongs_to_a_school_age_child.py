"""No persona goes to a school their age does not admit them to.

Covers `let_a_school_age_occupation_belong_to_a_school_age_child`, and carries the audit itself: in
neither cohort does a record hold a school occupation outside the ages that school belongs to.

It also pins the three demographic readings that were faulting correct records. A category boundary
is read at the age the record states as well as at the age the session happened at, because the
record states whole years and a session months back is only known to within one of them. A
life-limiting condition's age ceiling is a ceiling and not a median, so the corpus's three older
sickle cell patients are not contradictions. And a school occupation's upper bound allows the
over-age enrolment that is routine across this corpus's countries.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.audit_persona_realism import _THE_AGES_A_SCHOOL_BELONGS_TO, check_age_occupation
from sampling.audit_session_seeds import _demographic_issue_at_either_age
from sampling.conversation import category_condition_demographic_issue as check_category_demographics
from sampling.let_a_school_age_occupation_belong_to_a_school_age_child import (
    AS_THE_OCCUPATION_FITS_THE_AGE, RECORD_FILES, WHERE_THE_OCCUPATION_IS, fitted)

THE_RECORDS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
               for cohort, filename in RECORD_FILES.items()}
A_RECORD_WORTH_TRUSTING = {"train": 1400, "eval": 400}
GERIATRIC = "Geriatric & Elderly Care"
A_YEAR_IN_DAYS = 365.25


@pytest.mark.parametrize("cohort", sorted(THE_RECORDS))
def test_the_audit_reads_the_records_rather_than_finding_none(cohort):
    assert len(THE_RECORDS[cohort]) >= A_RECORD_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_RECORDS))
def test_no_persona_goes_to_a_school_their_age_does_not_admit(cohort):
    faulted = [(patient["mrn_no"], patient.get("age"), fault)
               for patient in THE_RECORDS[cohort]
               for fault in [check_age_occupation(float(patient.get("age") or 0),
                                                  str(patient.get(WHERE_THE_OCCUPATION_IS) or ""))]
               if fault]
    assert faulted == []


@pytest.mark.parametrize("cohort", sorted(AS_THE_OCCUPATION_FITS_THE_AGE))
def test_every_measured_persona_already_fits_its_age(cohort):
    by_record = {one["mrn_no"]: one for one in THE_RECORDS[cohort]}
    assert all(fitted(by_record[row.mrn], row) is False
               for row in AS_THE_OCCUPATION_FITS_THE_AGE[cohort])


def test_an_occupation_is_written_once_and_then_left_alone():
    row = AS_THE_OCCUPATION_FITS_THE_AGE["train"][0]
    patient = {"age": row.age, WHERE_THE_OCCUPATION_IS: row.was}
    assert fitted(patient, row) is True
    assert patient[WHERE_THE_OCCUPATION_IS] == row.instead
    assert fitted(patient, row) is False


def test_a_persona_of_another_age_is_refused():
    row = AS_THE_OCCUPATION_FITS_THE_AGE["train"][0]
    with pytest.raises(ValueError, match="not"):
        fitted({"age": row.age + 5, WHERE_THE_OCCUPATION_IS: row.was}, row)


def test_a_persona_working_at_something_else_is_refused():
    row = AS_THE_OCCUPATION_FITS_THE_AGE["train"][0]
    with pytest.raises(ValueError, match="works as"):
        fitted({"age": row.age, WHERE_THE_OCCUPATION_IS: "Cattle herder"}, row)


@pytest.mark.parametrize("age, occupation", [
    (1.42, "Secondary school student"),
    (2, "Primary school pupil"),
    (7, "Secondary school student"),
    (30, "Secondary school student"),
    (22, "Primary school pupil"),
    (1, "Preschooler"),
])
def test_a_school_nobody_that_age_attends_is_faulted(age, occupation):
    assert check_age_occupation(age, occupation) is not None


@pytest.mark.parametrize("age, occupation", [
    (20, "Secondary school student"),
    (21, "Secondary school student"),
    (24, "Secondary school student"),
    (16, "Primary school pupil"),
    (10, "Secondary school student"),
    (4, "Preschooler"),
    (45, "Cattle herder"),
])
def test_an_over_age_enrolment_is_not_faulted(age, occupation):
    assert check_age_occupation(age, occupation) is None


def test_every_school_window_opens_before_it_closes():
    assert all(youngest < oldest
               for youngest, oldest in _THE_AGES_A_SCHOOL_BELONGS_TO.values())


@pytest.mark.parametrize("age", [61, 66, 75])
def test_an_older_sickle_cell_patient_the_corpus_carries_is_not_a_contradiction(age):
    assert check_category_demographics(
        "Chronic Disease & Non-Communicable Disease (NCD) Management", "Sickle Cell Disease",
        age, "F") is None


def test_a_sickle_cell_patient_past_every_documented_survivor_is_still_faulted():
    assert check_category_demographics(
        "Chronic Disease & Non-Communicable Disease (NCD) Management", "Sickle Cell Disease",
        92, "F") is not None


def test_a_category_boundary_is_read_at_the_age_the_record_states():
    """A patient recorded as 55 was 54.6 eight months ago, and the record only states the year."""
    segment = {"category": GERIATRIC, "specific_condition_name": "Polypharmacy review"}
    patient = {"age": 55, "sex": "F"}
    assert _demographic_issue_at_either_age(segment, patient, 0.4 * A_YEAR_IN_DAYS) is None
    assert check_category_demographics(GERIATRIC, "Polypharmacy review", 54.6, "F") is not None


def test_a_category_boundary_is_still_read_at_the_age_the_session_happened_at():
    """An infant of forty days was five days old at the session that diagnosed a neonatal fever."""
    segment = {"category": "Child & Pediatric Health",
               "specific_condition_name": "Suspected neonatal sepsis"}
    assert _demographic_issue_at_either_age(segment, {"age": 0.11, "sex": "M"}, 35) is None


def test_a_patient_of_neither_age_is_still_faulted():
    segment = {"category": GERIATRIC, "specific_condition_name": "Polypharmacy review"}
    assert _demographic_issue_at_either_age(segment, {"age": 40, "sex": "M"}, 30) is not None


AN_APPRENTICESHIP_IS_ORDINARY_FROM = 12.0
A_TRADE_RATHER_THAN_A_SCHOOL = ("apprentice", "tailor", "trader", "farmer", "mechanic", "driver",
                                "welder", "carpenter", "miner", "vendor", "seamstress")


def test_no_child_too_young_for_a_trade_is_recorded_in_one():
    """An apprenticeship is ordinary from twelve in these settings; at four it is not an answer."""
    import json

    adrift = [(patient["mrn_no"], patient["age"], patient.get("occupation"))
              for name in ("patients.json", "patient_eval.json")
              for patient in json.loads((ROOT / "src" / "data" / name).read_text())
              if float(patient.get("age") or 99) < AN_APPRENTICESHIP_IS_ORDINARY_FROM
              and any(word in str(patient.get("occupation") or "").lower()
                      for word in A_TRADE_RATHER_THAN_A_SCHOOL)]
    assert adrift == []


def test_an_apprenticeship_from_twelve_is_left_where_the_corpus_writes_it():
    """Nine records carry one between twelve and fourteen, and none of them is this pass's."""
    import json

    from sampling.let_a_school_age_occupation_belong_to_a_school_age_child import (
        AS_THE_OCCUPATION_FITS_THE_AGE)

    kept = [patient["mrn_no"]
            for name in ("patients.json", "patient_eval.json")
            for patient in json.loads((ROOT / "src" / "data" / name).read_text())
            if AN_APPRENTICESHIP_IS_ORDINARY_FROM <= float(patient.get("age") or 0) <= 14
            and "apprentice" in str(patient.get("occupation") or "").lower()]
    named = {row.mrn for rows in AS_THE_OCCUPATION_FITS_THE_AGE.values() for row in rows}
    assert kept
    assert not set(kept) & named
