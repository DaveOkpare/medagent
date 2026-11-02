"""Every record states one age for its patient, the one its own chart gives.

Two children's headers were a year or more below the age their own weight, height and
weight-computed orders describe, and two elderly lines recited an age a year above the header they
sit beside.
"""

import json
import pathlib
import re

import pytest

from data.paediatric_reference import ADULT_FROM_AGE, median_weight_kg
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.let_a_record_state_one_age_for_its_patient import (
    AS_THE_HEADER_READS,
    AS_THE_SPEAKER_READS,
    LINES_NAMING_A_SPEAKER_AND_AN_AGE,
    RECORDS_WHOSE_AGE_MOVES,
    RECORDS_WHOSE_LINE_MOVES,
    WHERE_THE_SPEAKER_IS,
    the_header_settled,
    the_speaker_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json"),
           "eval": ("patient_eval.json", "emr_eval.json")}
DAYS_IN_A_YEAR = 365.25
# A child's weight against the corpus's own median for their age, as a share of it. An age error is
# proportional, so the band is too: both records sat outside it and every other child sits within.
THE_WEIGHT_A_MEDIAN_ALLOWS = (0.55, 1.35)
AN_AGE_IN_YEARS = re.compile(r"(\d+)[\s‑-]year[\s‑-]old", re.IGNORECASE)
IT_NAMES_AN_INFANT = re.compile(r"infant|newborn|neonate", re.IGNORECASE)
AN_INFANT_IS_UNDER = 2


def _cohort(cohort):
    patients_file, emr_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")))


def _held(cohort, mrn):
    patients, emr = _cohort(cohort)
    return next(one for one in patients if str(one["mrn_no"]) == mrn), emr[mrn]


def _age_at(patient, encounter):
    offset = (encounter.get("metadata") or {}).get("date_offset")
    days = parse_date_offset_days_ago(offset) if offset else 0
    return patient["age"] - (days or 0) / DAYS_IN_A_YEAR


def test_every_moved_header_states_the_age_its_chart_gives():
    for row in AS_THE_HEADER_READS:
        patient, _ = _held(row.cohort, row.mrn)
        assert patient["age"] == row.instead, row.mrn
        assert patient["occupation"] == row.occupation, row.mrn
        assert patient[WHERE_THE_SPEAKER_IS] == row.speaker, row.mrn


def test_every_moved_line_recites_the_header_beside_it():
    for row in AS_THE_SPEAKER_READS:
        patient, _ = _held(row.cohort, row.mrn)
        assert row.instead in patient[WHERE_THE_SPEAKER_IS], row.mrn
        assert row.was not in patient[WHERE_THE_SPEAKER_IS], row.mrn


def test_a_moved_childs_weight_sits_within_the_median_for_the_age_at_its_visit():
    low, high = THE_WEIGHT_A_MEDIAN_ALLOWS
    for row in AS_THE_HEADER_READS:
        patient, encounters = _held(row.cohort, row.mrn)
        for encounter in encounters:
            weight = (encounter.get("vitals") or {}).get("weight_kg")
            if weight is None:
                continue
            share = weight / median_weight_kg(max(_age_at(patient, encounter), 0.0))
            assert low <= share <= high, (row.mrn, share)


def test_no_speakers_line_recites_an_age_its_header_does_not():
    counted = 0
    for cohort in COHORTS:
        patients, _ = _cohort(cohort)
        for patient in patients:
            said = AN_AGE_IN_YEARS.search(str(patient.get(WHERE_THE_SPEAKER_IS) or ""))
            age = patient.get("age")
            if not said or not isinstance(age, (int, float)):
                continue
            counted += 1
            assert int(said.group(1)) == int(age), patient["mrn_no"]
    assert counted == LINES_NAMING_A_SPEAKER_AND_AN_AGE


def test_no_occupation_calls_a_child_over_two_an_infant():
    for cohort in COHORTS:
        patients, _ = _cohort(cohort)
        for patient in patients:
            age = patient.get("age")
            if not isinstance(age, (int, float)) or age < AN_INFANT_IS_UNDER:
                continue
            assert not IT_NAMES_AN_INFANT.search(str(patient.get("occupation") or "")), \
                patient["mrn_no"]


def test_every_moved_child_is_still_a_child():
    for row in AS_THE_HEADER_READS:
        assert row.instead < ADULT_FROM_AGE, row.mrn
        assert row.instead > row.was, row.mrn


def test_a_settled_header_moves_nothing():
    for row in AS_THE_HEADER_READS:
        patient, _ = _held(row.cohort, row.mrn)
        assert the_header_settled(patient, row) == 0, row.mrn


def test_a_settled_line_moves_nothing():
    for row in AS_THE_SPEAKER_READS:
        patient, _ = _held(row.cohort, row.mrn)
        assert the_speaker_settled(patient, row) == 0, row.mrn


def test_a_header_holding_neither_age_is_refused():
    row = AS_THE_HEADER_READS[0]
    with pytest.raises(ValueError, match="age holds 7, not 1"):
        the_header_settled({"age": 7, "occupation": row.occupation,
                            WHERE_THE_SPEAKER_IS: row.speaker}, row)


def test_a_line_reciting_neither_age_is_refused():
    row = AS_THE_SPEAKER_READS[0]
    with pytest.raises(ValueError, match="does not hold"):
        the_speaker_settled({WHERE_THE_SPEAKER_IS: "Daughter presenting on her own behalf"}, row)


def test_the_census_counts_every_row():
    assert len(AS_THE_HEADER_READS) == RECORDS_WHOSE_AGE_MOVES
    assert len(AS_THE_SPEAKER_READS) == RECORDS_WHOSE_LINE_MOVES
    assert {row.mrn for row in AS_THE_HEADER_READS}.isdisjoint(
        {row.mrn for row in AS_THE_SPEAKER_READS})
