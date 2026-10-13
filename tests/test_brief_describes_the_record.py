"""A conversation's brief describes the record it belongs to."""

import json
import re
from pathlib import Path

import pytest

from sampling.let_the_brief_describe_the_record_it_belongs_to import (
    NOTHING_CHRONIC,
    the_list_as_recited,
    the_name_inside,
    the_siblings_named,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = (("patients.json", "session_seeds.json"),
           ("patient_eval.json", "session_seeds_eval.json"))
RECITES = re.compile(r"existing ([^.]{4,500}?) genuinely raises the stakes")
A_REFERENCE_OPENS = re.compile(r"\b(SEG-\d+|S-\d+)\s*\(")


@pytest.fixture(scope="module")
def cohorts():
    """Both cohorts' patients and conversations."""
    held = []
    for patient_file, seed_file in COHORTS:
        patients = {p["mrn_no"]: p for p in
                    json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))}
        seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
        held.append((patient_file, patients, seeds))
    return held


def test_every_brief_recites_the_list_the_patient_has(cohorts):
    """A brief is what the persona is built from, so one naming a disease the record does not
    record is a patient asked to speak as somebody they are not."""
    for name, patients, seeds in cohorts:
        for mrn, record in seeds.items():
            wanted = the_list_as_recited((patients.get(mrn) or {}).get("medical_conditions"))
            for session in record.get("sessions") or []:
                for segment in session.get("segments") or []:
                    details = segment.get("details")
                    if not isinstance(details, str):
                        continue
                    for found in RECITES.finditer(details):
                        assert found.group(1).strip() == wanted, f"{name} {mrn}"


def test_every_brief_names_its_neighbours_as_they_are(cohorts):
    for name, _patients, seeds in cohorts:
        for mrn, record in seeds.items():
            opens = {str(s.get("session_id")): str(
                next(iter(s.get("segments") or []), {}).get("specific_condition_name") or "")
                for s in record.get("sessions") or []}
            for session in record.get("sessions") or []:
                here = {str(g.get("segment_id")): str(g.get("specific_condition_name") or "")
                        for g in session.get("segments") or []}
                for segment in session.get("segments") or []:
                    details = segment.get("details")
                    if not isinstance(details, str):
                        continue
                    for found in A_REFERENCE_OPENS.finditer(details):
                        named = the_name_inside(details, found.end())
                        reference = found.group(1)
                        if named is None:
                            continue
                        if reference.startswith("SEG-"):
                            assert reference in here, f"{name} {mrn} {reference} is gone"
                            assert named == here[reference], f"{name} {mrn} {reference}"
                        elif reference in opens:
                            assert named == opens[reference], f"{name} {mrn} {reference}"


def test_a_patient_with_nothing_chronic_gets_the_words_for_that():
    assert the_list_as_recited([]) == NOTHING_CHRONIC
    assert the_list_as_recited(None) == NOTHING_CHRONIC


def test_the_list_is_recited_in_its_own_order():
    assert the_list_as_recited(["Hypertension", "Asthma"]) == "Hypertension, Asthma"


def test_a_bracketed_name_is_read_through_its_own_brackets():
    """Condition names carry brackets, so the closing one is counted rather than matched."""
    text = "covers SEG-02 (HIV/AIDS (on Antiretroviral Therapy)) -- stay"
    assert the_name_inside(text, text.index("(") + 1) == "HIV/AIDS (on Antiretroviral Therapy)"


def test_a_segment_with_no_neighbours_gets_no_clause():
    segment = {"segment_id": "SEG-01", "specific_condition_name": "Asthma"}
    assert the_siblings_named({"segments": [segment]}, segment) == ""


def test_a_segment_with_neighbours_names_them_all():
    first = {"segment_id": "SEG-01", "specific_condition_name": "Asthma"}
    second = {"segment_id": "SEG-02", "specific_condition_name": "Malaria"}
    clause = the_siblings_named({"segments": [first, second]}, first)
    assert "SEG-02 (Malaria)" in clause
    assert "SEG-01" not in clause
