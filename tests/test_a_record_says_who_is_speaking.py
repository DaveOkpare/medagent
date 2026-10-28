"""Every record says who is speaking, in both of the fields that say it.

Covers `let_a_record_say_who_is_speaking`, and carries the audit itself: in neither cohort does a
record hold proxy details for a consultation the patient brought themselves, or name a proxy
consultation without the sentence that names the proxy. The invariant is
`audit_persona_realism.check_consultation_proxy`'s, and this reads the corpus against it.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.audit_persona_realism import check_consultation_proxy
from sampling.let_a_record_say_who_is_speaking import (
    AS_AN_ADULT_CHILD_IS_NAMED, AS_A_SPOUSE_IS_NAMED, AS_THE_SPEAKER_IS_NAMED, A_SPOUSE_OR_PARTNER,
    COHORT_FILES, THE_PATIENT_THEMSELVES, spoken_for, the_proxy_named)

THE_RECORDS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
               for cohort, filename in COHORT_FILES.items()}
A_RECORD_WORTH_TRUSTING = {"train": 1400, "eval": 400}


@pytest.mark.parametrize("cohort", sorted(THE_RECORDS))
def test_the_audit_reads_the_records_rather_than_finding_none(cohort):
    assert len(THE_RECORDS[cohort]) >= A_RECORD_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_RECORDS))
def test_no_record_holds_proxy_details_for_its_own_patients_question(cohort):
    held = [patient["mrn_no"] for patient in THE_RECORDS[cohort]
            if patient.get("consultation_type") == THE_PATIENT_THEMSELVES
            and patient.get("proxy_details")]
    assert held == []


@pytest.mark.parametrize("cohort", sorted(THE_RECORDS))
def test_no_proxy_consultation_leaves_the_proxy_unnamed(cohort):
    unnamed = [patient["mrn_no"] for patient in THE_RECORDS[cohort]
               if patient.get("consultation_type") != THE_PATIENT_THEMSELVES
               and not patient.get("proxy_details")]
    assert unnamed == []


@pytest.mark.parametrize("cohort", sorted(THE_RECORDS))
def test_the_corpus_own_audit_faults_no_record(cohort):
    faulted = [(patient["mrn_no"], fault) for patient in THE_RECORDS[cohort]
               for fault in [check_consultation_proxy(
                   patient["consultation_type"], patient.get("proxy_details"),
                   float(patient.get("age") or 0))] if fault]
    assert faulted == []


@pytest.mark.parametrize("cohort", sorted(AS_THE_SPEAKER_IS_NAMED))
def test_every_measured_record_already_says_who_is_speaking(cohort):
    by_record = {patient["mrn_no"]: patient for patient in THE_RECORDS[cohort]}
    assert all(spoken_for(by_record[row.mrn], row) is None
               for row in AS_THE_SPEAKER_IS_NAMED[cohort])


@pytest.mark.parametrize("cohort", sorted(AS_THE_SPEAKER_IS_NAMED))
def test_no_record_is_measured_twice(cohort):
    named = [row.mrn for row in AS_THE_SPEAKER_IS_NAMED[cohort]]
    assert len(set(named)) == len(named)


def test_a_proxy_is_named_in_the_person_the_record_records():
    assert the_proxy_named({"mrn_no": "PT000000", "age": 66, "sex": "M"},
                           AS_AN_ADULT_CHILD_IS_NAMED) == (
        "Adult child presenting on behalf of their 66-year-old father")
    assert the_proxy_named({"mrn_no": "PT000000", "age": 78, "sex": "F"},
                           AS_AN_ADULT_CHILD_IS_NAMED) == (
        "Adult child presenting on behalf of their 78-year-old mother")


def test_a_spouse_is_named_in_the_person_the_record_records():
    assert the_proxy_named({"mrn_no": "PT000000", "age": 64, "sex": "M"},
                           AS_A_SPOUSE_IS_NAMED) == (
        "Wife presenting on behalf of her 64-year-old husband, who has a dementia recorded and "
        "does not manage his own medicines")
    assert the_proxy_named({"mrn_no": "PT000000", "age": 54, "sex": "F"},
                           AS_A_SPOUSE_IS_NAMED) == (
        "Husband presenting on behalf of his 54-year-old wife, who has a dementia recorded and "
        "does not manage her own medicines")


@pytest.mark.parametrize("as_written", [AS_AN_ADULT_CHILD_IS_NAMED, AS_A_SPOUSE_IS_NAMED])
def test_a_record_with_no_sex_names_nobody(as_written):
    with pytest.raises(ValueError, match="records no sex"):
        the_proxy_named({"mrn_no": "PT000000", "age": 66, "sex": ""}, as_written)


def test_a_proxy_is_named_in_the_wording_the_corpus_uses():
    """Eighty-seven adult-child records already carry this sentence."""
    written = sum(1 for patients in THE_RECORDS.values() for patient in patients
                  if re.fullmatch(AS_AN_ADULT_CHILD_IS_NAMED.format(
                      years=r"\d+", parent="(?:father|mother)"),
                      str(patient.get("proxy_details") or "")))
    assert written >= 87


def test_a_stray_proxy_sentence_goes_and_the_consultation_stays():
    patient = {"mrn_no": "PT000000", "consultation_type": THE_PATIENT_THEMSELVES,
               "proxy_details": "Daughter presenting on behalf of her 64-year-old mother"}
    row = AS_THE_SPEAKER_IS_NAMED["train"][0]
    assert spoken_for(patient, row) == (
        "a consultation the record's own conversations give the patient")
    assert patient["consultation_type"] == THE_PATIENT_THEMSELVES
    assert patient["proxy_details"] is None


def test_a_consultation_with_no_proxy_anywhere_becomes_the_patients_own():
    patient = {"mrn_no": "PT000633", "consultation_type": A_SPOUSE_OR_PARTNER,
               "proxy_details": None}
    row = next(one for one in AS_THE_SPEAKER_IS_NAMED["train"] if one.mrn == "PT000633")
    assert spoken_for(patient, row) is not None
    assert patient["consultation_type"] == THE_PATIENT_THEMSELVES


def test_a_patient_with_a_dementia_keeps_the_spouse_who_asks_for_them():
    patient = {"mrn_no": "PT000282", "age": 64, "sex": "M",
               "consultation_type": THE_PATIENT_THEMSELVES, "proxy_details": None}
    row = next(one for one in AS_THE_SPEAKER_IS_NAMED["train"] if one.mrn == "PT000282")
    assert spoken_for(patient, row) == "a proxy the record's own conversations name"
    assert patient["consultation_type"] == A_SPOUSE_OR_PARTNER
    assert "dementia recorded" in patient["proxy_details"]


def test_an_adult_child_consultation_is_given_the_sentence_it_lacks():
    patient = {"mrn_no": "PT000034", "age": 66, "sex": "M",
               "consultation_type": "Adult child querying for an elderly parent",
               "proxy_details": None}
    row = next(one for one in AS_THE_SPEAKER_IS_NAMED["train"] if one.mrn == "PT000034")
    assert spoken_for(patient, row) == "a proxy the record's own conversations name"
    assert patient["proxy_details"] == (
        "Adult child presenting on behalf of their 66-year-old father")
    assert patient["consultation_type"] == "Adult child querying for an elderly parent"


def test_every_measured_record_names_which_field_moves():
    for rows in AS_THE_SPEAKER_IS_NAMED.values():
        assert all(row.speaks in (THE_PATIENT_THEMSELVES, AS_AN_ADULT_CHILD_IS_NAMED,
                                  AS_A_SPOUSE_IS_NAMED) for row in rows)


A_DEMENTIA = "dementia"


@pytest.mark.parametrize("cohort", sorted(THE_RECORDS))
def test_no_patient_with_a_dementia_brings_their_own_question(cohort):
    """The viewer's own `self_consult_with_dementia` notice, read here as a test."""
    asking = [patient["mrn_no"] for patient in THE_RECORDS[cohort]
              if patient.get("consultation_type") == THE_PATIENT_THEMSELVES
              and any(A_DEMENTIA in str(condition).lower()
                      for condition in patient.get("medical_conditions") or [])]
    assert asking == []
