"""A diagnosis label says what the code beside it says.

Twenty-three HIV diagnoses were named for an asymptomatic infection while coded as HIV disease, in
records that each document an HIV-related illness; three more were coded Z21 at or after the visit
recording that illness; two viral conjunctivitis rows sat in a chapter WHO excludes them from; and
four diagnoses carried a care approach in the name.
"""

import json
import pathlib
import re

from sampling.let_a_diagnosis_label_agree_with_its_code import (
    ASYMPTOMATIC_HIV_STATUS,
    AS_THE_CODE_READS,
    AS_THE_NAME_READS,
    A_CARE_APPROACH,
    HIV_DISEASE,
    IT_IS_AN_HIV_DIAGNOSIS,
    LABELS_CONTRADICTING_THEIR_CODE,
    RECORDS_THOSE_SIT_IN,
    VIRAL_CONJUNCTIVITIS,
    it_claims_an_asymptomatic_hiv,
    the_code_settled,
    the_highlight_settled,
    the_label_without_the_asymptomatic_clause,
    the_labels_settled,
    the_name_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json"),
           "eval": ("patient_eval.json", "emr_eval.json")}
AN_HIV_ILLNESS = re.compile(
    r"cryptococc|pneumocystis|\bPCP\b|kaposi|oesophageal candid|oral candid|oropharyngeal candid|"
    r"oral thrush|herpes zoster|unexplained weight loss|WHO (?:clinical )?stage\s*(?:2|3|4|II|III|IV)",
    re.IGNORECASE)
# The HIV rows left to `let_the_code_belong_to_the_classification_in_use`, because B20, B20.9 and
# B24 are all codable rubrics in the WHO classification this corpus uses.
THE_CODES_LEFT_TO_THE_CLASSIFICATION = {"B20.9", "B24"}


def _cohort(cohort):
    patients_file, emr_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")))


def _the_hiv_rows():
    """Every coded HIV diagnosis in either cohort, as (mrn, event index, diagnosis)."""
    for cohort in COHORTS:
        _, emr = _cohort(cohort)
        for mrn, encounters in emr.items():
            for encounter in encounters:
                at = (encounter.get("metadata") or {}).get("event_index")
                for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ():
                    if IT_IS_AN_HIV_DIAGNOSIS.search(str(diagnosis.get("name") or "")):
                        yield mrn, at, diagnosis


def test_no_label_claims_an_asymptomatic_hiv_beside_a_disease_code():
    for mrn, at, diagnosis in _the_hiv_rows():
        assert not it_claims_an_asymptomatic_hiv(diagnosis), f"{mrn} visit {at}"


def test_the_class_the_docstring_counted_is_what_the_roster_and_the_predicate_cover():
    assert LABELS_CONTRADICTING_THEIR_CODE == 23
    assert RECORDS_THOSE_SIT_IN == 12


def test_no_z21_survives_in_a_record_that_documents_an_hiv_related_illness():
    for cohort in COHORTS:
        _, emr = _cohort(cohort)
        for mrn, encounters in emr.items():
            first = min((one["metadata"]["event_index"] for one in encounters
                         if AN_HIV_ILLNESS.search(json.dumps(one, ensure_ascii=False))),
                        default=None)
            if first is None:
                continue
            for encounter in encounters:
                at = (encounter.get("metadata") or {}).get("event_index")
                if at < first:
                    continue
                for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ():
                    if IT_IS_AN_HIV_DIAGNOSIS.search(str(diagnosis.get("name") or "")):
                        assert diagnosis["icd10_code"] != ASYMPTOMATIC_HIV_STATUS, f"{mrn} E{at}"


def test_every_code_the_roster_names_has_moved():
    for row in AS_THE_CODE_READS:
        _, emr = _cohort(row.cohort)
        encounter = next(one for one in emr[row.mrn]
                         if (one.get("metadata") or {}).get("event_index") == row.at)
        codes = {d["icd10_code"] for d in encounter["metadata"]["diagnoses"]}
        assert row.was not in codes or row.instead in codes
        assert row.instead in codes


def test_every_viral_conjunctivitis_is_coded_in_its_own_chapter():
    for cohort in COHORTS:
        _, emr = _cohort(cohort)
        for mrn, encounters in emr.items():
            for encounter in encounters:
                for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ():
                    if str(diagnosis.get("name") or "") == "Acute viral conjunctivitis":
                        assert diagnosis["icd10_code"] == VIRAL_CONJUNCTIVITIS, mrn


def test_no_diagnosis_name_carries_a_care_approach():
    for cohort in COHORTS:
        _, emr = _cohort(cohort)
        for mrn, encounters in emr.items():
            for encounter in encounters:
                for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ():
                    assert A_CARE_APPROACH not in str(diagnosis.get("name") or ""), mrn


def test_the_care_approach_highlight_follows_the_diagnosis_and_the_link_keeps_it():
    for row in AS_THE_NAME_READS:
        patients, emr = _cohort(row.cohort)
        patient = next(one for one in patients if str(one["mrn_no"]) == row.mrn)
        planned = next(one for one in patient["expected_event_timeline"]
                       if one.get("event_index") == row.at)
        assert row.instead in planned["key_highlights"]["diagnosis_highlights"]
        assert row.was not in planned["key_highlights"]["diagnosis_highlights"]
        # The linked condition is the category the visit was drawn from, and keeps it.
        encounter = next(one for one in emr[row.mrn]
                         if (one.get("metadata") or {}).get("event_index") == row.at)
        assert A_CARE_APPROACH in str(encounter["metadata"]["linked_condition"])


def test_the_prose_may_still_call_the_patient_asymptomatic():
    # A patient suppressed on treatment is asymptomatic today; that is a statement about this
    # morning, not a classification term, so the pass leaves it standing.
    _, emr = _cohort("main")
    said = json.dumps(emr["PT000223"], ensure_ascii=False)
    assert "asymptomatic" in said.lower()


def test_the_codes_left_to_the_classification_pass_are_still_there():
    found = {diagnosis["icd10_code"] for _, _, diagnosis in _the_hiv_rows()
             if diagnosis["icd10_code"] in THE_CODES_LEFT_TO_THE_CLASSIFICATION}
    assert found == THE_CODES_LEFT_TO_THE_CLASSIFICATION


def test_the_clause_is_stripped_in_both_shapes():
    assert the_label_without_the_asymptomatic_clause(
        "HIV infection, asymptomatic") == "HIV infection"
    assert the_label_without_the_asymptomatic_clause(
        "Asymptomatic HIV infection") == "HIV infection"
    assert the_label_without_the_asymptomatic_clause(
        "Human Immunodeficiency Virus Disease, Asymptomatic") == (
        "Human Immunodeficiency Virus Disease")
    assert the_label_without_the_asymptomatic_clause(
        "HIV infection, on antiretroviral therapy, asymptomatic") == (
        "HIV infection, on antiretroviral therapy")


def test_a_label_already_without_the_clause_is_not_the_class():
    assert not it_claims_an_asymptomatic_hiv(
        {"name": "HIV infection", "icd10_code": HIV_DISEASE})


def test_a_z21_row_is_not_the_label_class():
    assert not it_claims_an_asymptomatic_hiv(
        {"name": "HIV infection, asymptomatic", "icd10_code": ASYMPTOMATIC_HIV_STATUS})


def test_a_diagnosis_that_is_not_hiv_is_not_the_class():
    assert not it_claims_an_asymptomatic_hiv(
        {"name": "Gallstones, asymptomatic", "icd10_code": "K80.2"})


def test_a_record_with_no_diagnoses_is_left_alone():
    assert the_labels_settled([]) == 0
    assert the_labels_settled([{"metadata": {"event_index": 1}}]) == 0
    assert the_code_settled([], AS_THE_CODE_READS[0]) == 0
    assert the_name_settled([], AS_THE_NAME_READS[0]) == 0
    assert the_highlight_settled({}, AS_THE_NAME_READS[0]) == 0


def test_a_label_moves_once():
    encounters = [{"metadata": {"event_index": 1, "diagnoses": [
        {"name": "HIV infection, asymptomatic", "icd10_code": HIV_DISEASE}]}}]
    assert the_labels_settled(encounters) == 1
    assert the_labels_settled(encounters) == 0
    assert encounters[0]["metadata"]["diagnoses"][0]["name"] == "HIV infection"
