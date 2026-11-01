"""A diagnosis names what the visit found, not the category it was drawn from.

Fourteen eval diagnoses took their visit's category as the diagnosis name while coding S52.2, the
code the corpus itself names "Closed forearm shaft fracture" elsewhere in the same cohort. One code,
a landmine amputation filed as inhalation of food, moves to the level its own femoral fracture gives.
The linked condition keeps the category it is there to hold.
"""

import json
import pathlib
import re

from sampling.let_a_diagnosis_name_what_the_visit_found import (
    AS_A_CATEGORY_WAS_TAKEN_FOR_A_DIAGNOSIS,
    AS_THE_CODE_READS,
    AS_THE_PASSAGE_READS,
    A_FRACTURE_OF_THE_FOREARM_SHAFT,
    CARE_APPROACH_NAMES_LEFT_BY_DESIGN,
    EXTERNAL_CAUSE_CODES_LEFT_BY_CONVENTION,
    DIAGNOSES_NAMED_FOR_THEIR_CATEGORY,
    THE_INJURY_THAT_CODE_IS,
    it_is_a_category_rather_than_a_diagnosis,
    the_code_settled,
    the_diagnoses_settled,
    the_highlights_settled,
    the_passage_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json"),
           "eval": ("patient_eval.json", "emr_eval.json")}
# The visit that already had the right shape, and is the reason the other fourteen have it now.
THE_VISIT_THAT_SHOWED_THE_SHAPE = ("EV000116", 12)


def _cohort(cohort):
    patients_file, emr_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")))


def test_no_diagnosis_is_still_named_for_its_category():
    for cohort in COHORTS:
        _, emr = _cohort(cohort)
        for mrn, encounters in emr.items():
            for encounter in encounters:
                for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ():
                    assert not it_is_a_category_rather_than_a_diagnosis(diagnosis), mrn


def test_the_renamed_diagnoses_are_at_least_as_many_as_the_docstring_counted():
    _, emr = _cohort("eval")
    named = [1 for encounters in emr.values() for encounter in encounters
             for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ()
             if diagnosis.get("name") == THE_INJURY_THAT_CODE_IS]
    # Thirty visits now read this way: the fourteen renamed here and the sixteen, that visit 12 of
    # EV000116 among them, which already named the injury their code is.
    assert len(named) >= DIAGNOSES_NAMED_FOR_THEIR_CATEGORY + 1


def test_every_renamed_diagnosis_still_carries_its_own_code():
    _, emr = _cohort("eval")
    for encounters in emr.values():
        for encounter in encounters:
            for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ():
                if diagnosis.get("name") == THE_INJURY_THAT_CODE_IS:
                    assert diagnosis["icd10_code"] == A_FRACTURE_OF_THE_FOREARM_SHAFT


def test_the_linked_condition_keeps_the_category():
    _, emr = _cohort("eval")
    kept = 0
    for encounters in emr.values():
        for encounter in encounters:
            metadata = encounter.get("metadata") or {}
            if str(metadata.get("linked_condition") or "") in AS_A_CATEGORY_WAS_TAKEN_FOR_A_DIAGNOSIS:
                kept += 1
    assert kept >= DIAGNOSES_NAMED_FOR_THEIR_CATEGORY


def test_the_diagnosis_highlight_follows_the_diagnosis():
    patients, emr = _cohort("eval")
    for patient in patients:
        encounters = emr.get(str(patient["mrn_no"])) or []
        named = {(one.get("metadata") or {})["event_index"] for one in encounters
                 if any(two.get("name") == THE_INJURY_THAT_CODE_IS
                        for two in (one.get("metadata") or {}).get("diagnoses") or ())}
        for entry in patient.get("expected_event_timeline") or ():
            if entry.get("event_index") not in named:
                continue
            highlights = (entry.get("key_highlights") or {}).get("diagnosis_highlights") or []
            assert THE_INJURY_THAT_CODE_IS in highlights
            for written in highlights:
                assert written not in AS_A_CATEGORY_WAS_TAKEN_FOR_A_DIAGNOSIS


def test_the_visit_that_showed_the_shape_is_unchanged():
    mrn, at = THE_VISIT_THAT_SHOWED_THE_SHAPE
    patients, emr = _cohort("eval")
    encounter = next(one for one in emr[mrn]
                     if (one.get("metadata") or {}).get("event_index") == at)
    assert encounter["metadata"]["diagnoses"][0]["name"] == THE_INJURY_THAT_CODE_IS
    assert encounter["metadata"]["linked_condition"] == AS_A_CATEGORY_WAS_TAKEN_FOR_A_DIAGNOSIS[0]
    patient = next(one for one in patients if str(one["mrn_no"]) == mrn)
    planned = next(one for one in patient["expected_event_timeline"]
                   if one.get("event_index") == at)
    assert planned["key_highlights"]["diagnosis_highlights"] == [THE_INJURY_THAT_CODE_IS]


def test_the_landmine_amputation_is_not_coded_as_inhalation_of_food():
    for row in AS_THE_CODE_READS:
        _, emr = _cohort(row.cohort)
        encounter = next(one for one in emr[row.mrn]
                         if (one.get("metadata") or {}).get("event_index") == row.at)
        diagnosis = next(one for one in encounter["metadata"]["diagnoses"]
                         if one["name"] == row.name)
        assert diagnosis["icd10_code"] == row.instead
        assert diagnosis["icd10_code"] != row.was


def test_every_passage_reads_the_new_way():
    for row in AS_THE_PASSAGE_READS:
        _, emr = _cohort(row.cohort)
        encounter = next(one for one in emr[row.mrn]
                         if (one.get("metadata") or {}).get("event_index") == row.at)
        written = ((encounter.get("note") or {}).get("note") or {})[row.field]
        assert row.instead in written
        assert row.was not in written


def test_every_silicosis_record_states_the_dust_it_came_from():
    for cohort in COHORTS:
        patients, emr = _cohort(cohort)
        for patient in patients:
            encounters = emr.get(str(patient["mrn_no"])) or []
            if not any("silicosis" in str(one.get("name") or "").lower()
                       for encounter in encounters
                       for one in (encounter.get("metadata") or {}).get("diagnoses") or ()):
                continue
            said = json.dumps(encounters, ensure_ascii=False)
            assert re.search(r"quarr|stone[‐-―\- ]crush|crushing stone|"
                             r"concrete and stone", said, re.IGNORECASE), patient["mrn_no"]


def test_the_external_cause_convention_is_left_whole():
    held = 0
    for cohort in COHORTS:
        _, emr = _cohort(cohort)
        for encounters in emr.values():
            for encounter in encounters:
                for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ():
                    if re.match(r"^[VWXY]\d", str(diagnosis.get("icd10_code") or "")):
                        held += 1
    assert held == EXTERNAL_CAUSE_CODES_LEFT_BY_CONVENTION


def test_the_care_approach_names_are_left_as_the_corpus_writes_them():
    _, emr = _cohort("main")
    held = [1 for encounters in emr.values() for encounter in encounters
            for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ()
            if "symptom-focused care" in str(diagnosis.get("name") or "")]
    assert len(held) == CARE_APPROACH_NAMES_LEFT_BY_DESIGN


def test_a_diagnosis_with_another_code_is_not_the_class():
    assert not it_is_a_category_rather_than_a_diagnosis(
        {"name": AS_A_CATEGORY_WAS_TAKEN_FOR_A_DIAGNOSIS[0], "icd10_code": "S52.3"})


def test_a_diagnosis_with_another_name_is_not_the_class():
    assert not it_is_a_category_rather_than_a_diagnosis(
        {"name": THE_INJURY_THAT_CODE_IS, "icd10_code": A_FRACTURE_OF_THE_FOREARM_SHAFT})


def test_a_visit_with_no_diagnoses_is_left_alone():
    assert the_diagnoses_settled({}) == 0
    assert the_diagnoses_settled({"metadata": {"diagnoses": []}}) == 0


def test_a_plan_entry_without_highlights_is_left_alone():
    assert the_highlights_settled({}) == 0
    assert the_highlights_settled({"key_highlights": {"diagnosis_highlights": None}}) == 0


def test_a_record_without_the_visit_is_left_alone():
    assert the_code_settled([], AS_THE_CODE_READS[0]) == 0
    assert the_passage_settled([], AS_THE_PASSAGE_READS[0]) == 0
