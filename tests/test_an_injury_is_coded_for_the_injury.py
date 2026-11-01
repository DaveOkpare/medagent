"""An injury is coded for the injury, not for the thing that caused it.

Seventy trauma diagnoses carried a V, W, X or Y external-cause code as the diagnosis. Sixty-six now
carry the code for the injury their own record describes. The four left are falls whose notes record
no injury, so an external cause is all their records support.
"""

import json
import pathlib

from sampling.let_an_injury_be_coded_for_the_injury import (
    AS_THE_CODE_READS,
    AN_EXTERNAL_CAUSE,
    EXTERNAL_CAUSE_CODES_FOUND,
    OF_THOSE_RECODED,
    THE_FALLS_WITH_NOTHING_TO_CODE,
    it_is_coded_for_its_cause,
    the_code_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json"),
           "eval": ("patient_eval.json", "emr_eval.json")}


def _cohort(cohort):
    patients_file, emr_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")))


def _the_external_cause_rows():
    """Every diagnosis still coded for its cause, as (mrn, event index, diagnosis)."""
    for cohort in COHORTS:
        _, emr = _cohort(cohort)
        for mrn, encounters in emr.items():
            for encounter in encounters:
                at = (encounter.get("metadata") or {}).get("event_index")
                for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ():
                    if it_is_coded_for_its_cause(diagnosis):
                        yield mrn, at, diagnosis


def test_only_the_falls_with_nothing_to_code_are_still_coded_for_their_cause():
    left = {(mrn, at) for mrn, at, _ in _the_external_cause_rows()}
    assert left == set(THE_FALLS_WITH_NOTHING_TO_CODE)


def test_the_class_the_docstring_counted_adds_up():
    assert len(AS_THE_CODE_READS) == OF_THOSE_RECODED
    assert OF_THOSE_RECODED + len(THE_FALLS_WITH_NOTHING_TO_CODE) == EXTERNAL_CAUSE_CODES_FOUND


def test_every_row_the_roster_names_now_codes_its_injury():
    for row in AS_THE_CODE_READS:
        _, emr = _cohort(row.cohort)
        encounter = next(one for one in emr[row.mrn]
                         if (one.get("metadata") or {}).get("event_index") == row.at)
        diagnosis = next(one for one in encounter["metadata"]["diagnoses"]
                         if one["name"] == row.name)
        assert diagnosis["icd10_code"] == row.instead
        assert not it_is_coded_for_its_cause(diagnosis)


def test_every_injury_code_the_roster_writes_is_an_injury_code():
    for row in AS_THE_CODE_READS:
        assert row.instead[0] in ("S", "T"), row


def test_the_mechanism_is_still_recoverable_from_every_recoded_diagnosis():
    # Moving off the external cause loses nothing, because each name states the mechanism.
    for row in AS_THE_CODE_READS:
        assert any(word in row.name.lower() for word in
                   ("collision", "crash", "pedestrian", "bite", "fall", "landmine")), row.name


def test_the_polytrauma_group_all_codes_the_spleen():
    moved = [row for row in AS_THE_CODE_READS if row.was == "V89.2"]
    assert len(moved) == 26
    assert {row.instead for row in moved} == {"S36.0"}


def test_the_pedestrian_and_motorcycle_groups_code_their_named_fracture():
    assert {row.instead for row in AS_THE_CODE_READS if row.was == "V03.1"} == {"S82.2"}
    assert {row.instead for row in AS_THE_CODE_READS if row.was == "V29.9"} == {"S52.5"}


def test_the_dog_bites_split_by_how_many_regions_were_bitten():
    bites = [row for row in AS_THE_CODE_READS if row.was == "W54.0"]
    assert len(bites) == 19
    assert len([row for row in bites if row.instead == "S81.8"]) == 17
    multi = {(row.mrn, row.at) for row in bites if row.instead == "T01.8"}
    assert multi == {("PT000355", 14), ("EV000080", 5)}


def test_the_falls_split_by_what_was_bruised():
    falls = [row for row in AS_THE_CODE_READS if row.was == "W19"]
    assert len([row for row in falls if row.instead == "S70.0"]) == 7
    assert len([row for row in falls if row.instead == "S50.0"]) == 3


def test_an_external_cause_code_is_recognised_and_an_injury_code_is_not():
    assert it_is_coded_for_its_cause({"icd10_code": "W54.0"})
    assert it_is_coded_for_its_cause({"icd10_code": "V89.2"})
    assert not it_is_coded_for_its_cause({"icd10_code": "S81.8"})
    assert not it_is_coded_for_its_cause({"icd10_code": "T01.8"})
    assert not it_is_coded_for_its_cause({})


def test_the_pattern_does_not_catch_a_vitamin_or_a_tumour_code():
    assert not AN_EXTERNAL_CAUSE.match("E56.9")
    assert not AN_EXTERNAL_CAUSE.match("C11.9")


def test_a_diagnosis_of_another_name_is_left_alone():
    encounters = [{"metadata": {"event_index": AS_THE_CODE_READS[0].at,
                                "diagnoses": [{"name": "Something else",
                                               "icd10_code": AS_THE_CODE_READS[0].was}]}}]
    assert the_code_settled(encounters, AS_THE_CODE_READS[0]) == 0
    assert encounters[0]["metadata"]["diagnoses"][0]["icd10_code"] == AS_THE_CODE_READS[0].was


def test_a_diagnosis_already_moved_is_left_alone():
    row = AS_THE_CODE_READS[0]
    encounters = [{"metadata": {"event_index": row.at,
                                "diagnoses": [{"name": row.name, "icd10_code": row.instead}]}}]
    assert the_code_settled(encounters, row) == 0


def test_a_record_without_the_visit_is_left_alone():
    assert the_code_settled([], AS_THE_CODE_READS[0]) == 0
    assert the_code_settled([{"metadata": {"event_index": 999}}], AS_THE_CODE_READS[0]) == 0
