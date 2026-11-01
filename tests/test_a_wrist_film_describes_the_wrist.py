"""A wrist film describes the wrist, and the fractured femur has a film of its own.

Fifteen encounters filed the femoral shaft's finding under a left wrist radiograph and held no film
of the bone they were coded for. Each wrist study now reads as its own impression already did, and
each visit holds a film of the femur beside it.
"""

import json
import pathlib

import pytest

from sampling.let_a_wrist_film_describe_the_wrist import (
    AS_THE_OBJECTIVE_READS,
    RECORDS_THEY_SIT_IN,
    STUDIES_DESCRIBING_THE_OTHER_BONE,
    THE_FEMORAL_DESCRIPTION,
    THE_FEMORAL_FINDING,
    THE_FEMORAL_IMPRESSION,
    THE_FEMUR_FILMED,
    THE_FEMUR_HIGHLIGHTED,
    THE_WRIST_FILMED,
    THE_WRIST_FINDING,
    THE_WRIST_HIGHLIGHTED,
    it_carries_the_other_bone,
    the_femur_filmed,
    the_highlights_settled,
    the_studies_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json"),
           "eval": ("patient_eval.json", "emr_eval.json")}
# A long-leg film of a small child showing fractures of several ages in the femur and the tibia is
# reporting both bones because that is the finding, so its description is left naming the other one.
THE_LONG_LEG_FILM_LEFT_ALONE = ("PT001140", 1)


def _cohort(cohort):
    patients_file, emr_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")))


def _the_wrist_films():
    """Every wrist study in either cohort, as (mrn, event index, study)."""
    for cohort in COHORTS:
        _, emr = _cohort(cohort)
        for mrn, encounters in emr.items():
            for encounter in encounters:
                at = (encounter.get("metadata") or {}).get("event_index")
                for study in encounter.get("imaging_results") or ():
                    if str(study.get("anatomical_site") or "") == THE_WRIST_FILMED:
                        yield mrn, at, study


def test_no_wrist_film_describes_the_femoral_shaft():
    for _, _, study in _the_wrist_films():
        assert study.get("description") != THE_FEMORAL_FINDING


def test_every_wrist_film_the_template_built_describes_the_radius():
    described = [one for one in _the_wrist_films() if one[2].get("description") == THE_WRIST_FINDING]
    assert len(described) == STUDIES_DESCRIBING_THE_OTHER_BONE
    assert len({mrn for mrn, _, _ in described}) == RECORDS_THEY_SIT_IN


def test_every_corrected_visit_holds_a_film_of_the_fractured_bone():
    for cohort in COHORTS:
        _, emr = _cohort(cohort)
        for mrn, encounters in emr.items():
            for encounter in encounters:
                studies = encounter.get("imaging_results") or []
                if not any(one.get("description") == THE_WRIST_FINDING for one in studies):
                    continue
                femur = [one for one in studies
                         if str(one.get("anatomical_site") or "") == THE_FEMUR_FILMED]
                assert len(femur) == 1, f"{mrn} holds {len(femur)} femur films"
                assert femur[0]["clinical_impression"] == THE_FEMORAL_IMPRESSION
                assert femur[0]["description"] == THE_FEMORAL_DESCRIPTION


def test_the_femur_film_is_highlighted_ahead_of_the_wrist():
    for cohort in COHORTS:
        patients, emr = _cohort(cohort)
        for patient in patients:
            encounters = emr.get(str(patient["mrn_no"])) or []
            corrected = {(one.get("metadata") or {})["event_index"] for one in encounters
                         if any(study.get("description") == THE_WRIST_FINDING
                                for study in one.get("imaging_results") or ())}
            for entry in patient.get("expected_event_timeline") or ():
                if entry.get("event_index") not in corrected:
                    continue
                highlights = (entry.get("key_highlights") or {}).get("imaging_highlights") or []
                assert THE_FEMUR_HIGHLIGHTED in highlights
                assert highlights.index(THE_FEMUR_HIGHLIGHTED) < highlights.index(
                    THE_WRIST_HIGHLIGHTED)
                assert highlights.count(THE_FEMUR_HIGHLIGHTED) == 1


def test_the_one_passage_naming_the_film_names_both():
    for row in AS_THE_OBJECTIVE_READS:
        _, emr = _cohort("main" if row.cohort == "main" else "eval")
        encounter = next(one for one in emr[row.mrn]
                         if (one.get("metadata") or {}).get("event_index") == row.at)
        written = ((encounter.get("note") or {}).get("note") or {})[row.field]
        assert row.instead in written
        assert row.was not in written


def test_the_long_leg_film_of_a_neglected_child_keeps_its_other_bone():
    mrn, at = THE_LONG_LEG_FILM_LEFT_ALONE
    _, emr = _cohort("main")
    encounter = next(one for one in emr[mrn]
                     if (one.get("metadata") or {}).get("event_index") == at)
    studies = encounter.get("imaging_results") or []
    assert any("tibia" in str(one.get("description") or "").lower() for one in studies)
    assert not any(it_carries_the_other_bone(one) for one in studies)


def test_a_wrist_film_describing_the_radius_is_not_the_template():
    assert not it_carries_the_other_bone(
        {"anatomical_site": THE_WRIST_FILMED, "description": THE_WRIST_FINDING})


def test_a_femur_film_describing_the_femur_is_not_the_template():
    assert not it_carries_the_other_bone(
        {"anatomical_site": THE_FEMUR_FILMED, "description": THE_FEMORAL_FINDING})


def test_a_study_with_no_description_is_not_the_template():
    assert not it_carries_the_other_bone({"anatomical_site": THE_WRIST_FILMED})


def test_the_femur_film_borrows_the_wrists_modality_and_view():
    femur = the_femur_filmed({"modality": "Digital Radiography (X-Ray)", "view": "AP and lateral"})
    assert femur["modality"] == "Digital Radiography (X-Ray)"
    assert femur["view"] == "AP and lateral"
    assert femur["anatomical_site"] == THE_FEMUR_FILMED


def test_a_visit_with_no_imaging_at_all_is_left_alone():
    assert the_studies_settled({}) == 0
    assert the_studies_settled({"imaging_results": []}) == 0


def test_a_visit_already_holding_a_femur_film_gains_no_second_one():
    encounter = {"imaging_results": [
        {"anatomical_site": THE_FEMUR_FILMED, "description": THE_FEMORAL_DESCRIPTION},
        {"anatomical_site": THE_WRIST_FILMED, "description": THE_FEMORAL_FINDING}]}
    assert the_studies_settled(encounter) == 1
    assert sum(1 for one in encounter["imaging_results"]
               if one["anatomical_site"] == THE_FEMUR_FILMED) == 1


def test_a_plan_entry_that_is_absent_is_left_alone():
    assert the_highlights_settled(None) == 0
    assert the_highlights_settled({}) == 0


def test_a_highlight_list_without_the_wrist_is_left_alone():
    planned = {"key_highlights": {"imaging_highlights": ["Head CT: No traumatic brain injury"]}}
    assert the_highlights_settled(planned) == 0
    assert planned["key_highlights"]["imaging_highlights"] == [
        "Head CT: No traumatic brain injury"]


def test_the_highlight_is_added_once():
    planned = {"key_highlights": {"imaging_highlights": [THE_WRIST_HIGHLIGHTED]}}
    assert the_highlights_settled(planned) == 1
    assert the_highlights_settled(planned) == 0
    assert planned["key_highlights"]["imaging_highlights"] == [THE_FEMUR_HIGHLIGHTED,
                                                               THE_WRIST_HIGHLIGHTED]


@pytest.mark.parametrize("highlights", [None, "not a list", 7])
def test_a_highlight_field_that_is_not_a_list_is_left_alone(highlights):
    assert the_highlights_settled({"key_highlights": {"imaging_highlights": highlights}}) == 0
