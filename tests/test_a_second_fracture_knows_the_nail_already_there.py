"""A second fracture of the same bone knows the nail the first one left in it.

PT000942's second pedestrian injury examined the leg without finding the healed fasciotomy scars,
filmed the tibia without reporting the nail, and referred him for a first nailing of a bone that
already held one. Four passages now follow the implant, and the first visit's diagnosis is coded for
the fracture its own name leads with.
"""

import json
import pathlib

from sampling.let_a_second_fracture_know_the_nail_already_there import (
    AS_THE_CODE_READS,
    AS_THE_PASSAGE_READS,
    AS_THE_STUDY_READS,
    A_FRACTURE_OF_THE_TIBIAL_SHAFT,
    THE_FIRST_INJURY,
    THE_RECORD,
    THE_SECOND_INJURY,
    TRAUMATIC_ISCHAEMIA_OF_MUSCLE,
    the_code_settled,
    the_passage_settled,
    the_study_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"


def _emr():
    return json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))


def _the_visit(encounters, at):
    return next(one for one in encounters
                if (one.get("metadata") or {}).get("event_index") == at)


def test_the_first_visit_codes_the_fracture_its_name_leads_with():
    diagnoses = _the_visit(_emr()[THE_RECORD], THE_FIRST_INJURY)["metadata"]["diagnoses"]
    tibial = next(one for one in diagnoses if "Tibial fracture" in one["name"])
    assert tibial["icd10_code"] == A_FRACTURE_OF_THE_TIBIAL_SHAFT
    assert tibial["icd10_code"] != TRAUMATIC_ISCHAEMIA_OF_MUSCLE


def test_the_second_visit_finds_the_scars_and_the_nail():
    body = _the_visit(_emr()[THE_RECORD], THE_SECOND_INJURY)["note"]["note"]
    assert "fasciotomy scars" in body["objective"]
    assert "entry scar of the tibial nail" in body["objective"]


def test_the_second_visit_assesses_a_fracture_around_the_nail():
    body = _the_visit(_emr()[THE_RECORD], THE_SECOND_INJURY)["note"]["note"]
    assert "at the level of the intramedullary nail placed four months ago" in body["assessment"]


def test_the_second_visit_refers_for_an_exchange_not_an_insertion():
    body = _the_visit(_emr()[THE_RECORD], THE_SECOND_INJURY)["note"]["note"]
    assert "exchange nailing of the left tibia" in body["plan"]
    assert "emergent fasciotomy and intramedullary nailing of the left tibia" not in body["plan"]


def test_the_film_of_the_tibia_reports_the_nail():
    studies = _the_visit(_emr()[THE_RECORD], THE_SECOND_INJURY)["imaging_results"]
    tibia = next(one for one in studies if one["anatomical_site"] == AS_THE_STUDY_READS[0].site)
    assert "intramedullary nail" in tibia["description"]


def test_every_passage_reads_the_new_way():
    # Two of the three replacements keep the sentence they extend, so only the new text can be
    # asserted on; the clause each one replaced is pinned by the tests above it.
    encounters = _emr()[THE_RECORD]
    for row in AS_THE_PASSAGE_READS:
        written = _the_visit(encounters, row.at)["note"]["note"][row.field]
        assert row.instead in written


def test_the_two_visits_stay_four_months_apart():
    encounters = _emr()[THE_RECORD]
    assert _the_visit(encounters, THE_FIRST_INJURY)["metadata"]["date_offset"] == "-11 months"
    assert _the_visit(encounters, THE_SECOND_INJURY)["metadata"]["date_offset"] == "-210 days"


def test_the_second_visit_still_says_it_is_the_second():
    body = _the_visit(_emr()[THE_RECORD], THE_SECOND_INJURY)["note"]["note"]
    assert "four months after a previous pedestrian injury" in body["subjective"]


def test_a_code_already_moved_is_left_alone():
    encounters = [{"metadata": {"event_index": THE_FIRST_INJURY,
                                "diagnoses": [{"name": AS_THE_CODE_READS[0].name,
                                               "icd10_code": A_FRACTURE_OF_THE_TIBIAL_SHAFT}]}}]
    assert the_code_settled(encounters, AS_THE_CODE_READS[0]) == 0


def test_a_record_without_the_visit_is_left_alone():
    assert the_code_settled([], AS_THE_CODE_READS[0]) == 0
    assert the_passage_settled([], AS_THE_PASSAGE_READS[0]) == 0
    assert the_study_settled([], AS_THE_STUDY_READS[0]) == 0


def test_a_visit_with_no_imaging_is_left_alone():
    encounters = [{"metadata": {"event_index": THE_SECOND_INJURY}}]
    assert the_study_settled(encounters, AS_THE_STUDY_READS[0]) == 0


def test_a_study_of_another_site_is_left_alone():
    encounters = [{"metadata": {"event_index": THE_SECOND_INJURY},
                   "imaging_results": [{"anatomical_site": "Head", "description": "x"}]}]
    assert the_study_settled(encounters, AS_THE_STUDY_READS[0]) == 0
