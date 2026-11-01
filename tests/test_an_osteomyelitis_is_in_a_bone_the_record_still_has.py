"""An osteomyelitis is in a bone the record still has, and the amputation follows its cause.

PT000440's visit 8 reported a mid-tibial sequestrum in a leg amputated below the knee, and its visit
5 dated the amputation six months before a review that sits two months after the disease that caused
it. The site now follows the body the record has, and the interval follows its own two visits.
"""

import json
import pathlib

from sampling.let_an_osteomyelitis_be_in_a_bone_the_record_still_has import (
    AS_THE_PASSAGE_READS,
    AS_THE_PLAN_READS,
    AS_THE_STUDY_READS,
    THE_FIRST_PROSTHETIC_REVIEW,
    THE_MONTHS_BETWEEN_THE_DISEASE_AND_THE_REVIEW,
    THE_OSTEOMYELITIS_AFTER_THE_AMPUTATION,
    THE_OSTEOMYELITIS_BEFORE_THE_AMPUTATION,
    THE_RECORD,
    THE_SUMMARY,
    the_passage_settled,
    the_plan_settled,
    the_study_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"


def _emr():
    return json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))


def _patient():
    return next(one for one in json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))
                if str(one["mrn_no"]) == THE_RECORD)


def _the_visit(encounters, at):
    return next(one for one in encounters
                if (one.get("metadata") or {}).get("event_index") == at)


def _the_planned(patient, at):
    return next(one for one in patient["expected_event_timeline"]
                if one.get("event_index") == at)


def test_the_amputation_no_longer_predates_the_disease_that_caused_it():
    body = _the_visit(_emr()[THE_RECORD], THE_FIRST_PROSTHETIC_REVIEW)["note"]["note"]
    assert f"{THE_MONTHS_BETWEEN_THE_DISEASE_AND_THE_REVIEW} months after a below" in \
        body["subjective"]
    assert "6 months after a below" not in body["subjective"]


def test_the_planned_summary_dates_the_amputation_the_same_way():
    written = _the_planned(_patient(), THE_FIRST_PROSTHETIC_REVIEW)[THE_SUMMARY]
    assert f"{THE_MONTHS_BETWEEN_THE_DISEASE_AND_THE_REVIEW} months after a below-knee" in written
    assert "6 months after a below-knee" not in written


def test_the_second_osteomyelitis_is_in_the_residual_limb():
    body = _the_visit(_emr()[THE_RECORD], THE_OSTEOMYELITIS_AFTER_THE_AMPUTATION)["note"]["note"]
    assert "residual limb" in body["subjective"]
    assert "residual limb" in body["objective"]
    assert "residual tibia" in body["objective"]
    assert "residual tibia" in body["assessment"]


def test_no_passage_of_the_second_visit_still_sites_it_in_the_shin_or_mid_tibia():
    body = _the_visit(_emr()[THE_RECORD], THE_OSTEOMYELITIS_AFTER_THE_AMPUTATION)["note"]["note"]
    said = " ".join(str(one) for one in body.values() if isinstance(one, str))
    assert "anterior shin" not in said
    assert "anterior tibia" not in said
    assert "mid‑tibia" not in said


def test_the_radiograph_reports_the_residual_tibia():
    studies = _the_visit(_emr()[THE_RECORD],
                         THE_OSTEOMYELITIS_AFTER_THE_AMPUTATION)["imaging_results"]
    tibia = next(one for one in studies
                 if one["anatomical_site"] == AS_THE_STUDY_READS[0].site)
    assert "residual tibia" in tibia["description"]
    assert "mid tibia" not in tibia["description"]


def test_the_second_visit_no_longer_blames_an_old_open_fracture():
    written = _the_planned(_patient(), THE_OSTEOMYELITIS_AFTER_THE_AMPUTATION)[THE_SUMMARY]
    assert "following an old open fracture" not in written
    assert "ten months after the below-knee amputation" in written


def test_every_highlight_of_the_second_visit_follows_the_site():
    highlights = _the_planned(_patient(),
                              THE_OSTEOMYELITIS_AFTER_THE_AMPUTATION)["key_highlights"]
    said = json.dumps(highlights, ensure_ascii=False)
    assert "anterior tibia" not in said
    assert "mid tibia" not in said
    assert "residual" in said


def test_the_first_osteomyelitis_keeps_its_intact_leg():
    body = _the_visit(_emr()[THE_RECORD],
                      THE_OSTEOMYELITIS_BEFORE_THE_AMPUTATION)["note"]["note"]
    assert "anterior tibia" in body["objective"]
    assert "residual" not in body["objective"]


def test_every_passage_the_roster_names_reads_the_new_way():
    encounters = _emr()[THE_RECORD]
    for row in AS_THE_PASSAGE_READS:
        written = _the_visit(encounters, row.at)["note"]["note"][row.field]
        assert row.instead in written
        assert row.was not in written


def test_every_planned_row_the_roster_names_reads_the_new_way():
    patient = _patient()
    for row in AS_THE_PLAN_READS:
        planned = _the_planned(patient, row.at)
        written = planned[THE_SUMMARY] if row.field == THE_SUMMARY else json.dumps(
            (planned.get("key_highlights") or {}).get(row.field), ensure_ascii=False)
        assert row.instead in written
        assert row.was not in written


def test_a_record_without_the_visit_is_left_alone():
    assert the_passage_settled([], AS_THE_PASSAGE_READS[0]) == 0
    assert the_study_settled([], AS_THE_STUDY_READS[0]) == 0
    assert the_plan_settled({}, AS_THE_PLAN_READS[0]) == 0


def test_a_study_of_another_site_is_left_alone():
    encounters = [{"metadata": {"event_index": AS_THE_STUDY_READS[0].at},
                   "imaging_results": [{"anatomical_site": "Head", "description": "x"}]}]
    assert the_study_settled(encounters, AS_THE_STUDY_READS[0]) == 0


def test_a_highlight_list_without_the_row_is_left_alone():
    row = next(one for one in AS_THE_PLAN_READS if one.field != THE_SUMMARY)
    patient = {"expected_event_timeline": [{"event_index": row.at,
                                            "key_highlights": {row.field: []}}]}
    assert the_plan_settled(patient, row) == 0


def test_a_summary_already_moved_is_left_alone():
    row = AS_THE_PLAN_READS[0]
    patient = {"expected_event_timeline": [{"event_index": row.at, THE_SUMMARY: row.instead}]}
    assert the_plan_settled(patient, row) == 0
