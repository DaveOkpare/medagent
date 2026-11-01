"""An injury is to a limb the record has not already removed.

Sixteen passages described a limb on the amputated side; twelve were the chart working properly
and four were not. The detector keeps the distinction, and the records whose descriptions are
right stay named here so a change to either side shows up.
"""

import json
import pathlib

from sampling.let_an_injury_be_to_a_limb_the_record_has import (
    AS_THE_SIDE_READS,
    THE_CODED_NAME,
    THE_IMAGED_SITE,
    THE_NOTE_HIGHLIGHTS,
    THE_SUMMARY,
    the_day_the_amputation_happened,
    the_injuries_to_a_limb_the_record_removed,
    the_side_the_record_amputated,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json"),
           "eval": ("patient_eval.json", "emr_eval.json")}
# Records that describe a limb on the amputated side before it was taken, which is a chart doing
# what charts do. PT000093's venous ulcers run five and six years before the amputation they lead
# to; PT000284's and PT000475's descriptions are the amputating visit itself.
WHOSE_DESCRIPTION_PRECEDES_THE_AMPUTATION = {"PT000093", "PT000284", "PT000475"}


def _cohort(cohort):
    patients_file, emr_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")))


def test_no_visit_injures_a_limb_the_record_had_already_removed():
    for cohort in COHORTS:
        patients, emr = _cohort(cohort)
        assert the_injuries_to_a_limb_the_record_removed(patients, emr) == []


def test_every_moved_side_now_reads_the_way_it_was_asked_to():
    for row in AS_THE_SIDE_READS:
        patients, emr = _cohort(row.cohort)
        held = {str(one["mrn_no"]): one for one in patients}
        visit = next(one for one in emr[row.mrn]
                     if one["metadata"]["event_index"] == row.at)
        assert row.instead in _where_it_sits(held[row.mrn], visit, row), (
            row.mrn, row.at, row.where)
        assert row.was not in _where_it_sits(held[row.mrn], visit, row), (
            row.mrn, row.at, row.where)


def _where_it_sits(patient, visit, row):
    if row.where == THE_CODED_NAME:
        return " | ".join(str(one.get("name")) for one in visit["metadata"]["diagnoses"])
    if row.where == THE_IMAGED_SITE:
        return " | ".join(str(one.get("anatomical_site"))
                          for one in visit.get("imaging_results") or ())
    entry = next((one for one in patient["expected_event_timeline"]
                  if one["event_index"] == row.at), {})
    if row.where == THE_SUMMARY:
        return str(entry.get("encounter_summary") or "")
    if row.where == THE_NOTE_HIGHLIGHTS:
        return " | ".join((entry.get("key_highlights") or {}).get("note_highlights") or ())
    return str(visit["note"]["note"].get(row.where) or "")


def test_no_moved_side_overlaps_the_reading_that_replaces_it():
    for row in AS_THE_SIDE_READS:
        assert row.was not in row.instead or row.where == "subjective", row.was
        assert row.instead not in row.was, row.instead


def test_the_records_describing_a_limb_before_it_was_taken_are_left_alone():
    for cohort in COHORTS:
        patients, emr = _cohort(cohort)
        for patient in patients:
            mrn = str(patient["mrn_no"])
            if mrn not in WHOSE_DESCRIPTION_PRECEDES_THE_AMPUTATION:
                continue
            encounters = emr.get(mrn) or []
            assert the_side_the_record_amputated(
                encounters, patient.get("medical_conditions") or ()) is not None, mrn


def _a_visit(offset, at, coded=(), said=""):
    return {"metadata": {"date_offset": offset, "event_index": at, "mrn_no": "PT000000",
                         "diagnoses": [{"name": one, "icd10_code": "S00"} for one in coded]},
            "note": {"note": {"objective": said}}}


def test_a_record_naming_no_side_has_none():
    assert the_side_the_record_amputated([_a_visit("-1 days", 1)], ["Hypertension"]) is None


def test_a_record_naming_its_side_in_a_note_gives_it():
    visit = _a_visit("-1 days", 1, said="a left-below-knee amputation reviewed today")
    assert the_side_the_record_amputated([visit], []) == "left"


def test_a_record_naming_its_side_on_the_problem_list_gives_it():
    assert the_side_the_record_amputated(
        [_a_visit("-1 days", 1)], ["Traumatic amputation of the right lower limb"]) == "right"


def test_an_amputation_no_visit_records_has_no_day():
    assert the_day_the_amputation_happened([_a_visit("-1 days", 1)]) is None


def test_an_amputation_a_visit_records_has_its_day():
    assert the_day_the_amputation_happened(
        [_a_visit("-400 days", 1, ("Traumatic amputation of left lower leg",)),
         _a_visit("-10 days", 2)]) == 400.0


def test_a_description_before_the_amputation_is_not_reported():
    patients = [{"mrn_no": "PT000000", "medical_conditions": []}]
    emr = {"PT000000": [
        _a_visit("-500 days", 1, said="ulcer on the left ankle, a left-below-knee amputation "
                                      "is being considered"),
        _a_visit("-400 days", 2, ("Traumatic amputation of left lower leg",))]}
    assert the_injuries_to_a_limb_the_record_removed(patients, emr) == []


def test_a_description_after_the_amputation_is_reported():
    patients = [{"mrn_no": "PT000000", "medical_conditions": []}]
    emr = {"PT000000": [
        _a_visit("-400 days", 1, ("Traumatic amputation of left lower leg",)),
        _a_visit("-100 days", 2, said="a laceration of the left ankle")]}
    assert the_injuries_to_a_limb_the_record_removed(patients, emr) == [
        ("PT000000", 2, "left ankle")]


def test_a_description_of_the_stump_is_not_an_injury_to_the_limb():
    patients = [{"mrn_no": "PT000000", "medical_conditions": []}]
    emr = {"PT000000": [
        _a_visit("-400 days", 1, ("Traumatic amputation of left lower leg",)),
        _a_visit("-100 days", 2,
                 said="the residual limb above the left ankle level is clean")]}
    assert the_injuries_to_a_limb_the_record_removed(patients, emr) == []


def test_a_description_of_the_other_side_is_not_reported():
    patients = [{"mrn_no": "PT000000", "medical_conditions": []}]
    emr = {"PT000000": [
        _a_visit("-400 days", 1, ("Traumatic amputation of left lower leg",)),
        _a_visit("-100 days", 2, said="a laceration of the right ankle")]}
    assert the_injuries_to_a_limb_the_record_removed(patients, emr) == []
