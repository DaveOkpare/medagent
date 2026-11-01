"""A CD4 count is one the counts either side of it allow.

Three records stated a count both their neighbours refuted and two argued from a band their own
last reading denied. The detector that found them is held down here, so a count that drifts back
out of its series fails rather than going quiet.
"""

import json
import pathlib
import re

from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

from sampling.let_a_count_be_one_its_neighbours_allow import (
    AS_THE_PASSAGE_READS,
    AS_THE_RESULT_READS,
    THE_LAB_HIGHLIGHTS,
    the_counts_in,
    the_counts_their_neighbours_refute,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("patients.json", "emr.json"),
           "eval": ("patient_eval.json", "emr_eval.json")}
# No record is left reporting a count below half both its neighbours. PT000260 held one, a fall to
# 142 with a viral load of 86,000 that its own visit documents; the reading that made it a dip was
# the 560 sixty days later, and moving that to 210 settled both.
NO_RECORD_REPORTS_ONE: dict = {}


def _cohort(cohort):
    patients_file, emr_file = COHORTS[cohort]
    return (json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")))


def test_no_record_reports_a_count_both_its_neighbours_refute():
    refuted = {}
    for cohort in COHORTS:
        patients, emr = _cohort(cohort)
        for patient in patients:
            for at, _ in the_counts_their_neighbours_refute(
                    emr.get(str(patient["mrn_no"])) or []):
                refuted[str(patient["mrn_no"])] = at
    assert refuted == NO_RECORD_REPORTS_ONE


def test_every_corrected_result_now_reads_the_way_it_was_asked_to():
    for row in AS_THE_RESULT_READS:
        _, emr = _cohort("main")
        visit = next(one for one in emr[row.mrn]
                     if one["metadata"]["event_index"] == row.at)
        panels = [one for one in visit["lab_results"]
                  if str(one.get("panel_name")) == row.panel]
        assert panels, (row.mrn, row.at, row.panel)
        found = [one for panel in panels for one in panel["metrics"]
                 if str(one.get("name")) == row.metric]
        assert found, (row.mrn, row.at, row.metric)
        for metric in found:
            assert str(metric["observed_value"]) == row.instead
            assert metric["is_abnormal"] is row.abnormal


def test_every_corrected_passage_now_reads_the_way_it_was_asked_to():
    patients, emr = _cohort("main")
    held = {str(one["mrn_no"]): one for one in patients}
    for row in AS_THE_PASSAGE_READS:
        if row.where == THE_LAB_HIGHLIGHTS:
            entry = next(one for one in held[row.mrn]["expected_event_timeline"]
                         if one["event_index"] == row.at)
            listed = entry["key_highlights"]["lab_highlights"]
            assert row.was not in listed, (row.mrn, row.at)
            assert row.instead in listed, (row.mrn, row.at)
            continue
        visit = next(one for one in emr[row.mrn]
                     if one["metadata"]["event_index"] == row.at)
        written = str(visit["note"]["note"][row.where])
        assert row.was not in written, (row.mrn, row.at, row.where)
        assert row.instead in written, (row.mrn, row.at, row.where)


def test_no_correction_overlaps_the_reading_that_replaces_it():
    for row in AS_THE_RESULT_READS + AS_THE_PASSAGE_READS:
        assert row.was not in row.instead, row.was
        assert row.instead not in row.was, row.instead


# No digit may sit between the name and the bound, or the pattern reads across a count to the
# viral load beside it: "CD4 486 cells/µL, VL <50" is not a band of fifty.
A_BAND = re.compile(r"CD4[^.;0-9]{0,24}?[<≤]\s*(\d{2,3})", re.IGNORECASE)
# A band named in order to be watched for, or ruled out, is not a claim about today.
IT_IS_A_THRESHOLD_TO_WATCH_FOR = re.compile(
    r"\b(?:if|should|were|ever|unless|in case|monitor|repeat|recheck|when|falls|drops|below)\b",
    re.IGNORECASE)
# How near a count has to be to refute a band. A count years away says nothing about today: a
# single reading of 486 five years before a septic AIDS presentation is a fall, not a conflict.
A_COUNT_SPEAKS_FOR_DAYS = 400


def _when(encounter):
    return abs(days_ago(str(encounter["metadata"]["date_offset"])) or 0.0)


def test_no_visit_argues_from_a_band_a_count_beside_it_denies():
    for cohort in COHORTS:
        patients, emr = _cohort(cohort)
        for patient in patients:
            encounters = emr.get(str(patient["mrn_no"])) or []
            counted = [(_when(one), reading) for one in encounters
                       for reading in the_counts_in(one)]
            for encounter in encounters:
                said = json.dumps(encounter.get("note"), ensure_ascii=False)
                near = [reading for when, reading in counted
                        if abs(when - _when(encounter)) <= A_COUNT_SPEAKS_FOR_DAYS]
                if not near:
                    continue
                for found in A_BAND.finditer(said):
                    if "not indicated" in said[found.end():found.end() + 60]:
                        continue
                    if IT_IS_A_THRESHOLD_TO_WATCH_FOR.search(
                            said[max(0, found.start() - 44):found.end()]):
                        continue
                    assert min(near) <= int(found.group(1)), (
                        patient["mrn_no"], encounter["metadata"]["event_index"],
                        found.group(0), min(near))


def test_no_highlight_reports_a_count_its_own_panel_does_not_hold():
    for row in AS_THE_PASSAGE_READS:
        if row.where != THE_LAB_HIGHLIGHTS:
            continue
        patients, emr = _cohort("main")
        held = {str(one["mrn_no"]): one for one in patients}
        entry = next(one for one in held[row.mrn]["expected_event_timeline"]
                     if one["event_index"] == row.at)
        visit = next(one for one in emr[row.mrn]
                     if one["metadata"]["event_index"] == row.at)
        reported = the_counts_in(visit)
        for one in entry["key_highlights"]["lab_highlights"]:
            for found in re.finditer(r"CD4 count (\d{2,4}) cells", str(one)):
                assert int(found.group(1)) in reported, (row.mrn, row.at, one)


def _a_visit(offset, panel=(), prose=""):
    return {"metadata": {"date_offset": offset, "event_index": 1, "mrn_no": "PT000000"},
            "lab_results": [{"panel_name": "HIV Monitoring",
                             "metrics": [{"name": name, "observed_value": value}
                                         for name, value in panel]}],
            "note": {"note": {"assessment": prose}}}


def test_a_visit_reports_the_counts_its_panel_holds():
    assert the_counts_in(_a_visit("-1 days", (("CD4 Count", "480 cells/µL"),))) == [480]


def test_a_visit_with_no_panel_falls_back_to_its_prose():
    assert the_counts_in(_a_visit("-1 days", (), "CD4 count 310 cells/µL today")) == [310]


def test_a_visit_with_a_panel_does_not_count_its_prose_twice():
    both = _a_visit("-1 days", (("CD4 Count", "480 cells/µL"),),
                    "CD4 count 480 cells/µL today")
    assert the_counts_in(both) == [480]


def test_a_share_of_helper_cells_is_not_a_count():
    assert the_counts_in(_a_visit("-1 days", (("CD4 %", "22 %"),))) == []
    assert the_counts_in(_a_visit("-1 days", (("CD4/CD8 ratio", "0.8"),))) == []


def test_a_visit_reporting_nothing_reports_nothing():
    assert the_counts_in({"metadata": {"date_offset": "-1 days", "event_index": 1}}) == []


def _a_series(*readings):
    return [_a_visit(f"-{days} days", (("CD4 Count", f"{count} cells/µL"),))
            | {"metadata": {"date_offset": f"-{days} days", "event_index": place,
                            "mrn_no": "PT000000"}}
            for place, (days, count) in enumerate(readings, start=1)]


def test_a_dip_both_neighbours_refute_is_reported():
    assert the_counts_their_neighbours_refute(
        _a_series((300, 560), (200, 142), (100, 560))) == [(2, 142)]


def test_a_steady_series_reports_nothing():
    assert the_counts_their_neighbours_refute(
        _a_series((300, 560), (200, 520), (100, 480))) == []


def test_a_fall_that_does_not_recover_is_not_a_dip():
    assert the_counts_their_neighbours_refute(
        _a_series((300, 560), (200, 142), (100, 120))) == []


def test_a_series_too_short_to_have_a_middle_reports_nothing():
    assert the_counts_their_neighbours_refute(_a_series((300, 560), (100, 60))) == []
    assert the_counts_their_neighbours_refute(_a_series((300, 560))) == []
    assert the_counts_their_neighbours_refute([]) == []
