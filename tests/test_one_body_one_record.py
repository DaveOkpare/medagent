"""What the last reviewer round left behind, pinned so it cannot come back.

Covers the corrections that no check in `viz/build_graph.py` owns: a second primary cancer in a body
whose problem list never had one, three notes written about one clinic day that disagree about it, a
conversation whose topic the record cannot account for, and a renamed patient whose own record still
calls them something else.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "viz"))

from data.corpus_files import read
from sampling.let_one_body_carry_one_primary_cancer import A_CANCER_THIS_BODY_NEVER_HAD
from sampling.let_one_clinic_day_hold_one_set_of_readings import (AS_EACH_REVIEW_MEASURED_THE_PRESSURE,
                                                                  AS_SHE_IS_PRESCRIBED,
                                                                  AS_THE_DAY_MEASURED,
                                                                  THE_PATIENT,
                                                                  THE_SAME_ATTENDANCE)
from sampling.let_the_renamed_patient_be_called_that_everywhere import (
    AS_THEY_ARE_NOW_CALLED, the_pattern_for)
from sampling.let_the_segment_discuss_what_the_record_holds import AS_THE_SEGMENT_IS_ABOUT

DATA_DIR = ROOT / "src" / "data"


def _load(name: str):
    return read(DATA_DIR / name)


@pytest.fixture(scope="module")
def main_cohort():
    return _load("patients.json"), _load("emr.json"), _load("session_seeds.json")


@pytest.fixture(scope="module")
def eval_cohort():
    return _load("patient_eval.json"), _load("emr_eval.json"), _load("session_seeds_eval.json")


def test_the_second_primary_cancers_are_gone(main_cohort):
    """The visits filed under a cancer their patient never had are not in the record."""
    _, emr, _ = main_cohort
    for mrn, dropped in A_CANCER_THIS_BODY_NEVER_HAD.items():
        held = {encounter["metadata"]["event_index"] for encounter in emr[mrn]}
        assert not held & dropped, mrn


def test_nothing_cites_a_visit_that_is_gone(main_cohort, eval_cohort):
    """A conversation never reads an event index its patient's record does not hold."""
    for patients, emr, seeds in (main_cohort, eval_cohort):
        for patient in patients:
            mrn = patient["mrn_no"]
            held = {encounter["metadata"]["event_index"] for encounter in emr.get(mrn) or ()}
            for session in (seeds.get(mrn) or {}).get("sessions") or ():
                for segment in session.get("segments") or ():
                    cited = set(segment.get("linked_emr_event_indices") or ())
                    assert cited <= held, f"{mrn} {session['session_id']} {segment['segment_id']}"


def test_a_timeline_counts_the_visits_the_record_holds(main_cohort):
    """Dropping a visit drops its planned entry and the count beside it."""
    patients, emr, _ = main_cohort
    for patient in patients:
        if patient["mrn_no"] not in A_CANCER_THIS_BODY_NEVER_HAD:
            continue
        held = emr[patient["mrn_no"]]
        assert patient["expected_num_encounters"] == len(held), patient["mrn_no"]
        planned = {entry["event_index"] for entry in patient["expected_event_timeline"]}
        assert planned == {encounter["metadata"]["event_index"] for encounter in held}


def _the_attendance(main_cohort):
    _, emr, _ = main_cohort
    attendance = [encounter for encounter in emr[THE_PATIENT]
                  if encounter["metadata"]["event_index"] in THE_SAME_ATTENDANCE]
    assert len(attendance) == len(THE_SAME_ATTENDANCE)
    return attendance


def test_the_three_reviews_share_every_observation_but_the_blood_pressure(main_cohort):
    """Three notes about neighbouring days read one pulse, temperature and weight."""
    attendance = _the_attendance(main_cohort)
    for field, reading in AS_THE_DAY_MEASURED.items():
        assert {encounter["vitals"][field] for encounter in attendance} == {reading}, field


def test_each_review_took_its_own_blood_pressure(main_cohort):
    """Three reviews on three days are three readings of a pressure that stays uncontrolled."""
    taken = {encounter["metadata"]["event_index"]: encounter["vitals"]["BP"]
             for encounter in _the_attendance(main_cohort)}
    assert taken == AS_EACH_REVIEW_MEASURED_THE_PRESSURE
    assert len(set(taken.values())) == len(THE_SAME_ATTENDANCE)


def test_one_clinic_day_prescribed_one_regimen(main_cohort):
    """A drug ordered at more than one of the day's visits is ordered at the same dose."""
    _, emr, _ = main_cohort
    for encounter in emr[THE_PATIENT]:
        if encounter["metadata"]["event_index"] not in THE_SAME_ATTENDANCE:
            continue
        for order in encounter.get("medications") or ():
            expected = AS_SHE_IS_PRESCRIBED.get(order["drug_name"].lower())
            if expected is not None:
                assert order["dosage"] == expected, (encounter["metadata"]["event_index"],
                                                     order["drug_name"])


def test_the_retopiced_segment_says_what_the_record_holds(eval_cohort):
    """The renamed topic is the one in the segment, and the old one is nowhere in its brief."""
    _, _, seeds = eval_cohort
    for mrn, session_id, segment_id, was, instead in AS_THE_SEGMENT_IS_ABOUT:
        if mrn not in seeds:
            continue
        session = next(one for one in seeds[mrn]["sessions"]
                       if one["session_id"] == session_id)
        segment = next(one for one in session["segments"] if one["segment_id"] == segment_id)
        assert segment["specific_condition_name"] == instead
        assert was not in segment["details"]


def test_the_renamed_patient_is_called_that_everywhere(main_cohort, eval_cohort):
    """No part of a renamed patient's own record still uses the name that was corrected."""
    for patients, emr, seeds in (main_cohort, eval_cohort):
        held = {patient["mrn_no"]: patient for patient in patients}
        for mrn, corrections in AS_THEY_ARE_NOW_CALLED.items():
            if mrn not in held:
                continue
            for was, instead in corrections:
                pattern = the_pattern_for(was, instead)
                for part in (held[mrn], emr.get(mrn), seeds.get(mrn)):
                    assert not pattern.search(json.dumps(part, ensure_ascii=False)), f"{mrn} {was}"
