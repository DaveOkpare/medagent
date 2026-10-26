"""Keeping each stored booking the one its own conversation and its own patient would produce.

A booking is a pure function of the conversation it belongs to: the reference is the key the
clinic's diary is seeded from, every slot id is built from it, the window follows the outcome, the
facility follows the patient's record, and what the patient volunteers when a time is proposed
follows their working life. So nothing in a stored block is free, and a block that differs from
what the writer would produce now is stale -- a booking from another conversation, from a facility
the record no longer refers to, or quoting a week the patient's occupation does not give them.
"""

import json
import pathlib

import pytest

from data.appointment_grid import patient_constraints
from data.presentation_axes import work_life_of
from sampling.appointment_negotiation import BookingSite, facility_tier_for
from sampling.let_each_booking_belong_to_its_own_conversation import (
    what_the_writer_would_produce,
    whose_booking_it_is,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = (("patients.json", "emr.json", "session_seeds.json"),
           ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json"))


def _bookings(patients_file, emr_file, seeds_file):
    """Every stored booking in one cohort, with the site and segment it sits on."""
    patients = {one["mrn_no"]: one for one in
                json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))}
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    for mrn, record in seeds.items():
        patient = patients.get(mrn)
        if patient is None:
            continue
        tier = facility_tier_for(patient, emr.get(mrn, []))
        for session in record.get("sessions") or ():
            site = BookingSite(patient, session, tier)
            for segment in session.get("segments") or ():
                if segment.get("appointment_booking"):
                    yield site, session, segment, patient


@pytest.mark.parametrize("patients_file,emr_file,seeds_file", COHORTS)
def test_no_booking_quotes_a_week_its_patients_occupation_does_not_give_them(
        patients_file, emr_file, seeds_file):
    borrowed = []
    for _, session, segment, patient in _bookings(patients_file, emr_file, seeds_file):
        work_life = work_life_of(patient.get("occupation") or "", float(patient["age"])).value
        theirs = {one.spoken for one in patient_constraints(patient, work_life)}
        said = {one["the patient says"]
                for one in segment["appointment_booking"]["patient_constraints"]}
        borrowed += [(patient["mrn_no"], patient["occupation"], session["session_id"], one)
                     for one in said - theirs]
    assert not borrowed, borrowed[:5]


@pytest.mark.parametrize("patients_file,emr_file,seeds_file", COHORTS)
def test_every_booking_is_the_one_its_own_conversation_would_be_given(
        patients_file, emr_file, seeds_file):
    stale = []
    for site, session, segment, patient in _bookings(patients_file, emr_file, seeds_file):
        if segment["appointment_booking"] != what_the_writer_would_produce(site, dict(segment)):
            stale.append(f"{patient['mrn_no']} {session['session_id']}/{segment['segment_id']}")
    assert not stale, stale[:5]


@pytest.mark.parametrize("patients_file,emr_file,seeds_file", COHORTS)
def test_every_booking_names_the_conversation_it_sits_on(patients_file, emr_file, seeds_file):
    for _, session, segment, patient in _bookings(patients_file, emr_file, seeds_file):
        assert whose_booking_it_is(segment["appointment_booking"]) == (
            patient["mrn_no"], session["session_id"], segment["segment_id"])


@pytest.mark.parametrize("patients_file,emr_file,seeds_file", COHORTS)
def test_a_conversation_that_found_no_time_confirms_no_slot(patients_file, emr_file, seeds_file):
    for _, session, segment, patient in _bookings(patients_file, emr_file, seeds_file):
        booking = segment["appointment_booking"]
        if booking["scenario"] != "NO_CONSENSUS":
            continue
        where = f"{patient['mrn_no']} {session['session_id']}/{segment['segment_id']}"
        assert not segment.get("booking_confirmed"), where
        assert booking["expected_booking"] is None, where
        assert booking["acceptable_slot_ids"] == [], where
