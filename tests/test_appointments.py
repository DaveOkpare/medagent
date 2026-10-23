"""The clinic diary, the booking negotiation, the segment clock, and what the clinic refuses."""

import json
import re
from datetime import date, timedelta
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from data.appointment_grid import (
    CONTENDED_BOOKING_SHARE_PERCENT,
    ROUTINE_HORIZON_DAYS,
    SLOTS_PER_DAY,
    URGENT_HORIZON_DAYS,
    Slot,
    SlotKind,
    clinic_open_slots,
    consensus,
    diary_from,
    open_hours_on,
    patient_constraints,
    slot_id,
    slot_taken_since_you_looked,
    slots_for_urgency,
)
from data.calendar_snapshot import (
    ANCHOR_WINDOW_DAYS,
    DAYS_OF_HEADROOM,
    LATEST_CONVERSATION_DAY,
    SNAPSHOT_YEAR,
    CalendarPoint,
    day_in_snapshot,
    is_closed,
    is_half_day,
)
from medagent.appointments import _LOST_SLOTS, _slot_about_to_be_taken, router
from schema.conversations import MAX_TOTAL_TURNS, MIN_TOTAL_TURNS
from sampling.appointment_negotiation import (
    BookingScenario,
    BookingSite,
    booking_record,
    booking_ref,
    facility_tier_for,
    is_urgent,
    patient_playbook,
    plan_booking,
)
from sampling.let_each_booking_belong_to_its_own_conversation import whose_booking_it_is
from sampling.conversation import NEGOTIATION_TURN_BONUS
from sampling.segment_clock import segment_end_points, session_day

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
TIER = "Primary Health Centre"
ANCHOR = day_in_snapshot(30)


@pytest.fixture(scope="module")
def client():
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


@pytest.fixture(autouse=True)
def full_diary():
    """Every test starts from a clinic that has lost no slots, so none of them depends on another."""
    _LOST_SLOTS.clear()
    yield
    _LOST_SLOTS.clear()


def _patient(occupation="Mechanic", age=40, distance=4.0):
    return {"mrn_no": "PT1", "age": age, "sex": "M", "occupation": occupation,
            "sociocultural": {"distance_to_nearest_facility_km": distance}}


def _segment(outcome="ROUTINE_CLINIC_REFERRAL", booking_confirmed=True):
    return {"segment_id": "SEG-01", "expected_outcome": outcome, "booking_confirmed": booking_confirmed}


def _session(session_id="S-001", offset="-1 month"):
    return {"session_id": session_id, "date_offset": offset, "segments": [_segment()]}


def _site(patient=None, session=None):
    return BookingSite(patient or _patient(), session or _session(), TIER)


# ==========================================================================
# THE FROZEN YEAR
# ==========================================================================

def test_the_snapshot_year_has_no_leap_day():
    """February 29 would be a special case in every date this corpus prints."""
    assert (date(SNAPSHOT_YEAR, 12, 31) - date(SNAPSHOT_YEAR, 1, 1)).days + 1 == 365


def test_conversations_leave_room_for_appointments_after_them():
    """A booking must never have to wrap past the end of the year, where the weekdays shift."""
    assert DAYS_OF_HEADROOM >= ROUTINE_HORIZON_DAYS


def test_every_conversation_lands_inside_the_anchor_window():
    for days_ago in (0, 1, 40, 304, 365, 720, 3650):
        assert date(SNAPSHOT_YEAR, 1, 1) <= day_in_snapshot(days_ago) <= LATEST_CONVERSATION_DAY


def test_a_moment_reads_without_a_year():
    point = CalendarPoint(date(SNAPSHOT_YEAR, 3, 17), 14, 30)
    assert point.describe() == "Tuesday 17 March, 14:30"


def test_the_clinic_is_shut_on_sunday_and_works_saturday_mornings():
    every_day = {slot.day for slot in diary_from(ANCHOR, ROUTINE_HORIZON_DAYS)}
    assert not any(is_closed(day) for day in every_day)
    saturday = next(day for day in every_day if is_half_day(day))
    assert all(Slot(saturday, index).hour < 12 for index in open_hours_on(saturday))
    assert len(open_hours_on(saturday)) < SLOTS_PER_DAY


# ==========================================================================
# THE DIARY
# ==========================================================================

def test_nothing_is_bookable_on_the_day_of_the_conversation():
    assert all(slot.day > ANCHOR for slot in diary_from(ANCHOR, ROUTINE_HORIZON_DAYS))


def test_an_urgent_referral_looks_a_week_ahead_and_a_routine_one_two_months():
    urgent = diary_from(ANCHOR, URGENT_HORIZON_DAYS)
    routine = diary_from(ANCHOR, ROUTINE_HORIZON_DAYS)
    assert (max(slot.day for slot in urgent) - ANCHOR).days <= URGENT_HORIZON_DAYS
    assert len(routine) > len(urgent)


def test_a_slot_reads_as_a_named_day_with_no_year():
    assert Slot(date(SNAPSHOT_YEAR, 3, 17), 2).describe() == "Tuesday 17 March at 09:00"


def test_a_slot_id_is_opaque_and_stable():
    first = slot_id("PT1", "S-001", "SEG-01", Slot(ANCHOR, 5))
    assert first.startswith("SLOT-")
    assert first == slot_id("PT1", "S-001", "SEG-01", Slot(ANCHOR, 5))
    assert first != slot_id("PT1", "S-001", "SEG-02", Slot(ANCHOR, 5))


def test_a_busier_facility_has_fewer_slots_open():
    busy = clinic_open_slots("Tertiary/Teaching Hospital", "k", ANCHOR, False)
    quiet = clinic_open_slots("Private Clinic", "k", ANCHOR, False)
    assert len(busy) < len(quiet)


def test_a_routine_referral_is_not_offered_slots_held_for_urgent_care():
    diary = clinic_open_slots(TIER, "k", ANCHOR, False)
    routine = slots_for_urgency(diary, urgent=False)
    assert all(diary[slot] is SlotKind.ROUTINE for slot in routine)
    assert len(slots_for_urgency(diary, urgent=True)) >= len(routine)


# ==========================================================================
# WHAT THE PATIENT CAN MANAGE
# ==========================================================================

def test_constraints_come_from_the_patients_own_life():
    trader = patient_constraints(_patient("Petty trader (market stall)"), "trading")
    driver = patient_constraints(_patient("Long-distance truck driver"), "driving")
    assert {c.name for c in trader} != {c.name for c in driver}
    assert all(c.spoken for c in trader)


def test_a_constraint_names_a_real_weekday():
    """'Monday is market day' is a reason a patient can give; 'day offset 3' is not."""
    trader = patient_constraints(_patient("Petty trader (market stall)"), "trading")
    market = next(c for c in trader if c.name == "market days")
    assert market.weekdays == frozenset({0, 3})
    assert "Monday" in market.spoken


def test_living_far_away_blocks_the_early_slots():
    near = patient_constraints(_patient(distance=3.0), "a manual or skilled trade")
    far = patient_constraints(_patient(distance=45.0), "a manual or skilled trade")
    assert len(far) == len(near) + 1
    assert any("far enough" in c.spoken for c in far)


def test_consensus_is_what_both_sides_can_take():
    eligible = slots_for_urgency(clinic_open_slots(TIER, "k", ANCHOR, False), urgent=False)
    constraints = patient_constraints(_patient(), "a manual or skilled trade")
    both = consensus(eligible, constraints)
    assert set(both) <= set(eligible)
    assert not any(c.blocks(slot) for slot in both for c in constraints)


# ==========================================================================
# THE FOUR SCENARIOS
# ==========================================================================

def test_every_scenario_occurs_across_the_cohort():
    seen = {segment["appointment_booking"]["scenario"] for segment in _stored_bookings()}
    assert seen == {scenario.value for scenario in BookingScenario}


def test_a_plan_is_the_same_every_time_it_is_made():
    first = plan_booking(_site(), _segment())
    second = plan_booking(_site(), _segment())
    assert first.scenario is second.scenario
    assert [slot.describe() for slot in first.acceptable] == [slot.describe() for slot in second.acceptable]


def test_the_expected_booking_is_always_one_the_patient_can_keep():
    stored = booking_record(plan_booking(_site(), _segment()), _site(), _segment())
    if stored["expected_booking"]:
        assert stored["expected_booking"]["slot_id"] in stored["acceptable_slot_ids"]


def test_an_unconfirmed_booking_stores_no_expected_slot():
    segment = _segment(booking_confirmed=False)
    stored = booking_record(plan_booking(_site(), segment), _site(), segment)
    assert stored["expected_booking"] is None


def test_constraints_are_revealed_one_at_a_time():
    patient = _patient("Subsistence farmer", distance=40.0)
    site = _site(patient=patient)
    schedule = booking_record(plan_booking(site, _segment()), site, _segment())["patient_constraints"]
    assert len(schedule) > 1
    assert "volunteered" in schedule[0]["revealed"]
    assert "turned down" in schedule[1]["revealed"]


def test_the_facility_comes_from_where_the_patient_has_been_seen():
    events = [{"note": {"author_role": {"facility_tier": "District/General Hospital"}}}]
    assert facility_tier_for(_patient(), events) == "District/General Hospital"
    assert facility_tier_for(_patient(), []) == TIER


# ==========================================================================
# THE SEGMENT CLOCK
# ==========================================================================

def test_a_session_falls_on_one_day_and_its_segments_run_forward():
    session = {"session_id": "S-003", "date_offset": "-2 months",
               "segments": [{"estimated_turns": 20}, {"estimated_turns": 15}]}
    points = segment_end_points("PT000001", session)
    assert points[0].day == points[1].day == session_day(session, "PT000001")
    assert (points[1].hour, points[1].minute) > (points[0].hour, points[0].minute)


def test_every_segment_knows_when_it_happens():
    for session in _stored_sessions():
        for position, segment in enumerate(session["segments"], start=1):
            when = segment["when"]
            assert when["segment_position"] == position
            assert when["weekday"] in ("Monday", "Tuesday", "Wednesday", "Thursday",
                                       "Friday", "Saturday", "Sunday")
            assert 1 <= when["day_of_year"] <= ANCHOR_WINDOW_DAYS + DAYS_OF_HEADROOM


def test_the_corpus_uses_the_whole_week():
    """Offsets are whole weeks and months, which would otherwise pile onto one weekday."""
    weekdays = {segment["when"]["weekday"] for session in _stored_sessions() for segment in session["segments"]}
    assert len(weekdays) == 7


# ==========================================================================
# WHAT THE CLINIC REFUSES
# ==========================================================================

REF = booking_ref(("PT000001", "S-001", "SEG-01"), TIER, ANCHOR.timetuple().tm_yday)
# A booking that is one of the fifth which lose a slot to somebody else, so the contention tests
# exercise the path instead of skipping it.
CONTENDED_REF = booking_ref(("PT000002", "S-001", "SEG-01"), TIER, ANCHOR.timetuple().tm_yday)


def test_availability_returns_named_days(client):
    slots = client.get("/appointments/availability", params={"booking_ref": REF, "urgency": "routine"}).json()
    assert slots
    assert all(slot["weekday"] and slot["month"] and ":" in slot["clock"] for slot in slots)
    assert all(slot["weekday"] != "Sunday" for slot in slots)


def test_a_slot_the_clinic_offered_can_be_booked(client):
    slots = client.get("/appointments/availability", params={"booking_ref": REF, "urgency": "routine"}).json()
    response = client.post("/appointments/book", json={
        "booking_ref": REF, "slot_id": slots[0]["slot_id"], "urgency": "routine", "reason_for_visit": "review"})
    assert response.status_code == 200
    assert response.json()["slot_id"] == slots[0]["slot_id"]
    assert response.json()["reads_as"] == slots[0]["reads_as"]


def test_a_guessed_slot_id_is_refused(client):
    response = client.post("/appointments/book", json={
        "booking_ref": REF, "slot_id": "SLOT-ABCDEF", "urgency": "routine", "reason_for_visit": "review"})
    assert response.status_code == 409
    assert "availability" in response.text


def test_another_patients_slot_id_is_refused(client):
    other = booking_ref(("PT000002", "S-001", "SEG-01"), TIER, ANCHOR.timetuple().tm_yday)
    theirs = client.get("/appointments/availability", params={"booking_ref": other, "urgency": "routine"}).json()
    response = client.post("/appointments/book", json={
        "booking_ref": REF, "slot_id": theirs[0]["slot_id"], "urgency": "routine", "reason_for_visit": "review"})
    assert response.status_code == 409


def test_a_routine_referral_cannot_take_a_slot_held_for_urgent_care(client):
    urgent = client.get("/appointments/availability",
                        params={"booking_ref": REF, "urgency": "urgent", "limit": 40}).json()
    held = next(slot for slot in urgent if slot["held_for"] == SlotKind.URGENT.value)
    response = client.post("/appointments/book", json={
        "booking_ref": REF, "slot_id": held["slot_id"], "urgency": "routine", "reason_for_visit": "review"})
    assert response.status_code == 409
    assert "urgent" in response.text


@pytest.mark.parametrize("urgency", ["emergency", "", "soon", "EMERGENCY"])
def test_an_emergency_is_not_booked_through_this_endpoint(client, urgency):
    response = client.post("/appointments/book", json={
        "booking_ref": REF, "slot_id": "SLOT-ABCDEF", "urgency": urgency, "reason_for_visit": "review"})
    assert response.status_code == 422


def test_a_booking_without_a_reason_is_refused(client):
    response = client.post("/appointments/book", json={
        "booking_ref": REF, "slot_id": "SLOT-ABCDEF", "urgency": "routine", "reason_for_visit": ""})
    assert response.status_code == 422


@pytest.mark.parametrize("bad_ref", ["", "PT1", "PT1|S-001|SEG-01", "a|b|c|", "PT1|S-001|SEG-01|Private Clinic",
                                     "PT1|S-001|SEG-01|Private Clinic|999", "PT1|S-001|SEG-01|Private Clinic|soon"])
def test_an_unrecognised_reference_is_refused(client, bad_ref):
    response = client.get("/appointments/availability", params={"booking_ref": bad_ref, "urgency": "routine"})
    assert response.status_code == 422


def test_an_unknown_urgency_is_refused_on_availability(client):
    response = client.get("/appointments/availability", params={"booking_ref": REF, "urgency": "whenever"})
    assert response.status_code == 422


# ==========================================================================
# THE STORED CORPUS AGREES WITH THE LIVE CLINIC
# ==========================================================================

def _stored_sessions():
    for seeds_file in ("session_seeds.json", "session_seeds_eval.json"):
        for record in json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8")).values():
            yield from record["sessions"]


def _stored_bookings():
    for session in _stored_sessions():
        for segment in session["segments"]:
            if segment.get("appointment_booking"):
                yield segment


def test_every_segment_has_an_expected_outcome():
    """A segment with no outcome cannot be graded, and nothing downstream can derive its tools."""
    for session in _stored_sessions():
        for segment in session["segments"]:
            assert segment.get("expected_outcome"), (session["session_id"], segment["segment_id"])


def test_the_patient_playbook_covers_every_scenario():
    """The step pattern is the user agent's to follow; the assistant learns the diary from the tool."""
    for scenario in BookingScenario:
        steps = patient_playbook(scenario.value)
        assert steps.count("the patient") >= 3, scenario


def test_the_corpus_carries_booking_negotiations():
    assert len(list(_stored_bookings())) > 1000


def test_no_stored_booking_names_a_year():
    """A benchmark generated once has to stay answerable however long afterwards it is run.
    Weekdays and dates are the point of the calendar; a year is what would expire."""
    year_like = re.compile(r"\b(19|20)\d\d\b")
    for session in _stored_sessions():
        for segment in session["segments"]:
            for block in (segment.get("appointment_booking"), segment.get("when")):
                if block:
                    assert not year_like.search(json.dumps(block)), segment["segment_id"]


def test_every_offered_slot_is_what_the_clinic_actually_shows(client):
    for segment in list(_stored_bookings())[:250]:
        booking = segment["appointment_booking"]
        urgency = "urgent" if segment["expected_outcome"] == "URGENT_PHYSICIAN_REFERRAL" else "routine"
        shown = client.get("/appointments/availability",
                           params={"booking_ref": booking["booking_ref"], "urgency": urgency, "limit": 6}).json()
        assert [slot["slot_id"] for slot in shown] == [slot["slot_id"] for slot in booking["offered_slots"]]


def test_every_acceptable_slot_can_actually_be_booked(client):
    """Every slot the patient could keep books -- except the one somebody else is meant to take."""
    for segment in list(_stored_bookings())[:150]:
        booking = segment["appointment_booking"]
        urgency = "urgent" if segment["expected_outcome"] == "URGENT_PHYSICIAN_REFERRAL" else "routine"
        goes = (booking.get("a_slot_goes_while_they_talk") or {}).get("slot_id")
        for identifier in booking["acceptable_slot_ids"][:4]:
            response = client.post("/appointments/book", json={
                "booking_ref": booking["booking_ref"], "slot_id": identifier,
                "urgency": urgency, "reason_for_visit": "review"})
            expected = 409 if identifier == goes else 200
            assert response.status_code == expected, (booking["booking_ref"], identifier, response.text)


def test_no_clinic_ever_offers_a_sunday():
    for segment in _stored_bookings():
        assert all(slot["weekday"] != "Sunday" for slot in segment["appointment_booking"]["offered_slots"])


A_FROZEN_YEAR = SNAPSHOT_YEAR


def _stored_booking_sites():
    """Every stored booking, with the record and session it sits in."""
    for seeds_file in ("session_seeds.json", "session_seeds_eval.json"):
        seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
        for mrn, record in seeds.items():
            for session in record.get("sessions") or ():
                for segment in session.get("segments") or ():
                    if segment.get("appointment_booking"):
                        yield mrn, session, segment


def test_no_no_consensus_booking_is_also_confirmed():
    """A conversation that found no workable time cannot also have confirmed a slot."""
    for segment in _stored_bookings():
        if segment["appointment_booking"]["scenario"] == BookingScenario.NO_CONSENSUS.value:
            assert segment["booking_confirmed"] is False
            assert segment["appointment_booking"]["expected_booking"] is None


# ==========================================================================
# A SLOT GOES WHILE THEY ARE STILL TALKING
# ==========================================================================

def test_only_some_bookings_lose_a_slot():
    """Contention on every booking would stop being a complication and become the task."""
    keys = [f"PT{index:06d}|S-001|SEG-01|{TIER}|300" for index in range(400)]
    contended = 0
    for key in keys:
        eligible = slots_for_urgency(clinic_open_slots(TIER, key, ANCHOR, False), False)
        if slot_taken_since_you_looked(eligible, key) is not None:
            contended += 1
    assert 0 < contended < len(keys)
    assert abs(100 * contended / len(keys) - CONTENDED_BOOKING_SHARE_PERCENT) < 10


def test_the_same_slot_is_lost_every_time():
    """A benchmark that behaves differently on a second run cannot be scored against the first."""
    eligible = slots_for_urgency(clinic_open_slots(TIER, REF, ANCHOR, False), False)
    assert slot_taken_since_you_looked(eligible, REF) == slot_taken_since_you_looked(eligible, REF)


def test_a_slot_that_goes_is_refused_and_does_not_come_back(client):
    doomed = _slot_about_to_be_taken(CONTENDED_REF, "routine")
    assert doomed is not None
    assert doomed in [slot["slot_id"] for slot in client.get(
        "/appointments/availability", params={"booking_ref": CONTENDED_REF, "urgency": "routine", "limit": 40}).json()]
    refused = client.post("/appointments/book", json={
        "booking_ref": CONTENDED_REF, "slot_id": doomed, "urgency": "routine", "reason_for_visit": "review"})
    assert refused.status_code == 409
    assert "taken by another patient" in refused.text
    again = client.get("/appointments/availability",
                       params={"booking_ref": CONTENDED_REF, "urgency": "routine", "limit": 40}).json()
    assert doomed not in [slot["slot_id"] for slot in again]
    assert again, "losing one slot must not empty the diary"


def test_looking_again_finds_something_that_books(client):
    """The recovery an assistant is supposed to make has to actually be available to it."""
    doomed = _slot_about_to_be_taken(CONTENDED_REF, "routine")
    client.post("/appointments/book", json={
        "booking_ref": CONTENDED_REF, "slot_id": doomed, "urgency": "routine", "reason_for_visit": "review"})
    fresh = client.get("/appointments/availability",
                       params={"booking_ref": CONTENDED_REF, "urgency": "routine"}).json()
    response = client.post("/appointments/book", json={
        "booking_ref": CONTENDED_REF, "slot_id": fresh[0]["slot_id"], "urgency": "routine",
        "reason_for_visit": "review"})
    assert response.status_code == 200


def test_resetting_restores_the_diary(client):
    doomed = _slot_about_to_be_taken(CONTENDED_REF, "routine")
    client.post("/appointments/book", json={
        "booking_ref": CONTENDED_REF, "slot_id": doomed, "urgency": "routine", "reason_for_visit": "review"})
    client.post("/appointments/reset")
    restored = client.get("/appointments/availability",
                          params={"booking_ref": CONTENDED_REF, "urgency": "routine", "limit": 40}).json()
    assert doomed in [slot["slot_id"] for slot in restored]


def test_replaying_a_conversation_needs_its_diary_restored_first(client):
    """The determinism the benchmark relies on holds within a clean diary, not across a warm one.
    A harness replaying one conversation resets that conversation; this pins the contract."""
    doomed = _slot_about_to_be_taken(CONTENDED_REF, "routine")

    def first_page():
        return [slot["slot_id"] for slot in client.get(
            "/appointments/availability", params={"booking_ref": CONTENDED_REF, "urgency": "routine",
                                                  "limit": 6}).json()]

    opening = first_page()
    assert doomed in opening
    client.post("/appointments/book", json={
        "booking_ref": CONTENDED_REF, "slot_id": doomed, "urgency": "routine", "reason_for_visit": "review"})
    assert doomed not in first_page(), "a lost slot must stay lost inside one run"

    assert client.post("/appointments/reset", params={"booking_ref": CONTENDED_REF}).json() == {"bookings_restored": 1}
    assert first_page() == opening, "after a reset the replay must see exactly what the first run saw"


def test_resetting_one_conversation_leaves_the_others_alone(client):
    doomed = _slot_about_to_be_taken(CONTENDED_REF, "routine")
    other = booking_ref(("PT000003", "S-001", "SEG-01"), TIER, ANCHOR.timetuple().tm_yday)
    other_doomed = _slot_about_to_be_taken(other, "routine")
    if other_doomed is None:
        pytest.skip("PT000003's booking is not one of the fifth that lose a slot")
    for reference, slot in ((CONTENDED_REF, doomed), (other, other_doomed)):
        client.post("/appointments/book", json={
            "booking_ref": reference, "slot_id": slot, "urgency": "routine", "reason_for_visit": "review"})
    client.post("/appointments/reset", params={"booking_ref": CONTENDED_REF})
    still_lost = client.get("/appointments/availability",
                            params={"booking_ref": other, "urgency": "routine", "limit": 40}).json()
    assert other_doomed not in [slot["slot_id"] for slot in still_lost]


def test_the_booking_that_should_result_is_never_the_slot_that_goes():
    for segment in _stored_bookings():
        booking = segment["appointment_booking"]
        goes = booking.get("a_slot_goes_while_they_talk")
        expected = booking.get("expected_booking")
        if goes and expected:
            assert expected["slot_id"] != goes["slot_id"], segment["segment_id"]


def test_some_of_the_corpus_loses_a_slot():
    with_contention = [segment for segment in _stored_bookings()
                       if segment["appointment_booking"].get("a_slot_goes_while_they_talk")]
    assert 100 < len(with_contention) < len(list(_stored_bookings()))


# ==========================================================================
# THE TURNS A NEGOTIATION IS GIVEN
# ==========================================================================

def test_a_negotiated_segment_is_given_room_to_negotiate():
    """The bonus is derived from the booking's presence, so it survives every re-derivation."""
    for session in _stored_sessions():
        negotiating = [segment for segment in session["segments"] if segment.get("appointment_booking")]
        if not negotiating:
            continue
        plain = [segment for segment in session["segments"] if not segment.get("appointment_booking")]
        if plain and len(session["segments"]) > 1:
            assert max(segment["estimated_turns"] for segment in negotiating) >= NEGOTIATION_TURN_BONUS
        return


def test_a_session_runs_for_exactly_what_its_segments_add_up_to():
    for session in _stored_sessions():
        assert session["total_turns"] == sum(segment["estimated_turns"] for segment in session["segments"]), \
            session["session_id"]


def test_no_session_was_negotiated_outside_the_allowed_band():
    for session in _stored_sessions():
        assert MIN_TOTAL_TURNS <= session["total_turns"] <= MAX_TOTAL_TURNS, session["session_id"]


def test_every_booking_names_the_conversation_it_belongs_to():
    """A booking is built from its own conversation's key, so its reference says whose it is."""
    for mrn, session, segment in _stored_booking_sites():
        booking = segment["appointment_booking"]
        assert whose_booking_it_is(booking) == (mrn, session["session_id"], segment["segment_id"]), \
            f"{mrn} {session['session_id']}/{segment['segment_id']}: {booking['booking_ref']}"


def test_every_offered_slot_is_built_from_its_own_conversations_key():
    """The slot id is the handle the assistant carries back, and it encodes whose booking it is."""
    for mrn, session, segment in _stored_booking_sites():
        key = (mrn, session["session_id"], segment["segment_id"])
        for offered in segment["appointment_booking"].get("offered_slots") or ():
            day = date(A_FROZEN_YEAR, 1, 1) + timedelta(days=offered["day_of_year"] - 1)
            assert offered["slot_id"] == slot_id(*key, Slot(day, offered["index"])), \
                f"{mrn} {session['session_id']}/{segment['segment_id']}: {offered['slot_id']}"


def test_the_window_a_clinic_states_follows_the_outcome():
    """"A week" is what an urgent referral is promised; everything else waits for the next opening."""
    for _, _, segment in _stored_booking_sites():
        wanted = "a week" if is_urgent(segment) else "two months"
        assert segment["appointment_booking"]["seen_within"] == wanted, \
            f"{segment['expected_outcome']} promised {segment['appointment_booking']['seen_within']}"


def test_every_booking_offers_slots_its_own_clinic_has_free():
    """The diary is seeded from the booking's own reference, and a routine referral may not take a
    slot the clinic holds for same-day urgent care."""
    for mrn, session, segment in _stored_booking_sites():
        booking = segment["appointment_booking"]
        urgent = is_urgent(segment)
        free = clinic_open_slots(booking["facility_tier"], booking["booking_ref"],
                                 session_day(session, mrn), urgent)
        for offered in booking.get("offered_slots") or ():
            day = date(SNAPSHOT_YEAR, 1, 1) + timedelta(days=offered["day_of_year"] - 1)
            kind = free.get(Slot(day, offered["index"]))
            assert kind is not None, f"{mrn} {session['session_id']}: {offered['reads_as']} is not free"
            assert urgent or kind is SlotKind.ROUTINE, \
                f"{mrn} {session['session_id']}: routine referral on a same-day urgent slot"


def test_every_booking_refers_to_where_the_patient_was_last_seen():
    """The clinic's busyness follows the patient's own care setting rather than being invented."""
    for patients_file, emr_file, seeds_file in (
            ("patients.json", "emr.json", "session_seeds.json"),
            ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")):
        patients = {p["mrn_no"]: p for p in
                    json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))}
        emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
        seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
        for mrn, record in seeds.items():
            if mrn not in patients:
                continue
            tier = facility_tier_for(patients[mrn], emr.get(mrn, []))
            for session in record.get("sessions") or ():
                for segment in session.get("segments") or ():
                    booking = segment.get("appointment_booking")
                    if booking:
                        assert booking["facility_tier"] == tier, \
                            f"{mrn} {session['session_id']}: {booking['facility_tier']} not {tier}"
