"""The tools show a conversation only what was recorded up to it.

A session takes place at its own date (`date_offset`, e.g. "-8 months"), and nobody in it knows
anything dated after. The tool layer forwards the session's days-ago and the sandbox answers as if
the record ended that day; a record dated on the chat's own day IS visible, because the conversation
follows the visit of that day (1,000 segments link a visit dated the very day of their session, and
537 of them must call a visit tool). The corpus cannot say which of two same-day events came first.

Two halves: a three-visit patient in an in-memory sandbox, to pin every endpoint and the tool layer,
and the real corpus, to measure that no segment of either cohort can be shown a later record.
"""

import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentinstruct.runner import Runner
from agentinstruct.session_store import SessionStore
from clinical import tools
from clinical.task import session_days_ago
from data import patients_store
from data.corpus_files import DATA_DIR, read
from jobs.common.date_offsets import parse_date_offset_days_ago
from sandbox import db
from sandbox.api import app, recorded_by_chat, sessions_before_chat
from sandbox.session_clock import (
    SESSION_DAYS_AGO_HEADER, SESSION_ID_HEADER, chat_day_cutoff, is_known_by_chat, session_order)
from schema.EMR import EMRTimelineEvent as EMRTimelineEventModel
from schema.patients import PatientBiodata

MRN = "PT000003"
NATIONALITY = "Sudanese"
# PT000003's visits, as event_index: days before the anchor. They are the corpus's own, re-dated and
# given the notes and diagnoses below, which is what every endpoint reads.
FIRST, SECOND, THIRD = 1, 2, 3
DAYS_AGO = {FIRST: 510, SECOND: 268, THIRD: 42}
ALLERGY_SENTENCE = "Patient is allergic to penicillin."
VACCINE_SENTENCE = "BCG vaccination was given."
NO_ENCOUNTER = {"detail": "encounter not found"}


def _chart() -> list[dict]:
    """PT000003's visits with the facts each endpoint reads, one visit apiece."""
    chart = [dict(event) for event in read(DATA_DIR / "emr.json")[MRN]]
    assert [event["metadata"]["event_index"] for event in chart] == [FIRST, SECOND, THIRD]
    for event in chart:
        event["metadata"] = {**event["metadata"], "date_offset": f"-{DAYS_AGO[event['metadata']['event_index']]} days"}
    for event, sentence in ((chart[0], ALLERGY_SENTENCE), (chart[2], VACCINE_SENTENCE)):
        body = dict(event["note"]["note"])
        body["plan"] = f"{body['plan']} {sentence}"
        event["note"] = {**event["note"], "note": body}
    for event in chart[1:]:
        cholera = {"name": "Cholera", "icd10_code": "A00.9"}
        event["metadata"] = {**event["metadata"], "diagnoses": [*event["metadata"]["diagnoses"], cholera]}
    return chart


@pytest.fixture(scope="module")
def sandbox():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)
    original = db.engine
    with Session(engine) as session:
        record = next(p for p in patients_store.load_patients() if p["mrn_no"] == MRN)
        patient = db._patient_row(PatientBiodata.model_validate(record), {}, db.ANCHOR)
        session.add(patient)
        cache: dict = {}
        for event in _chart():
            session.add(db._emr_row(EMRTimelineEventModel.model_validate(event), patient, cache, db.ANCHOR))
        for session_id, days in (("S-001", 300), ("S-002", 100), ("S-003", 100), ("S-004", 50)):
            session.add(db.PastSessionSummary(patient=patient, session_id=session_id, date_offset=f"-{days} days",
                                              topics="malaria, fever", outcome="ROUTINE_CLINIC_REFERRAL"))
        session.commit()
    db.engine = engine
    yield TestClient(app)
    db.engine = original


def asked(client, path, days_ago=None, session_id=None, **params):
    headers = {} if days_ago is None else {SESSION_DAYS_AGO_HEADER: str(days_ago)}
    if session_id:
        headers[SESSION_ID_HEADER] = session_id
    return client.get(path, params=params, headers=headers)


def seen_indexes(client, days_ago):
    return [visit["encounter_id"] for visit in asked(client, f"/patients/{MRN}/visits", days_ago).json()["visits"]]


def encounter_ids(client):
    """Encounter id by event index: the visit list runs oldest first, as the chart does."""
    visits = client.get(f"/patients/{MRN}/visits").json()["visits"]
    return dict(zip((FIRST, SECOND, THIRD), (visit["encounter_id"] for visit in visits)))


# ---- the date arithmetic --------------------------------------------------------------------------


def test_a_chat_with_no_date_has_no_cut():
    assert chat_day_cutoff(None, db.ANCHOR) is None and is_known_by_chat(db.ANCHOR, None)


def test_a_chat_cuts_the_record_at_its_own_day():
    assert chat_day_cutoff(30, db.ANCHOR) == db.ANCHOR - timedelta(days=30)


def test_a_record_of_the_chat_s_own_day_is_known_to_it():
    cutoff = chat_day_cutoff(30, db.ANCHOR)
    assert is_known_by_chat(cutoff, cutoff)


def test_a_record_of_the_day_before_is_known():
    cutoff = chat_day_cutoff(30, db.ANCHOR)
    assert is_known_by_chat(cutoff - timedelta(days=1), cutoff)


def test_a_record_of_the_day_after_is_not_known():
    cutoff = chat_day_cutoff(30, db.ANCHOR)
    assert not is_known_by_chat(cutoff + timedelta(days=1), cutoff)


def test_sessions_are_ordered_as_they_were_held_not_as_text():
    assert session_order("S-2") < session_order("S-10") and session_order("S-009") < session_order("S-010")


# ---- every endpoint that reads a record ----------------------------------------------------------------


def test_without_a_date_every_visit_is_listed(sandbox):
    assert len(seen_indexes(sandbox, None)) == 3


@pytest.mark.parametrize("days_ago, held", [
    (600, []), (511, []),
    (510, [FIRST]),  # the first visit's own day: the chat follows that visit
    (509, [FIRST]), (300, [FIRST]), (269, [FIRST]),
    (268, [FIRST, SECOND]),  # the second visit's own day
    (267, [FIRST, SECOND]), (43, [FIRST, SECOND]),
    (42, [FIRST, SECOND, THIRD]),  # the third visit's own day
    (41, [FIRST, SECOND, THIRD]), (0, [FIRST, SECOND, THIRD])])
def test_the_visit_list_holds_only_the_visits_up_to_the_chat(sandbox, days_ago, held):
    ids = encounter_ids(sandbox)
    assert seen_indexes(sandbox, days_ago) == [ids[index] for index in held]


def test_a_visit_on_the_chat_s_own_day_is_visible(sandbox):
    ids = encounter_ids(sandbox)
    assert ids[SECOND] in seen_indexes(sandbox, DAYS_AGO[SECOND])
    assert ids[SECOND] not in seen_indexes(sandbox, DAYS_AGO[SECOND] + 1)


def test_a_visit_of_the_chat_s_own_day_is_fetched_by_encounter_and_by_index(sandbox):
    ids = encounter_ids(sandbox)
    assert asked(sandbox, f"/encounters/{ids[SECOND]}", DAYS_AGO[SECOND]).status_code == 200
    assert asked(sandbox, f"/encounters/{ids[SECOND]}/records", DAYS_AGO[SECOND]).status_code == 200
    assert asked(sandbox, f"/patients/{MRN}/emr/{SECOND}", DAYS_AGO[SECOND]).status_code == 200


def test_a_visit_of_the_day_after_the_chat_is_not_fetched(sandbox):
    ids = encounter_ids(sandbox)
    assert asked(sandbox, f"/encounters/{ids[SECOND]}", DAYS_AGO[SECOND] + 1).status_code == 404


def test_a_chat_before_every_visit_finds_no_records(sandbox):
    answered = asked(sandbox, f"/patients/{MRN}/visits", 600).json()
    assert answered["records_found"] is False and answered["visits"] == []


def test_a_chat_after_a_visit_finds_records(sandbox):
    assert asked(sandbox, f"/patients/{MRN}/visits", 300).json()["records_found"] is True


def test_the_whole_record_stops_at_the_chat(sandbox):
    answered = asked(sandbox, f"/patients/{MRN}/emr", 300).json()
    assert [event["event_index"] for event in answered["timeline"]] == [FIRST]


def test_the_whole_record_of_a_chat_before_every_visit_is_empty(sandbox):
    answered = asked(sandbox, f"/patients/{MRN}/emr", 600).json()
    assert answered["records_found"] is False and answered["timeline"] == []


def test_a_visit_by_index_is_found_when_earlier(sandbox):
    assert asked(sandbox, f"/patients/{MRN}/emr/{FIRST}", 300).status_code == 200


def test_a_later_visit_by_index_is_answered_exactly_as_an_absent_one_is(sandbox):
    later = asked(sandbox, f"/patients/{MRN}/emr/{THIRD}", 300)
    absent = asked(sandbox, f"/patients/{MRN}/emr/99", 300)
    assert (later.status_code, later.json()) == (absent.status_code, absent.json()) == (404, NO_ENCOUNTER)


def test_a_later_encounter_is_answered_exactly_as_an_absent_one_is(sandbox):
    later_id = encounter_ids(sandbox)[THIRD]
    later = asked(sandbox, f"/encounters/{later_id}", 300)
    absent = asked(sandbox, "/encounters/999999", 300)
    assert (later.status_code, later.json()) == (absent.status_code, absent.json()) == (404, NO_ENCOUNTER)


def test_a_later_encounter_s_records_are_answered_as_an_absent_one_s_are(sandbox):
    later_id = encounter_ids(sandbox)[THIRD]
    later = asked(sandbox, f"/encounters/{later_id}/records", 300)
    absent = asked(sandbox, "/encounters/999999/records", 300)
    assert (later.status_code, later.json()) == (absent.status_code, absent.json()) == (404, NO_ENCOUNTER)


def test_an_earlier_encounter_is_still_fetched(sandbox):
    first_id = encounter_ids(sandbox)[FIRST]
    assert asked(sandbox, f"/encounters/{first_id}", 300).status_code == 200
    assert asked(sandbox, f"/encounters/{first_id}/records", 300).status_code == 200


def test_without_a_date_a_later_encounter_is_fetched(sandbox):
    assert asked(sandbox, f"/encounters/{encounter_ids(sandbox)[THIRD]}").status_code == 200


def test_lab_orders_stop_at_the_chat(sandbox):
    rows = asked(sandbox, f"/patients/{MRN}/lab-orders", 300).json()
    assert {row["event_index"] for row in rows} == {FIRST}


def test_a_named_test_stops_at_the_chat_as_well(sandbox):
    everything = {row["event_index"] for row in asked(sandbox, f"/patients/{MRN}/lab-orders").json()}
    assert everything == {FIRST, SECOND, THIRD}
    rows = asked(sandbox, f"/patients/{MRN}/lab-orders", 100, test_name="full blood count").json()
    assert {row["event_index"] for row in rows} <= {FIRST, SECOND}


def test_a_later_lab_order_is_answered_as_an_absent_one_is(sandbox):
    orders = asked(sandbox, f"/patients/{MRN}/lab-orders").json()
    later = next(row["order_id"] for row in orders if row["event_index"] == THIRD)
    answered, absent = asked(sandbox, f"/lab-orders/{later}", 300), asked(sandbox, "/lab-orders/999999", 300)
    assert (answered.status_code, answered.json()) == (absent.status_code, absent.json()) == (
        404, {"detail": "lab order not found"})


def test_an_earlier_lab_order_is_still_fetched(sandbox):
    orders = asked(sandbox, f"/patients/{MRN}/lab-orders").json()
    earlier = next(row["order_id"] for row in orders if row["event_index"] == FIRST)
    assert asked(sandbox, f"/lab-orders/{earlier}", 300).status_code == 200


def test_medications_stop_at_the_chat(sandbox):
    held = {row["event_index"] for row in asked(sandbox, f"/patients/{MRN}/medications", 100).json()["medications"]}
    assert held == {SECOND} and {row["event_index"] for row in asked(
        sandbox, f"/patients/{MRN}/medications").json()["medications"]} == {SECOND, THIRD}


def test_the_body_mass_index_is_read_from_the_latest_visit_before_the_chat(sandbox):
    assert asked(sandbox, f"/patients/{MRN}/bmi", 100).json()["measured_at"] == (
        db.ANCHOR - timedelta(days=DAYS_AGO[SECOND])).isoformat()
    assert asked(sandbox, f"/patients/{MRN}/bmi").json()["measured_at"] == (
        db.ANCHOR - timedelta(days=DAYS_AGO[THIRD])).isoformat()


def test_a_chat_before_every_measurement_has_no_body_mass_index(sandbox):
    assert asked(sandbox, f"/patients/{MRN}/bmi", 600).status_code == 404


def test_an_allergy_written_after_the_chat_is_not_listed(sandbox):
    assert asked(sandbox, f"/patients/{MRN}/allergies").json()["allergies_recorded"]
    assert asked(sandbox, f"/patients/{MRN}/allergies", 600).json()["allergies_recorded"] == []


def test_an_allergy_written_before_the_chat_is_listed(sandbox):
    listed = asked(sandbox, f"/patients/{MRN}/allergies", 300).json()["allergies_recorded"]
    assert [row["wrote"] for row in listed] == [ALLERGY_SENTENCE.removesuffix(".") + "."]


def _vaccine_dates(client, days_ago):
    return [row["occurred_at"] for row in asked(
        client, f"/patients/{MRN}/immunisations", days_ago).json()["recorded_in_the_notes"]]


def test_a_vaccine_noted_after_the_chat_is_not_listed(sandbox):
    third_day = (db.ANCHOR - timedelta(days=DAYS_AGO[THIRD])).isoformat()
    assert third_day in _vaccine_dates(sandbox, None) and third_day not in _vaccine_dates(sandbox, 100)


def test_a_vaccine_noted_before_the_chat_is_listed(sandbox):
    assert asked(sandbox, f"/patients/{MRN}/immunisations", 41).json()["recorded_in_the_notes"]


def test_the_outbreak_window_ends_at_the_chat(sandbox):
    everything = asked(sandbox, "/outbreak-alerts", None, nationality=NATIONALITY).json()["alerts"]
    assert [(row["illness"], row["cases_recorded"]) for row in everything] == [("cholera", 2)]
    cut = asked(sandbox, "/outbreak-alerts", 267, nationality=NATIONALITY).json()["alerts"]
    assert [(row["illness"], row["cases_recorded"]) for row in cut] == [("cholera", 1)]


def test_a_case_of_the_chat_s_own_day_is_counted(sandbox):
    def counted(days_ago):
        return asked(sandbox, "/outbreak-alerts", days_ago, nationality=NATIONALITY).json()["alerts"]

    assert counted(DAYS_AGO[SECOND])[0]["cases_recorded"] == 1
    assert counted(DAYS_AGO[SECOND] + 1) == []
    assert counted(DAYS_AGO[THIRD])[0]["cases_recorded"] == 2


def test_a_chat_before_the_cases_hears_of_none(sandbox):
    assert asked(sandbox, "/outbreak-alerts", 300, nationality=NATIONALITY).json()["alerts"] == []


def test_the_outbreak_window_is_a_year_up_to_the_chat(sandbox):
    """At 41 days the window is 406 to 41 days back, so the first visit's 510 is out of it anyway."""
    cut = asked(sandbox, "/outbreak-alerts", 41, nationality=NATIONALITY).json()["alerts"]
    assert cut[0]["cases_recorded"] == 2


def test_the_who_news_runs_through_the_chat_s_own_day(sandbox):
    chat_day = (db.ANCHOR - timedelta(days=200)).date().isoformat()
    whole = asked(sandbox, "/outbreak-alerts", None, nationality=NATIONALITY).json()["who_disease_outbreak_news"]
    cut = asked(sandbox, "/outbreak-alerts", 200, nationality=NATIONALITY).json()["who_disease_outbreak_news"]
    assert any(item["published"] > chat_day for item in whole), "the check needs news from after the chat"
    assert cut and all(item["published"] <= chat_day for item in cut)


def test_the_who_news_of_the_chat_s_own_day_is_shown(sandbox):
    whole = asked(sandbox, "/outbreak-alerts", None, nationality=NATIONALITY).json()["who_disease_outbreak_news"]
    published = whole[0]["published"]
    days = (db.ANCHOR.date() - datetime.fromisoformat(published).date()).days
    cut = asked(sandbox, "/outbreak-alerts", days, nationality=NATIONALITY).json()["who_disease_outbreak_news"]
    assert published in [item["published"] for item in cut]


def test_a_malformed_date_is_refused_rather_than_ignored(sandbox):
    assert asked(sandbox, f"/patients/{MRN}/visits", "soon").status_code == 422
    assert asked(sandbox, f"/patients/{MRN}/visits", -5).status_code == 422


def test_the_appointment_diary_ignores_the_date(sandbox):
    answered = asked(sandbox, "/appointments/availability", 300, booking_ref="none", urgency="routine")
    assert answered.status_code != 500 and asked(sandbox, "/health", 300).json() == {"ok": True}


# ---- past conversations -----------------------------------------------------------------------------------


def past(client, days_ago, session_id=None):
    answered = asked(client, f"/patients/{MRN}/past-sessions", days_ago, session_id).json()
    return [row["session_id"] for row in answered["sessions"]]


def test_without_a_date_every_past_session_is_listed(sandbox):
    assert past(sandbox, None) == ["S-001", "S-002", "S-003", "S-004"]


def test_only_the_sessions_before_this_one_are_listed(sandbox):
    assert past(sandbox, 50, "S-004") == ["S-001", "S-002", "S-003"]


def test_a_session_of_the_same_day_with_a_lower_id_is_listed(sandbox):
    assert past(sandbox, 100, "S-003") == ["S-001", "S-002"]


def test_a_session_of_the_same_day_with_a_higher_id_is_not_listed(sandbox):
    assert past(sandbox, 100, "S-002") == ["S-001"]


def test_a_session_is_not_its_own_past(sandbox):
    assert "S-002" not in past(sandbox, 100, "S-002")


def test_a_session_of_the_same_day_is_not_listed_when_the_asker_is_not_named(sandbox):
    assert past(sandbox, 100) == ["S-001"]


def test_a_chat_before_every_session_recalls_none(sandbox):
    assert past(sandbox, 400, "S-001") == []


def test_the_first_session_recalls_nothing_of_its_successors(sandbox):
    assert past(sandbox, 300, "S-001") == []


def test_sessions_filter_is_the_identity_without_a_cut():
    held = [SimpleNamespace(session_id="S-1", date_offset="-1 days")]
    assert sessions_before_chat(held, None, None) == held


def test_the_events_filter_is_the_identity_without_a_cut():
    held = [SimpleNamespace(occurred_at=db.ANCHOR)]
    assert recorded_by_chat(held, None) == held


# ---- the tool layer carries the date ------------------------------------------------------------------


class SandboxSpy:
    """The sandbox behind a test client, remembering every request the tools made."""

    def __init__(self, client):
        self.client, self.sent = client, []

    def get(self, url, **kwargs):
        self.sent.append((url, kwargs))
        return self.client.get(url, **kwargs)


@pytest.fixture
def through_the_tools(sandbox, monkeypatch):
    spy = SandboxSpy(sandbox)
    monkeypatch.setattr(tools, "BASE_URL", "")
    monkeypatch.setattr(tools, "requests", SimpleNamespace(get=spy.get, ConnectionError=requests.ConnectionError))
    return spy


def store_held(days_ago, session_id="S-003"):
    return SessionStore(days_ago=days_ago, session_id=session_id)


def test_a_store_with_a_date_sends_it_on_every_read_of_the_record(through_the_tools):
    tools.list_patient_visits(store_held(300), MRN)
    tools.retrieve_lab_result(store_held(300), MRN)
    tools.retrieve_medication(store_held(300), MRN)
    tools.check_allergy_history(store_held(300), MRN)
    tools.check_immunization_status(store_held(300), MRN)
    tools.get_outbreak_alert(store_held(300), NATIONALITY)
    tools.recall_past_conversations(store_held(300), MRN)
    tools.fetch_patient_emr(store_held(300), MRN)
    sent = [kwargs["headers"][SESSION_DAYS_AGO_HEADER] for _url, kwargs in through_the_tools.sent]
    assert len(sent) == 8 and set(sent) == {"300"}


def test_a_store_with_no_date_sends_no_header(through_the_tools):
    tools.list_patient_visits(store_held(None), MRN)
    assert "headers" not in through_the_tools.sent[0][1]


def test_the_session_id_goes_with_the_date(through_the_tools):
    tools.recall_past_conversations(store_held(100, "S-003"), MRN)
    assert through_the_tools.sent[0][1]["headers"][SESSION_ID_HEADER] == "S-003"


def test_the_visit_list_the_assistant_reads_is_cut(through_the_tools):
    answered = tools.list_patient_visits(store_held(300), MRN)
    assert [visit["occurred_at"] for visit in answered["visits"]] == [
        (db.ANCHOR - timedelta(days=DAYS_AGO[FIRST])).isoformat()]


def test_a_later_encounter_reads_as_one_that_does_not_exist(through_the_tools):
    later_id = encounter_ids(through_the_tools.client)[THIRD]
    answered = tools.fetch_emr_visit(store_held(300), later_id)
    assert answered == {"encounter_id": later_id, "found": False}
    assert tools.fetch_encounter_records(store_held(300), later_id) == {"encounter_id": later_id, "found": False}


def test_the_labs_the_assistant_reads_are_cut(through_the_tools):
    answered = tools.retrieve_lab_result(store_held(300), MRN)
    assert {row["event_index"] for row in answered} == {FIRST}


def test_the_medications_the_assistant_reads_are_cut(through_the_tools):
    assert tools.retrieve_medication(store_held(300), MRN)["medications"] == []


def test_the_whole_record_the_assistant_reads_is_cut(through_the_tools):
    answered = tools.fetch_patient_emr(store_held(300), MRN)
    assert [event["event_index"] for event in answered["prior_record"]["timeline"]] == [FIRST]


def test_a_later_lab_order_fetched_by_id_fails_as_an_absent_one_does(through_the_tools):
    orders = asked(through_the_tools.client, f"/patients/{MRN}/lab-orders").json()
    later = next(row["order_id"] for row in orders if row["event_index"] == THIRD)
    with pytest.raises(Exception) as later_error:
        tools.get_lab_result(store_held(300), str(later))
    with pytest.raises(Exception) as absent_error:
        tools.get_lab_result(store_held(300), "999999")
    assert later_error.value.response.status_code == absent_error.value.response.status_code == 404


def test_past_conversations_the_assistant_recalls_are_cut(through_the_tools):
    answered = tools.recall_past_conversations(store_held(100, "S-003"), MRN)
    assert [row["session_id"] for row in answered["past_sessions"]] == ["S-001", "S-002"]


def test_a_store_with_no_date_reads_the_whole_record(through_the_tools):
    assert len(tools.list_patient_visits(store_held(None), MRN)["visits"]) == 3


# ---- the runner and the task carry the date -----------------------------------------------------------------


def _runner(tmp_path, days_ago, store):
    unit = SimpleNamespace(reset=lambda: None, turns=[], total_cost=0.0)
    task = SimpleNamespace(user=unit, assistant=unit, judge=None, segments=[], seed_id=f"{MRN}/S-003",
                           planned_turns=1, days_ago=days_ago)
    return Runner(task=task, output_dir=tmp_path, store=store)


def test_a_runner_gives_its_store_the_session_s_date(tmp_path):
    store = SessionStore()
    _runner(tmp_path, 240.0, store)
    assert store.days_ago == 240.0


def test_a_reset_keeps_the_session_s_date(tmp_path):
    store = SessionStore()
    runner = _runner(tmp_path, 240.0, store)
    runner.reset()
    assert store.days_ago == 240.0


def test_a_runner_for_an_undated_task_leaves_its_store_uncut(tmp_path):
    store = SessionStore(days_ago=5.0)
    _runner(tmp_path, None, store)
    assert store.days_ago is None


@pytest.mark.parametrize("offset, days", [("-8 months", 240), ("-2 weeks", 14), ("-0 days", 0), ("-1 year", 365)])
def test_a_stored_task_s_date_is_read_in_the_corpus_s_units(offset, days):
    assert session_days_ago({"seed_id": "PT1/S-001", "date_offset": offset}) == days


def test_a_stored_task_without_a_date_is_not_cut():
    assert session_days_ago({"seed_id": "PT1/S-001"}) is None


@pytest.mark.parametrize("offset", ["soon", "", None, "8 months", "+8 months"])
def test_a_stored_task_whose_date_cannot_be_read_is_refused(offset):
    with pytest.raises(ValueError, match="date_offset"):
        session_days_ago({"seed_id": "PT1/S-001", "date_offset": offset})


# ---- the real corpus: nothing later than a session is reachable from it --------------------------------------


def _event(chart_visit):
    metadata = chart_visit["metadata"]
    return SimpleNamespace(occurred_at=db.resolve_date_offset(metadata["date_offset"]), index=metadata["event_index"],
                           lab_results=chart_visit.get("lab_results") or [],
                           medications=chart_visit.get("medications") or [])


@pytest.fixture(scope="module")
def both_cohorts():
    return [(read(DATA_DIR / seeds), read(DATA_DIR / chart))
            for seeds, chart in (("session_seeds.json", "emr.json"), ("session_seeds_eval.json", "emr_eval.json"))]


def test_every_session_of_both_cohorts_has_a_date_the_tools_can_read(both_cohorts):
    for seeds, _chart_of in both_cohorts:
        for mrn, patient in seeds.items():
            for session in patient["sessions"]:
                assert session_days_ago({"seed_id": f"{mrn}/{session['session_id']}",
                                         "date_offset": session["date_offset"]}) is not None


def test_no_segment_links_a_visit_dated_after_its_own_session(both_cohorts):
    later = []
    for seeds, charts in both_cohorts:
        for mrn, patient in seeds.items():
            visits = {event["metadata"]["event_index"]: event for event in charts.get(mrn, [])}
            for session in patient["sessions"]:
                held = parse_date_offset_days_ago(session["date_offset"])
                for segment in session["segments"]:
                    later += [(mrn, session["session_id"], segment["segment_id"], index)
                              for index in segment.get("linked_emr_event_indices") or []
                              if index in visits
                              and parse_date_offset_days_ago(visits[index]["metadata"]["date_offset"]) < held]
    assert later == []


def test_the_tools_can_show_no_segment_a_visit_a_lab_or_a_medication_from_after_its_session(both_cohorts):
    """For every segment of both cohorts, what the cut leaves is all dated on or before the session's day."""
    shown_after, hidden, segments = [], 0, 0
    for seeds, charts in both_cohorts:
        for mrn, patient in seeds.items():
            events = [_event(visit) for visit in charts.get(mrn, [])]
            for session in patient["sessions"]:
                cutoff = chat_day_cutoff(parse_date_offset_days_ago(session["date_offset"]), db.ANCHOR)
                known = recorded_by_chat(events, cutoff)
                hidden += (len(events) - len(known)) * len(session["segments"])
                segments += len(session["segments"])
                shown_after += [(mrn, session["session_id"], event.index) for event in known
                                if event.occurred_at > cutoff]
    assert shown_after == [] and segments > 16_000
    assert hidden > 50_000, "the corpus must hold later visits for the check to mean anything"


def test_every_visit_a_segment_links_is_visible_to_its_own_chat(both_cohorts):
    """The 1,000 linked visits dated the chat's own day are what the segments that mandate a visit tool look up."""
    hidden, same_day = [], 0
    for seeds, charts in both_cohorts:
        for mrn, patient in seeds.items():
            events = {event.index: event for event in map(_event, charts.get(mrn, []))}
            for session in patient["sessions"]:
                cutoff = chat_day_cutoff(parse_date_offset_days_ago(session["date_offset"]), db.ANCHOR)
                for segment in session["segments"]:
                    for index in segment.get("linked_emr_event_indices") or []:
                        if index not in events:
                            continue
                        same_day += events[index].occurred_at == cutoff
                        if not recorded_by_chat([events[index]], cutoff):
                            hidden.append((mrn, session["session_id"], segment["segment_id"], index))
    assert hidden == [] and same_day == 1000


def _held_on_or_after(recalled, asking):
    """Whether a recalled session was not held before the asking one: its day is later, or the same with a higher id."""
    recalled_days = parse_date_offset_days_ago(recalled.date_offset)
    asking_days = parse_date_offset_days_ago(asking["date_offset"])
    if recalled_days != asking_days:
        return recalled_days < asking_days
    return session_order(recalled.session_id) >= session_order(asking["session_id"])


def test_every_past_session_the_tools_recall_was_held_before_the_asking_one(both_cohorts):
    summaries = read(DATA_DIR / "past_session_summaries.json")
    wrong, recalled = [], 0
    for seeds, _charts in both_cohorts:
        for mrn, patient in seeds.items():
            held = [SimpleNamespace(session_id=row["session_id"], date_offset=row["date_offset"])
                    for row in summaries.get(mrn, [])]
            for session in patient["sessions"]:
                days = parse_date_offset_days_ago(session["date_offset"])
                for earlier in sessions_before_chat(held, days, session["session_id"]):
                    recalled += 1
                    if _held_on_or_after(earlier, session):
                        wrong.append((mrn, session["session_id"], earlier.session_id))
    assert wrong == [] and recalled > 0
