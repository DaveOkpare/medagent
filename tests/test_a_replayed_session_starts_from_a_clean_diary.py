"""A runner that is reset puts the clinic diary back, on every path that resets it.

The diary loses one slot in five to another patient and remembers that for the life of the process, so
a conversation replayed against a warm diary is not the conversation the first run had. Covers
`Runner.reset`, which is the one place every replay goes through, against the booking surface in a
FastAPI test client.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentinstruct.runner import Runner
from agentinstruct.session_store import SessionStore
from clinical import tools
from clinical.task import BOOKING_REFERENCE
from data.calendar_snapshot import day_in_snapshot
from medagent.appointments import _LOST_SLOTS, _slot_about_to_be_taken, router
from sampling.appointment_negotiation import booking_ref

TIER = "Primary Health Centre"
DAY = day_in_snapshot(30).timetuple().tm_yday
# One of the fifth of bookings that lose a slot, so the test exercises the loss rather than skipping it.
CONTENDED = booking_ref(("PT000002", "S-001", "SEG-01"), TIER, DAY)
OTHER_CONVERSATION = booking_ref(("PT000003", "S-001", "SEG-01"), TIER, DAY)


@pytest.fixture(autouse=True)
def the_sandbox(monkeypatch):
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    monkeypatch.setattr(tools, "BASE_URL", "")
    monkeypatch.setattr(tools, "requests", SimpleNamespace(
        request=client.request, get=client.get, post=client.post, ConnectionError=requests.ConnectionError))
    _LOST_SLOTS.clear()
    yield client
    _LOST_SLOTS.clear()


def _runner(tmp_path, restore_world=None, store=None):
    unit = SimpleNamespace(reset=lambda: None, turns=[], total_cost=0.0)
    task = SimpleNamespace(user=unit, assistant=unit, judge=None, segments=[], seed_id="PT2/S-001", planned_turns=1,
                           days_ago=None, max_linked_visit=0)
    return Runner(task=task, output_dir=tmp_path, store=store, restore_world=restore_world)


def _offered(client, reference):
    return [slot["slot_id"] for slot in client.get(
        "/appointments/availability", params={"booking_ref": reference, "urgency": "routine", "limit": 40}).json()]


def _lose_the_contended_slot(client, reference=CONTENDED):
    doomed = _slot_about_to_be_taken(reference, "routine")
    assert doomed is not None, "the booking under test must be one that loses a slot"
    refused = client.post("/appointments/book", json={
        "booking_ref": reference, "slot_id": doomed, "urgency": "routine", "reason_for_visit": "review"})
    assert refused.status_code == 409
    return doomed


# ---- the runner ---------------------------------------------------------------------------------


def test_a_runner_restores_the_world_when_it_is_built(tmp_path):
    calls = []
    _runner(tmp_path, restore_world=lambda: calls.append("restored"))
    assert calls == ["restored"]


def test_a_runner_restores_the_world_on_every_reset(tmp_path):
    calls = []
    runner = _runner(tmp_path, restore_world=lambda: calls.append("restored"))
    runner.reset()
    runner.reset()
    assert calls == ["restored"] * 3


def test_a_runner_with_nothing_to_restore_resets_as_before(tmp_path):
    _runner(tmp_path).reset()


def test_a_runner_restores_the_world_after_clearing_its_own_store(tmp_path):
    store = SessionStore(facts={BOOKING_REFERENCE: CONTENDED})
    seen = []
    runner = _runner(tmp_path, restore_world=lambda: seen.append(dict(store.facts)), store=store)
    runner.reset()
    assert seen[-1] == {}


# ---- the diary, against the booking surface -----------------------------------------------------


def test_resetting_the_runner_gives_back_the_slot_the_last_run_lost(tmp_path, the_sandbox):
    runner = _runner(tmp_path, restore_world=lambda: tools.reset_clinic_diary([CONTENDED]))
    opening = _offered(the_sandbox, CONTENDED)
    doomed = _lose_the_contended_slot(the_sandbox)
    assert doomed not in _offered(the_sandbox, CONTENDED), "a lost slot stays lost inside one run"
    runner.reset()
    assert _offered(the_sandbox, CONTENDED) == opening


def test_a_replay_without_the_reset_would_start_from_the_lost_slot(tmp_path, the_sandbox):
    _runner(tmp_path)
    doomed = _lose_the_contended_slot(the_sandbox)
    assert doomed not in _offered(the_sandbox, CONTENDED)


def test_resetting_the_runner_leaves_another_conversations_diary_alone(tmp_path, the_sandbox):
    other = _slot_about_to_be_taken(OTHER_CONVERSATION, "routine")
    assert other is not None, "the second booking under test must also be one that loses a slot"
    runner = _runner(tmp_path, restore_world=lambda: tools.reset_clinic_diary([CONTENDED]))
    _lose_the_contended_slot(the_sandbox)
    _lose_the_contended_slot(the_sandbox, OTHER_CONVERSATION)
    runner.reset()
    assert other not in _offered(the_sandbox, OTHER_CONVERSATION)


def test_a_reset_with_the_sandbox_down_does_not_stop_the_runner(tmp_path, monkeypatch):
    def down(*_args, **_kwargs):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(tools, "requests", SimpleNamespace(post=down, ConnectionError=requests.ConnectionError))
    runner = _runner(tmp_path, restore_world=lambda: tools.reset_clinic_diary([CONTENDED]))
    runner.reset()


# ---- the adapter wires it -----------------------------------------------------------------------


def _runner_from_a_stored_task(tmp_path, *booking_references):
    from clinical.task import ASSISTANT, USER, Sessions
    from data.corpus_files import write

    segments = [{"segment_id": f"SEG-0{number}", "estimated_turns": 1, "details": "d", BOOKING_REFERENCE: reference}
                for number, reference in enumerate(booking_references, start=1)]
    path = tmp_path / "task.json"
    write(path, {"seed_id": "PT000002/S-001", "prompts": {USER: "patient", ASSISTANT: "assistant"},
                 "segments": segments})
    return Sessions(talker=None, scorer=None, output_dir=tmp_path).runner_for(path)


def test_a_runner_built_by_the_adapter_restores_the_diary_when_it_is_reset(tmp_path, the_sandbox):
    runner = _runner_from_a_stored_task(tmp_path, CONTENDED)
    opening = _offered(the_sandbox, CONTENDED)
    _lose_the_contended_slot(the_sandbox)
    runner.reset()
    assert _offered(the_sandbox, CONTENDED) == opening


def test_a_runner_built_by_the_adapter_restores_the_diary_when_it_is_built(tmp_path, the_sandbox):
    _lose_the_contended_slot(the_sandbox)
    _runner_from_a_stored_task(tmp_path, CONTENDED)
    assert CONTENDED not in _LOST_SLOTS


def test_the_adapter_restores_every_segments_diary_not_only_the_first(tmp_path, the_sandbox):
    _lose_the_contended_slot(the_sandbox)
    _runner_from_a_stored_task(tmp_path, OTHER_CONVERSATION, CONTENDED).reset()
    assert CONTENDED not in _LOST_SLOTS
