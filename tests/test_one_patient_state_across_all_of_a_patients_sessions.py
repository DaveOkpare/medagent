"""A patient's state is one state across all of their sessions, updated serially as the sessions run.

Offline, through the real chain: a stored task per session -> `clinical.task.Sessions.runner_for` ->
`agentinstruct.runner.Runner` -> the real tool layer -> the sandbox's FastAPI app behind a test client.
Only the edges are replaced: one scripted client plays the patient and the assistant, and the
assistant's calls to `update_user_data`, `get_user_data` and `list_patient_visits` are the script of
each session. Three sessions of one patient run in order, then a second patient, then replays.
"""

import json
import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentinstruct.session_store import SessionStore
from agentinstruct.state_ledger import LEDGER_SUFFIX, StateLedger
from clinical import tools
from clinical.task import ASSISTANT, USER, Sessions, task_paths
from data import patients_store
from data.corpus_files import DATA_DIR, read
from sandbox import db
from sandbox.api import app
from sandbox.session_clock import was_held_before
from schema.EMR import EMRTimelineEvent as EMRTimelineEventModel
from schema.patients import PatientBiodata

ONE, ANOTHER = "PT000003", "PT000648"
ALLERGY = [{"drug": "penicillin", "reaction": "rash"}]
METFORMIN = {"metformin": "500 mg twice a day"}
GET_ALL = ("get_user_data", {"patient_id": ONE})
FIRST_FACTS = {"complaint": "cough for three days", "allergies": ALLERGY, "medications": METFORMIN}
SESSION_DAYS = {"S-001": 300, "S-002": 100, "S-003": 30}

FIRST_SESSION = [
    GET_ALL,
    ("update_user_data", {"field": "complaint", "value": "cough for three days"}),
    ("update_user_data", {"field": "allergies", "value": ALLERGY}),
    ("update_user_data", {"field": "medications", "value": METFORMIN}),
    ("list_patient_visits", {"patient_id": ONE}),
]
SECOND_SESSION = [
    GET_ALL,
    ("update_user_data", {"field": "complaint", "value": "fever since yesterday"}),
    ("update_user_data", {"field": "allergies", "value": ""}),
    ("update_user_data", {"field": "plan", "value": "review in a week"}),
    ("list_patient_visits", {"patient_id": ONE}),
    GET_ALL,
]
THIRD_SESSION = [GET_ALL, ("list_patient_visits", {"patient_id": ONE})]
READ_ONLY = [GET_ALL]


# ==========================================================================
# THE SCRIPTED CAST
# ==========================================================================

def _completion(message):
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _said(content):
    return SimpleNamespace(content=content, tool_calls=None, reasoning_content=None, parsed=None)


def _asks(call_id, name, arguments):
    call = SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(arguments)))
    return SimpleNamespace(content=None, tool_calls=[call], reasoning_content=None, parsed=None)


class ScriptedCast:
    """Plays the patient and the assistant of every session, told apart by the system prompt each began with.

    The assistant makes the calls of its session's script, one after another, then says it is done.
    """

    def __init__(self):
        self.roles, self.scripts = {}, {}

    def enrol(self, seed_id, prompts, script):
        self.roles[prompts[USER]] = (USER, seed_id)
        self.roles[prompts[ASSISTANT]] = (ASSISTANT, seed_id)
        self.scripts[seed_id] = script

    def complete(self, messages, tools, response_format):
        role, seed_id = self.roles[messages[0]["content"]]
        if role == USER:
            return _completion(_said("Hello, I need some help."))
        last_user = max(index for index, message in enumerate(messages) if message["role"] == "user")
        made = sum(message["role"] == "tool" for message in messages[last_user:])
        script = self.scripts[seed_id]
        if made < len(script):
            name, arguments = script[made]
            return _completion(_asks(f"call_{seed_id}_{len(messages)}", name, arguments))
        return _completion(_said("Noted."))


def _decoded(result):
    """A tool's answer: JSON where it is JSON, the sentence it is otherwise (`update_user_data` answers in words)."""
    try:
        return json.loads(result)
    except json.JSONDecodeError:
        return result


def _calls_made(trace):
    """Each tool call the assistant made, as (name, arguments, decoded result), in order."""
    for turn in trace["agent_turns"]:
        results = {m["tool_call_id"]: m["content"] for m in turn["messages"] if m["role"] == "tool"}
        for message in turn["messages"]:
            for call in message.get("tool_calls") or []:
                yield (call["function"]["name"], json.loads(call["function"]["arguments"]),
                       _decoded(results[call["id"]]))


def state_read(calls, which=0):
    """The patient state a session's n-th `get_user_data` returned."""
    reads = [result for name, _arguments, result in calls if name == "get_user_data"]
    return reads[which]["patient_state"]


def visits_seen(calls):
    return [result["visits"] for name, _arguments, result in calls if name == "list_patient_visits"][0]


# ==========================================================================
# THE WORLD: A SANDBOX HOLDING ONE PATIENT'S RECORD, AND A DIRECTORY FOR THE TRACES
# ==========================================================================

@cache
def _the_patient_s_visits():
    return read(DATA_DIR / "emr.json")[ONE]


@pytest.fixture
def world(tmp_path, monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        record = next(p for p in patients_store.load_patients() if p["mrn_no"] == ONE)
        patient = db._patient_row(PatientBiodata.model_validate(record), {}, db.ANCHOR)
        session.add(patient)
        for event in _the_patient_s_visits():
            session.add(db._emr_row(EMRTimelineEventModel.model_validate(event), patient, {}, db.ANCHOR))
        session.commit()
    monkeypatch.setattr(db, "engine", engine)
    client = TestClient(app)
    monkeypatch.setattr(tools, "BASE_URL", "")
    monkeypatch.setattr(tools, "requests", SimpleNamespace(
        request=client.request, get=client.get, post=client.post, ConnectionError=requests.ConnectionError))
    return World(tmp_path)


class World:
    def __init__(self, directory):
        self.directory, self.cast, self.traces = directory, ScriptedCast(), directory / "traces"
        self.sessions = Sessions(talker=self.cast, scorer=self.cast, output_dir=self.traces)

    def task_file(self, seed_id, days_ago, script):
        prompts = {USER: f"patient of {seed_id}", ASSISTANT: f"assistant of {seed_id}"}
        self.cast.enrol(seed_id, prompts, script)
        path = self.directory / f"{seed_id.replace('/', '_')}.json"
        path.write_text(json.dumps({
            "seed_id": seed_id, "date_offset": f"-{days_ago} days", "prompts": prompts,
            "segments": [{"segment_id": "SEG-01", "estimated_turns": 1, "details": "A short consultation."}]}))
        return path

    def run(self, mrn, session_id, script, days_ago=None):
        """Run one session of a patient as a fresh runner would, and say what its assistant was shown."""
        path = self.task_file(f"{mrn}/{session_id}", days_ago or SESSION_DAYS.get(session_id, 10), script)
        runner = self.sessions.runner_for(path)
        trace = runner.run()
        assert trace["status"] == "COMPLETED"
        return list(_calls_made(trace))

    def ledger_entries(self, mrn):
        return read(self.traces / f"{mrn}{LEDGER_SUFFIX}")

    def run_three_sessions(self):
        return (self.run(ONE, "S-001", FIRST_SESSION), self.run(ONE, "S-002", SECOND_SESSION),
                self.run(ONE, "S-003", THIRD_SESSION))


# ==========================================================================
# (a) THE SECOND SESSION BEGINS WITH WHAT THE FIRST LEFT
# ==========================================================================

def test_the_first_session_begins_with_nothing_known(world):
    assert state_read(world.run(ONE, "S-001", FIRST_SESSION)) == {}


def test_the_second_session_s_first_read_returns_the_facts_the_first_wrote(world):
    world.run(ONE, "S-001", FIRST_SESSION)
    assert state_read(world.run(ONE, "S-002", SECOND_SESSION)) == FIRST_FACTS


def test_the_second_session_s_reads_are_the_tools_own_not_a_replay_of_the_trace(world):
    world.run(ONE, "S-001", FIRST_SESSION)
    calls = world.run(ONE, "S-002", SECOND_SESSION)
    first_read = next(result for name, _arguments, result in calls if name == "get_user_data")
    assert first_read["fields_held"] == ["allergies", "complaint", "medications"]


# ==========================================================================
# (b) THE THIRD SESSION SEES BOTH
# ==========================================================================

def test_the_third_session_sees_what_the_first_wrote_and_what_the_second_wrote(world):
    _first, _second, third = world.run_three_sessions()
    seen = state_read(third)
    assert seen["medications"] == METFORMIN and seen["plan"] == "review in a week"


def test_the_third_session_sees_the_second_s_end_state_whole(world):
    _first, second, third = world.run_three_sessions()
    assert state_read(third) == state_read(second, 1)
    assert state_read(third) == {"complaint": "fever since yesterday", "medications": METFORMIN,
                                 "plan": "review in a week"}


# ==========================================================================
# (e) EACH UPDATE REPLACES ITS OWN FIELD AND LEAVES THE OTHERS; FORGETTING IS AN EXPLICIT WRITE
# ==========================================================================

def test_a_field_written_again_in_a_later_session_replaces_the_old_value(world):
    _first, _second, third = world.run_three_sessions()
    assert state_read(third)["complaint"] == "fever since yesterday"


def test_a_field_a_later_session_does_not_write_is_left_as_it_was(world):
    _first, _second, third = world.run_three_sessions()
    assert state_read(third)["medications"] == METFORMIN


def test_a_field_is_forgotten_only_by_an_explicit_empty_write(world):
    _first, second, third = world.run_three_sessions()
    assert "allergies" in state_read(second) and "allergies" not in state_read(second, 1)
    assert "allergies" not in state_read(third)


def test_a_session_that_writes_nothing_hands_its_predecessor_s_state_on(world):
    world.run(ONE, "S-001", FIRST_SESSION)
    world.run(ONE, "S-002", READ_ONLY)
    assert state_read(world.run(ONE, "S-003", READ_ONLY)) == FIRST_FACTS


# ==========================================================================
# (c) A REPLAYED SESSION STARTS FROM THE STATE AS IT STOOD BEFORE IT
# ==========================================================================

def test_a_fact_written_in_the_second_session_is_not_there_when_the_first_is_replayed(world):
    world.run_three_sessions()
    replayed = world.run(ONE, "S-001", READ_ONLY)
    assert state_read(replayed) == {}


def test_a_replayed_session_starts_from_the_same_state_each_time(world):
    world.run(ONE, "S-001", FIRST_SESSION)
    starts = [state_read(world.run(ONE, "S-002", SECOND_SESSION)) for _ in range(3)]
    assert starts == [FIRST_FACTS] * 3


def test_a_replayed_session_does_not_start_from_its_own_earlier_run(world):
    world.run(ONE, "S-001", FIRST_SESSION)
    world.run(ONE, "S-002", SECOND_SESSION)
    replayed = world.run(ONE, "S-002", READ_ONLY)
    assert "plan" not in state_read(replayed) and state_read(replayed)["complaint"] == "cough for three days"


def test_a_runner_reset_puts_the_state_back_to_what_stood_before_it(world):
    world.run(ONE, "S-001", FIRST_SESSION)
    path = world.task_file(f"{ONE}/S-002", SESSION_DAYS["S-002"], SECOND_SESSION)
    runner = world.sessions.runner_for(path)
    runner.run()
    assert "plan" in runner.store.patient_state
    runner.reset()
    assert runner.store.patient_state == FIRST_FACTS
    assert state_read(list(_calls_made(runner.run()))) == FIRST_FACTS


def test_replaying_the_first_session_forgets_what_the_later_ones_wrote_until_they_run_again(world):
    world.run_three_sessions()
    world.run(ONE, "S-001", READ_ONLY)
    assert set(world.ledger_entries(ONE)) == {"S-001"}


def test_the_second_session_run_again_after_a_replay_builds_on_the_replay(world):
    world.run_three_sessions()
    world.run(ONE, "S-001", [GET_ALL, ("update_user_data", {"field": "complaint", "value": "headache"})])
    assert state_read(world.run(ONE, "S-002", READ_ONLY))["complaint"] == "headache"


def test_a_runner_built_early_still_starts_from_what_the_sessions_before_it_wrote(world):
    """Runners are built up front, then run in order: the state is taken when the session starts."""
    early = world.sessions.runner_for(world.task_file(f"{ONE}/S-002", SESSION_DAYS["S-002"], READ_ONLY))
    world.run(ONE, "S-001", FIRST_SESSION)
    assert state_read(list(_calls_made(early.run()))) == FIRST_FACTS


# ==========================================================================
# (d) TWO PATIENTS' STATES NEVER MIX
# ==========================================================================

def test_another_patient_s_first_session_starts_empty_whatever_the_first_patient_wrote(world):
    world.run_three_sessions()
    assert state_read(world.run(ANOTHER, "S-001", [("get_user_data", {"patient_id": ANOTHER})])) == {}


def test_two_patients_sessions_taking_turns_never_see_each_others_writes(world):
    other = [("get_user_data", {"patient_id": ANOTHER}),
             ("update_user_data", {"field": "complaint", "value": "headache"}),
             ("update_user_data", {"field": "pregnancy", "value": "28 weeks"})]
    world.run(ONE, "S-001", FIRST_SESSION)
    world.run(ANOTHER, "S-001", other)
    second = world.run(ONE, "S-002", SECOND_SESSION)
    other_second = world.run(ANOTHER, "S-002", [("get_user_data", {"patient_id": ANOTHER})])
    assert state_read(second) == FIRST_FACTS
    assert state_read(other_second) == {"complaint": "headache", "pregnancy": "28 weeks"}


def test_replaying_one_patient_leaves_the_other_s_ledger_alone(world):
    world.run_three_sessions()
    world.run(ANOTHER, "S-001", [("update_user_data", {"field": "complaint", "value": "headache"})])
    world.run(ANOTHER, "S-002", [("update_user_data", {"field": "plan", "value": "rest"})])
    world.run(ONE, "S-001", READ_ONLY)
    assert set(world.ledger_entries(ANOTHER)) == {"S-001", "S-002"}


def test_each_patient_has_a_ledger_file_of_their_own(world):
    world.run(ONE, "S-001", FIRST_SESSION)
    world.run(ANOTHER, "S-001", [("update_user_data", {"field": "complaint", "value": "headache"})])
    assert (world.traces / f"{ONE}{LEDGER_SUFFIX}").exists() and (world.traces / f"{ANOTHER}{LEDGER_SUFFIX}").exists()


# ==========================================================================
# THE SAME RUN THROUGH THE SANDBOX: EACH SESSION SEES ONLY THE RECORD BEFORE ITS OWN DAY
# ==========================================================================

def test_each_session_is_shown_only_the_visits_recorded_before_its_own_day(world):
    first, second, third = world.run_three_sessions()
    assert [len(visits_seen(calls)) for calls in (first, second, third)] == [1, 2, 3]


# ==========================================================================
# THE LEDGER ITSELF
# ==========================================================================

def test_a_ledger_hands_out_copies_so_a_write_cannot_reach_it():
    ledger = StateLedger()
    ledger.record("P", "S-001", 10, {"allergies": [{"drug": "penicillin"}]})
    ledger.state_before("P", "S-002", 5)["allergies"].append("sulfa")
    assert ledger.state_before("P", "S-002", 5) == {"allergies": [{"drug": "penicillin"}]}


def test_a_ledger_records_a_copy_so_a_later_write_cannot_reach_it():
    ledger, state = StateLedger(), {"plan": ["rest"]}
    ledger.record("P", "S-001", 10, state)
    state["plan"].append("fluids")
    assert ledger.state_before("P", "S-002", 5) == {"plan": ["rest"]}


def test_a_session_reads_the_latest_of_the_sessions_before_it_not_the_first():
    ledger = StateLedger()
    for session_id, days, plan in (("S-001", 30, "a"), ("S-002", 20, "b"), ("S-003", 10, "c")):
        ledger.record("P", session_id, days, {"plan": plan})
    assert ledger.state_before("P", "S-004", 5) == {"plan": "c"}
    assert ledger.state_before("P", "S-003", 10) == {"plan": "b"}


def test_a_session_never_reads_its_own_entry_or_a_later_one():
    ledger = StateLedger()
    ledger.record("P", "S-002", 20, {"plan": "own"})
    ledger.record("P", "S-003", 10, {"plan": "later"})
    assert ledger.state_before("P", "S-002", 20) == {}


def test_the_first_session_of_a_patient_starts_empty():
    assert StateLedger().state_before("P", "S-001", 30) == {}


def test_ids_two_digits_long_follow_ids_one_digit_long():
    ledger = StateLedger()
    ledger.record("P", "S-9", 30, {"plan": "nine"})
    ledger.record("P", "S-10", 30, {"plan": "ten"})
    assert ledger.state_before("P", "S-11", 30) == {"plan": "ten"}


def test_sessions_of_one_day_follow_one_another_by_id():
    ledger = StateLedger()
    ledger.record("P", "S-006", 180, {"plan": "six"})
    ledger.record("P", "S-007", 180, {"plan": "seven"})
    assert ledger.state_before("P", "S-008", 180) == {"plan": "seven"}
    assert ledger.state_before("P", "S-007", 180) == {"plan": "six"}


def test_a_session_dated_before_one_with_a_lower_id_is_read_by_its_date():
    """138 patients have an S-001 dated after their S-002: the earlier day is the earlier session."""
    ledger = StateLedger()
    ledger.record("P", "S-002", 690, {"plan": "held first"})
    assert ledger.state_before("P", "S-001", 674) == {"plan": "held first"}
    ledger.record("P", "S-001", 674, {"plan": "held second"})
    assert ledger.state_before("P", "S-002", 690) == {}


def test_without_dates_the_ids_order_the_sessions():
    ledger = StateLedger()
    ledger.record("P", "S-001", None, {"plan": "one"})
    assert ledger.state_before("P", "S-002", None) == {"plan": "one"}
    assert ledger.state_before("P", "S-001", None) == {}


def test_dropping_after_a_session_keeps_it_and_those_before_it():
    ledger = StateLedger()
    for session_id, days in (("S-001", 30), ("S-002", 20), ("S-003", 10)):
        ledger.record("P", session_id, days, {"plan": session_id})
    ledger.drop_after("P", "S-002", 20)
    assert ledger.state_before("P", "S-004", 1) == {"plan": "S-002"}
    assert ledger.state_before("P", "S-003", 10) == {"plan": "S-002"}


def test_a_ledger_in_a_directory_is_read_by_another_ledger_there(tmp_path):
    StateLedger(tmp_path).record("P", "S-001", 30, {"plan": "kept"})
    assert StateLedger(tmp_path).state_before("P", "S-002", 20) == {"plan": "kept"}


def test_a_ledger_makes_the_directory_it_writes_to(tmp_path):
    StateLedger(tmp_path / "not" / "yet").record("P", "S-001", 30, {})
    assert (tmp_path / "not" / "yet" / f"P{LEDGER_SUFFIX}").exists()


@pytest.mark.parametrize("held, held_id, asking, asking_id, expected", [
    (30, "S-001", 20, "S-002", True), (20, "S-002", 30, "S-001", False),
    (20, "S-001", 20, "S-002", True), (20, "S-002", 20, "S-001", False), (20, "S-002", 20, "S-002", False),
    (20, "S-001", 20, None, False), (None, "S-001", 20, "S-002", True), (20, "S-003", None, "S-002", False),
    (690, "S-002", 674, "S-001", True)])
def test_a_session_was_held_before_another_by_day_then_by_id(held, held_id, asking, asking_id, expected):
    assert was_held_before(held, held_id, asking, asking_id) is expected


# ==========================================================================
# THE STORE
# ==========================================================================

def test_a_store_with_no_ledger_keeps_its_state_to_itself():
    one, another = SessionStore(session_id="S-001"), SessionStore(session_id="S-002")
    one.patient_state["complaint"] = "cough"
    one.flush()
    assert another.patient_state == {} and not one.carries_state_between_sessions


def test_a_store_for_a_seed_without_a_session_part_keeps_its_state_to_itself(tmp_path):
    assert not SessionStore.for_session("PT1", tmp_path).carries_state_between_sessions


def test_a_store_for_a_session_shares_its_patient_state(tmp_path):
    earlier = SessionStore.for_session("PT1/S-001", tmp_path, days_ago=30)
    earlier.patient_state["complaint"] = "cough"
    earlier.flush()
    assert SessionStore.for_session("PT1/S-002", tmp_path, days_ago=20).patient_state == {"complaint": "cough"}


def test_clearing_a_store_returns_it_to_the_state_before_its_session(tmp_path):
    SessionStore.for_session("PT1/S-001", tmp_path, days_ago=30).record("update_user_data", {})
    earlier = SessionStore.for_session("PT1/S-001", tmp_path, days_ago=30)
    earlier.patient_state["complaint"] = "cough"
    earlier.flush()
    later = SessionStore.for_session("PT1/S-002", tmp_path, days_ago=20)
    later.patient_state["plan"] = "rest"
    later.clear()
    assert later.patient_state == {"complaint": "cough"} and later.calls == {}


def test_the_trace_records_the_state_a_session_ended_with(tmp_path):
    store = SessionStore.for_session("PT1/S-001", tmp_path, days_ago=30)
    store.patient_state["complaint"] = "cough"
    assert store.as_json() == {"patient_state": {"complaint": "cough"}}


# ==========================================================================
# THE ORDER A RUN TAKES
# ==========================================================================

def _task(directory, seed_id, date_offset):
    stored = {"seed_id": seed_id, "prompts": {}, "segments": []}
    if date_offset:
        stored["date_offset"] = date_offset
    (directory / f"{seed_id.replace('/', '_')}.json").write_text(json.dumps(stored))


def test_a_run_takes_a_patient_s_sessions_in_the_order_they_were_held(tmp_path):
    _task(tmp_path, "PT1/S-001", "-674 days")
    _task(tmp_path, "PT1/S-002", "-23 months")
    _task(tmp_path, "PT1/S-003", "-22 months")
    _task(tmp_path, "PT0/S-009", "-1 days")
    ordered = [path.stem for path in task_paths([tmp_path])]
    assert ordered == ["PT0_S-009", "PT1_S-002", "PT1_S-001", "PT1_S-003"]


def test_sessions_of_one_day_run_by_id_and_ten_follows_nine(tmp_path):
    _task(tmp_path, "PT1/S-10", "-6 months")
    _task(tmp_path, "PT1/S-9", "-6 months")
    assert [path.stem for path in task_paths([tmp_path])] == ["PT1_S-9", "PT1_S-10"]


def test_task_files_without_dates_run_by_id(tmp_path):
    _task(tmp_path, "PT1/S-002", None)
    _task(tmp_path, "PT1/S-001", None)
    assert [path.stem for path in task_paths([tmp_path])] == ["PT1_S-001", "PT1_S-002"]
