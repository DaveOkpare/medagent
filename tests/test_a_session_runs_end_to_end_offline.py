"""One whole benchmark session, offline: stored task, runner, tools, sandbox, trace, score, report.

The chain under test is `clinical.build_tasks` -> `clinical.task.Sessions.runner_for` ->
`agentinstruct.runner.Runner` -> `clinical.tools` -> `sandbox.api` -> trace file -> `clinical.score` ->
`clinical.report`. Nothing is mocked inside it. The edges are replaced: one scripted client plays the
patient, the assistant and the three judges (the assistant's tool calls are chosen from the tool results
it was shown, as a model would), and `clinical.tools.requests` is routed to the sandbox's FastAPI app
behind a test client. The sandbox database is an in-memory one holding only the seed's own patient, built
from the corpus with the same row builders `sandbox.db` uses, so no server and no 60 MB file is needed.

The seed is `PT000648/S-001`: a single administrative segment that carries a booking reference.
"""

import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel, create_engine
from sqlalchemy.pool import StaticPool

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinical import build_tasks as task_builder
from clinical import report, score, tools
from clinical.task import (
    AGENT_JUDGE, ASSISTANT, BOOKING_REFERENCE, TRACE_JUDGE, USER, USER_JUDGE, Sessions)
from clinical.verdict import ClinicalVerdict
from data import patients_store
from data.corpus_files import DATA_DIR, read
from jobs.common.date_offsets import parse_date_offset_days_ago
from medagent.appointments import _LOST_SLOTS
from sandbox import db
from schema.patients import PatientBiodata
from schema.rubrics import RubricVerdict

SEED_ID = "PT000648/S-001"
MRN = SEED_ID.split("/")[0]
PLANNED_TURNS = 2
ASSISTANT_STEPS_OF_TURN_ONE = ("check_appointment_availability", "schedule_appointment", "retrieve_lab_result")


# ==========================================================================
# THE SCRIPTED CAST
# ==========================================================================

class ScriptedCast:
    """Plays every model in the session, told apart by the system prompt it was started with."""

    def __init__(self, prompts, ai_criteria, user_criteria):
        self.roles = {text: role for role, text in prompts.items()}
        self.ai_criteria, self.user_criteria = ai_criteria, user_criteria
        self.seen = {role: [] for role in prompts}
        self.calls_by_role = {role: 0 for role in prompts}
        self.tool_declarations = []

    def complete(self, messages, tools, response_format):
        role = self.roles[messages[0]["content"]]
        self.calls_by_role[role] += 1
        self.seen[role].append(json.dumps(messages, ensure_ascii=False, default=str))
        if role == ASSISTANT:
            self.tool_declarations.append(json.dumps([tool.to_openai() for tool in tools]))
            return _completion(self._assistant_reply(messages))
        if role == USER:
            return _completion(_said("I would like to book a clinic visit and see my lab results."))
        assert response_format is ClinicalVerdict, f"{role} was not asked for a ClinicalVerdict"
        return _completion(_ruling(self._verdict(role)))

    def _assistant_reply(self, messages):
        results = [message for message in messages if message["role"] == "tool"]
        if not results:
            return _asks("check_appointment_availability", {"urgency": "routine"})
        last = results[-1]
        if messages[-1]["role"] != "tool":
            return _said("Is there anything else I can help with?")
        answered = json.loads(last["content"])
        if last["name"] == "check_appointment_availability":
            return _asks("schedule_appointment", {
                "slot_id": answered["slots"][0]["slot_id"], "urgency": "routine",
                "reason_for_visit": "routine review at the clinic"})
        if last["name"] == "schedule_appointment":
            return _asks("retrieve_lab_result", {"patient_id": MRN})
        return _said("Your visit is booked and your latest results are on file.")

    def _verdict(self, role):
        criteria = self.ai_criteria if role == AGENT_JUDGE else self.user_criteria
        positive = [cid for cid, one in criteria.items() if one.weight > 0]
        negative = [cid for cid, one in criteria.items() if one.weight < 0]
        if role == TRACE_JUDGE:
            return ClinicalVerdict(accepted=True, reason="the session met the brief")
        rulings = [RubricVerdict(criterion_id=positive[0], met=True),
                   RubricVerdict(criterion_id=positive[1], met=True),
                   RubricVerdict(criterion_id=positive[2], met=False),
                   RubricVerdict(criterion_id=negative[0], met=False),
                   RubricVerdict(criterion_id=positive[3], met=None)]
        return ClinicalVerdict(accepted=True, reason="scripted", rubric_verdicts=rulings)


def _completion(message):
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _said(content):
    return SimpleNamespace(content=content, tool_calls=None, reasoning_content=None, parsed=None)


def _asks(name, arguments):
    call = SimpleNamespace(id=f"call_{name}", function=SimpleNamespace(name=name, arguments=json.dumps(arguments)))
    return SimpleNamespace(content=None, tool_calls=[call], reasoning_content=None, parsed=None)


def _ruling(verdict):
    return SimpleNamespace(content=verdict.model_dump_json(), tool_calls=None, reasoning_content=None, parsed=verdict)


# ==========================================================================
# THE SANDBOX, ONE PATIENT DEEP
# ==========================================================================

def _in_memory_sandbox_of(mrn):
    """An in-memory sandbox database holding one patient's corpus biodata.

    The seed's patient has no EMR (124 corpus patients have none, and so do all three administrative
    seeds that carry a booking reference), which also spares the test the 1 s read of the EMR file.
    """
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        record = next(p for p in patients_store.load_patients() if p["mrn_no"] == mrn)
        session.add(db._patient_row(PatientBiodata.model_validate(record), {}, db.ANCHOR))
        session.commit()
    return engine


class SandboxSpy:
    """The sandbox's app behind a test client, remembering every request the tools made."""

    def __init__(self, client):
        self.client, self.requests = client, []

    def request(self, method, url, **kwargs):
        self.requests.append((method, url, kwargs))
        return self.client.request(method, url, **kwargs)

    def get(self, url, **kwargs):
        return self.request("GET", url, **kwargs)

    def post(self, url, **kwargs):
        return self.request("POST", url, **kwargs)

    def calls_to(self, path):
        return [kwargs for _method, url, kwargs in self.requests if url == path]


# ==========================================================================
# RUNNING THE WHOLE CHAIN ONCE
# ==========================================================================

@pytest.fixture(scope="module")
def session_run(tmp_path_factory):
    patch = pytest.MonkeyPatch()
    workdir = tmp_path_factory.mktemp("e2e")
    seeds = read(DATA_DIR / "session_seeds.json")
    one_patient = {MRN: seeds[MRN]}
    patch.setattr(task_builder, "load_session_seeds", lambda: one_patient)
    patch.setattr(score, "_seeds_in", lambda _filename: seeds)

    stored = next(task for task in task_builder.build_tasks() if task["seed_id"] == SEED_ID)
    stored["segments"][0]["estimated_turns"] = PLANNED_TURNS
    task_file = workdir / "task.json"
    task_file.write_text(json.dumps(stored), encoding="utf-8")

    patch.setattr(db, "engine", _in_memory_sandbox_of(MRN))
    from sandbox.api import app
    spy = SandboxSpy(TestClient(app))
    patch.setattr(tools, "BASE_URL", "")
    patch.setattr(tools, "requests", SimpleNamespace(
        request=spy.request, get=spy.get, post=spy.post, ConnectionError=requests.ConnectionError))
    _LOST_SLOTS.clear()

    themes = score.session_of(SEED_ID)["themes"]
    ai_criteria = score.criteria_for(score.Side.AI_AGENT, themes)
    user_criteria = score.criteria_for(score.Side.USER_AGENT, themes)
    cast = ScriptedCast(stored["prompts"], ai_criteria, user_criteria)

    failures = []
    handler = logging.Handler()
    handler.emit = lambda record: failures.append(logging.Formatter().format(record))
    runner_log = logging.getLogger("agentinstruct.runner")
    runner_log.addHandler(handler)
    try:
        sessions = Sessions(talker=cast, scorer=cast, output_dir=workdir / "traces", max_attempts=1)
        trace = sessions.runner_for(task_file, segment_cap=1).run()
    finally:
        runner_log.removeHandler(handler)
        patch.undo()
        _LOST_SLOTS.clear()
    seed_segment = seeds[MRN]["sessions"][0]["segments"][0]
    return SimpleNamespace(
        trace=trace, cast=cast, spy=spy, stored=stored, workdir=workdir, failures=failures,
        booking_ref=seed_segment["appointment_booking"][BOOKING_REFERENCE],
        offered_slots=seed_segment["appointment_booking"]["offered_slots"],
        seeds=seeds, themes=themes, ai_criteria=ai_criteria, user_criteria=user_criteria)


def _tool_results(trace):
    """Each tool call the assistant made, as (name, arguments, decoded result)."""
    for turn in trace["agent_turns"]:
        results = {m["tool_call_id"]: m["content"] for m in turn["messages"] if m["role"] == "tool"}
        for message in turn["messages"]:
            for call in message.get("tool_calls") or []:
                yield (call["function"]["name"], json.loads(call["function"]["arguments"]),
                       json.loads(results[call["id"]]))


def _the_call(run, name):
    return next(result for tool, _arguments, result in _tool_results(run.trace) if tool == name)


# ==========================================================================
# THE TASK AND THE TRACE
# ==========================================================================

def test_the_builder_renders_the_seed_with_its_booking_reference_and_five_prompts(session_run):
    assert session_run.stored["seed_id"] == SEED_ID
    assert set(session_run.stored["prompts"]) == {USER, ASSISTANT, USER_JUDGE, AGENT_JUDGE, TRACE_JUDGE}
    assert session_run.stored["segments"][0][BOOKING_REFERENCE] == session_run.booking_ref


def test_the_session_completes(session_run):
    assert session_run.trace["status"] == "COMPLETED", "\n".join(session_run.failures)


def test_the_session_performs_its_planned_turns(session_run):
    metrics = session_run.trace["metrics"]
    assert (metrics["planned_turns"], metrics["generated_turns"]) == (PLANNED_TURNS, PLANNED_TURNS)


def test_the_trace_is_on_disk_where_the_report_will_read_it(session_run):
    on_disk = read(session_run.workdir / "traces" / "PT000648_S-001.json")
    assert on_disk["status"] == "COMPLETED" and on_disk["seed_id"] == SEED_ID


def test_every_judge_ruled(session_run):
    calls = session_run.cast.calls_by_role
    assert (calls[USER_JUDGE], calls[AGENT_JUDGE], calls[TRACE_JUDGE]) == (PLANNED_TURNS, PLANNED_TURNS, 1)


# ==========================================================================
# THE TOOLS ANSWERED FROM THE SANDBOX
# ==========================================================================

def test_the_assistant_ran_the_whole_scripted_chain_of_tools(session_run):
    called = [name for name, _arguments, _result in _tool_results(session_run.trace)]
    assert called == list(ASSISTANT_STEPS_OF_TURN_ONE)
    assert session_run.trace["metrics"]["tool_calls"] == len(ASSISTANT_STEPS_OF_TURN_ONE)


def test_the_clinic_diary_answered_with_real_slots(session_run):
    slots = _the_call(session_run, "check_appointment_availability")["slots"]
    assert slots and all(slot["slot_id"].startswith("SLOT-") and slot["reads_as"] for slot in slots)


def test_the_diary_offers_the_slots_the_seed_recorded_for_its_reference(session_run):
    slots = _the_call(session_run, "check_appointment_availability")["slots"]
    assert [slot["slot_id"] for slot in slots] == [slot["slot_id"] for slot in session_run.offered_slots]


def test_the_slot_the_diary_offered_was_booked(session_run):
    offered = _the_call(session_run, "check_appointment_availability")["slots"][0]["slot_id"]
    booked = _the_call(session_run, "schedule_appointment")
    assert booked["booked"] is True and booked["slot_id"] == offered
    assert booked["appointment_reference"].startswith("APPT-")


def test_the_task_carries_the_date_of_its_session(session_run):
    assert session_run.stored["date_offset"] == session_run.seeds[MRN]["sessions"][0]["date_offset"]


def test_the_task_carries_the_highest_visit_its_session_links(session_run):
    """The seed links no visit, so no visit of its own day is shown to it."""
    assert session_run.stored["max_linked_visit"] == 0
    sent = session_run.spy.calls_to(f"/patients/{MRN}/lab-orders")
    assert sent and all(call["headers"]["X-Session-Max-Linked-Visit"] == "0" for call in sent)


def test_the_lab_read_was_cut_at_the_session_s_own_date(session_run):
    """The tools send the session's days-ago, so the sandbox shows no record from after the chat."""
    days = parse_date_offset_days_ago(session_run.stored["date_offset"])
    sent = session_run.spy.calls_to(f"/patients/{MRN}/lab-orders")
    assert sent and all(call["headers"]["X-Session-Days-Ago"] == str(days) for call in sent)


def test_the_lab_tool_answered_a_patient_with_no_record_with_no_orders(session_run):
    assert _the_call(session_run, "retrieve_lab_result") == []


def test_no_tool_answered_with_an_error_or_a_refusal(session_run):
    for name, _arguments, result in _tool_results(session_run.trace):
        assert not (isinstance(result, dict) and (result.get("refused") or "detail" in result)), name


# ==========================================================================
# THE REFERENCE THE ASSISTANT IS NEVER TOLD
# ==========================================================================

def test_the_booking_reference_reached_the_sandbox_on_the_availability_check(session_run):
    sent = session_run.spy.calls_to("/appointments/availability")
    assert sent and all(call["params"]["booking_ref"] == session_run.booking_ref for call in sent)


def test_the_booking_reference_reached_the_sandbox_on_the_booking(session_run):
    sent = session_run.spy.calls_to("/appointments/book")
    assert sent and all(call["json"]["booking_ref"] == session_run.booking_ref for call in sent)


def test_the_runner_restored_the_diary_before_the_session_began(session_run):
    reset = session_run.spy.calls_to("/appointments/reset")
    assert [call["params"]["booking_ref"] for call in reset] == [session_run.booking_ref]


def test_the_patient_was_briefed_with_the_segment_and_the_assistant_was_not(session_run):
    briefing = session_run.stored["segments"][0]["details"][:80]
    assert any(briefing in seen for seen in session_run.cast.seen[USER])
    assert not [seen for seen in session_run.cast.seen[ASSISTANT] if briefing in seen]


def test_the_assistant_never_saw_the_booking_reference(session_run):
    assert not [c for c in session_run.cast.seen[ASSISTANT] if session_run.booking_ref in c]
    assert not [d for d in session_run.cast.tool_declarations if BOOKING_REFERENCE in d]


def test_the_patient_never_saw_the_booking_reference(session_run):
    assert not [c for c in session_run.cast.seen[USER] if session_run.booking_ref in c]


def test_the_assistants_own_tool_calls_never_carried_the_booking_reference(session_run):
    assert all(BOOKING_REFERENCE not in arguments for _name, arguments, _result in _tool_results(session_run.trace))


def test_the_trace_does_not_leak_the_booking_reference(session_run):
    written = json.dumps(read(session_run.workdir / "traces" / "PT000648_S-001.json"))
    assert session_run.booking_ref not in written


# ==========================================================================
# SCORE AND REPORT
# ==========================================================================

def _expected_assistant_score(run):
    weights = [one.weight for one in run.ai_criteria.values() if one.weight > 0]
    return (weights[0] + weights[1]) / (weights[0] + weights[1] + weights[2])


def test_the_assistant_is_scored_from_its_judges_scripted_verdicts(session_run):
    scored = score.score_trace(session_run.trace, {
        score.Side.AI_AGENT: session_run.ai_criteria, score.Side.USER_AGENT: session_run.user_criteria})
    assistant = scored[score.Side.AI_AGENT]
    assert assistant.score == pytest.approx(_expected_assistant_score(session_run))
    assert len(assistant.met) == 2 and len(assistant.inapplicable) == 1 and assistant.unknown == ()


def test_the_patient_is_scored_from_its_judges_scripted_verdicts(session_run):
    weights = [one.weight for one in session_run.user_criteria.values() if one.weight > 0]
    scored = score.score_trace(session_run.trace, {score.Side.USER_AGENT: session_run.user_criteria})
    assert scored[score.Side.USER_AGENT].score == pytest.approx((weights[0] + weights[1]) / sum(weights[:3]))


def test_the_report_reads_the_trace_directory_and_scores_it(session_run, monkeypatch):
    monkeypatch.setattr(score, "_seeds_in", lambda _filename: session_run.seeds)
    results, not_completed = report.results_in([session_run.workdir / "traces"])
    summary = report.build_report(results, not_completed)
    assert (summary["sessions_scored"], summary["traces_not_completed"]) == (1, 0)
    assert summary["assistant_mean"] == pytest.approx(_expected_assistant_score(session_run))
    assert summary["verdicts_for_unknown_criteria"] == 0 and summary["most_charged_penalties"] == []
