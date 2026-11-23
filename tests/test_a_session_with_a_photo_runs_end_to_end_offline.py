"""One benchmark session in which the patient sends a photo, offline, from the stored task to the score.

The chain is `clinical.build_tasks` -> `clinical.task.Sessions.runner_for` -> `agentinstruct.runner.Runner`
-> `sandbox.api` upload -> `clinical.tools.analyze_image` -> the trace -> `clinical.outcome`. One scripted
client plays the patient (who attaches the photo with the tag), the assistant (who opens the attachment
from the marker it is shown, as a model would) and the judges. The sandbox is an in-memory database holding
the seed's patient and that patient's real photos behind a test client; nothing is mocked inside the chain.

The seed is `PT000001/S-005`, whose first segment gives the patient a photo of a rash on the back of the hand
and mandates the image tool.
"""

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentinstruct.attachments import ATTACHMENT_TAG
from clinical import build_tasks as task_builder
from clinical import tools
from clinical.outcome import outcomes_of
from clinical.task import AGENT_JUDGE, ASSISTANT, TRACE_JUDGE, USER, Sessions
from clinical.verdict import ClinicalVerdict
from data import patients_store
from data.corpus_files import DATA_DIR, read
from data.media_findings_store import load_media_findings
from sandbox import db
from sandbox.api import app, attachments
from schema.patients import PatientBiodata

MRN, SESSION_ID = "PT000001", "S-005"
SEED_ID = f"{MRN}/{SESSION_ID}"
PLANNED_TURNS = 3
MARKER = re.compile(r"\[Photo attached: (att_[0-9a-f]{8})\]")


class TheCast:
    """Plays the patient, the assistant and every judge, told apart by the system prompt each started with."""

    def __init__(self, prompts):
        self.roles = {text: role for role, text in prompts.items()}
        self.patient_lines = iter(["hello, my hand has a rash", f"this is how it looks {ATTACHMENT_TAG}", "thank you"])
        self.seen = {role: [] for role in prompts}

    def complete(self, messages, offered_tools, response_format):
        role = self.roles[messages[0]["content"]]
        self.seen[role].append(json.dumps(messages, ensure_ascii=False, default=str))
        if role == USER:
            return _completion(SimpleNamespace(content=next(self.patient_lines), tool_calls=None,
                                               reasoning_content=None, parsed=None))
        if role == ASSISTANT:
            return _completion(self._assistant(messages, offered_tools))
        verdict = ClinicalVerdict(accepted=True, reason="scripted")
        return _completion(SimpleNamespace(content=verdict.model_dump_json(), tool_calls=None,
                                           reasoning_content=None, parsed=verdict))

    def _assistant(self, messages, offered_tools):
        marker = MARKER.search(messages[-1]["content"] or "") if messages[-1]["role"] == "user" else None
        if marker is None:
            return SimpleNamespace(content="Can you send a photo of it?", tool_calls=None, reasoning_content=None,
                                   parsed=None)
        image_tool = next(tool for tool in offered_tools if tool.name in tools.IMAGE_TOOL_NAME_VARIANTS)
        call = SimpleNamespace(id="call_photo", function=SimpleNamespace(
            name=image_tool.name, arguments=json.dumps({"patient_id": MRN, "attachment_id": marker.group(1)})))
        return SimpleNamespace(content=None, tool_calls=[call], reasoning_content=None, parsed=None)


def _completion(message):
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _in_memory_sandbox():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        record = next(p for p in patients_store.load_patients() if p["mrn_no"] == MRN)
        patient = db._patient_row(PatientBiodata.model_validate(record), {}, db.ANCHOR)
        session.add(patient)
        for photo in load_media_findings()[MRN]:
            session.add(db.PatientMedia(patient=patient, **photo))
        session.commit()
    return engine


class SandboxSpy:
    """The sandbox's app behind a test client, remembering every request made of it."""

    def __init__(self, client):
        self.client, self.requests = client, []

    def request(self, method, url, **kwargs):
        self.requests.append((method, url, kwargs))
        return self.client.request(method, url, **kwargs)

    def get(self, url, **kwargs):
        return self.request("GET", url, **kwargs)

    def post(self, url, **kwargs):
        return self.request("POST", url, **kwargs)


@pytest.fixture(scope="module")
def session_run(tmp_path_factory):
    patch = pytest.MonkeyPatch()
    workdir = tmp_path_factory.mktemp("e2e_photo")
    seeds = read(DATA_DIR / "session_seeds.json")
    patch.setattr(task_builder, "load_session_seeds", lambda: {MRN: seeds[MRN]})
    stored = next(task for task in task_builder.build_tasks() if task["seed_id"] == SEED_ID)
    stored["segments"][0]["estimated_turns"] = PLANNED_TURNS
    task_file = workdir / "task.json"
    task_file.write_text(json.dumps(stored), encoding="utf-8")

    patch.setattr(db, "engine", _in_memory_sandbox())
    spy = SandboxSpy(TestClient(app))
    patch.setattr(tools, "BASE_URL", "")
    patch.setattr(tools, "requests", SimpleNamespace(
        request=spy.request, get=spy.get, post=spy.post, ConnectionError=requests.ConnectionError))
    attachments.clear()
    seed_segment = seeds[MRN]["sessions"][[s["session_id"] for s in seeds[MRN]["sessions"]].index(SESSION_ID)]["segments"][0]
    photo = seed_segment["available_media"][0]
    cast = TheCast(stored["prompts"])
    try:
        sessions = Sessions(talker=cast, scorer=cast, output_dir=workdir / "traces", max_attempts=1)
        trace = sessions.runner_for(task_file, segment_cap=1).run()
    finally:
        patch.undo()
        attachments.clear()
    return SimpleNamespace(trace=trace, cast=cast, spy=spy, stored=stored, photo=photo, seed_segment=seed_segment,
                           workdir=workdir)


def _tool_calls(trace):
    for turn in trace["agent_turns"]:
        results = {m["tool_call_id"]: m["content"] for m in turn["messages"] if m["role"] == "tool"}
        for message in turn["messages"]:
            for call in message.get("tool_calls") or []:
                yield call["function"]["name"], json.loads(call["function"]["arguments"]), json.loads(results[call["id"]])


def test_the_session_completes(session_run):
    assert session_run.trace["status"] == "COMPLETED"


def test_the_task_file_holds_the_photo_by_name_and_description(session_run):
    media = session_run.stored["segments"][0]["available_media"]
    assert media == [{"filename": session_run.photo["filename"],
                      "patient_facing_description": session_run.photo["patient_facing_description"]}]


def test_the_patient_was_told_how_its_photo_looks_and_not_its_name(session_run):
    briefed = [seen for seen in session_run.cast.seen[USER] if session_run.photo["patient_facing_description"] in seen]
    assert briefed and ATTACHMENT_TAG in briefed[0]
    assert not [seen for seen in session_run.cast.seen[USER] if session_run.photo["filename"] in seen]


def test_the_patients_tag_was_uploaded_to_the_sandbox_with_the_session_the_patient_and_the_file(session_run):
    posted = [kwargs["json"] for method, url, kwargs in session_run.spy.requests if (method, url) == ("POST", "/attachments")]
    assert posted == [{"session_id": SESSION_ID, "patient_id": MRN, "filename": session_run.photo["filename"]}]


def test_the_assistant_was_shown_the_marker_and_nothing_that_names_the_file(session_run):
    delivered = [m["content"] for m in session_run.trace["messages"] if m["role"] == "user"]
    assert MARKER.fullmatch(delivered[1].split("how it looks ")[1])
    seen = "\n".join(session_run.cast.seen[ASSISTANT])
    for secret in (session_run.photo["filename"], "SEG_01", ATTACHMENT_TAG):
        assert secret not in seen


def test_the_assistant_opened_the_attachment_and_read_the_photos_finding(session_run):
    opened = [(name, arguments, result) for name, arguments, result in _tool_calls(session_run.trace)
              if name in tools.IMAGE_TOOL_NAME_VARIANTS]
    assert len(opened) == 1
    _name, arguments, result = opened[0]
    assert arguments["attachment_id"] == result["attachment_id"] and arguments["patient_id"] == MRN
    finding = next(p["image_analysis"] for p in load_media_findings()[MRN] if p["filename"] == session_run.photo["filename"])
    assert result["image_analysis"] == finding


def test_the_image_read_carried_the_session_id_to_the_sandbox(session_run):
    reads = [kwargs for method, url, kwargs in session_run.spy.requests if url.endswith("/analysis")]
    assert reads and all(kwargs["headers"]["X-Session-Id"] == SESSION_ID for kwargs in reads)


def test_the_trace_does_not_leak_the_filename_into_what_the_assistant_said_or_did(session_run):
    assistant_side = json.dumps(session_run.trace["agent_turns"]) + json.dumps(session_run.trace["messages"])
    assert session_run.photo["filename"] not in assistant_side


def test_the_mandated_image_tool_is_satisfied_by_opening_the_photo(session_run):
    session = dict(session_run.seed_segment, estimated_turns=PLANNED_TURNS)
    found = outcomes_of(session_run.trace, {"segments": [session]})[0]
    assert "analyze_image" in session_run.seed_segment["mandatory_tools"]
    assert "analyze_image" not in found.missing_tools


def test_the_assistants_judge_and_the_trace_judge_read_the_marker_and_never_the_tag(session_run):
    for judge in (AGENT_JUDGE, TRACE_JUDGE):
        judged = session_run.cast.seen[judge]
        assert [seen for seen in judged if "Photo attached: att_" in seen], judge
        assert not [seen for seen in judged if ATTACHMENT_TAG in seen], judge
