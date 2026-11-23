"""A photo reaches the assistant as a chat attachment with an opaque id, never as a filename.

The patient writes a tag where it attaches its photo. The runner uploads the file to the sandbox over HTTP
and the assistant is shown a marker holding the id and nothing else, which it opens with its image tool in
that session and no other. Four layers, each pinned on its own: the tag swap (`agentinstruct.attachments`),
the sandbox's upload and analysis endpoints, the image tool, and the runner that ties them to a scripted
patient and an assistant.
"""

import inspect
import json
import logging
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

from agentinstruct.agents import Agent, JudgeAgent
from agentinstruct.attachments import ATTACHMENT_MARKER, ATTACHMENT_TAG, Media, deliver
from agentinstruct.runner import PHOTO_OFFER, Runner, segment_opening
from agentinstruct.session_store import SessionStore
from agentinstruct.task import Segment, Task
from clinical import tools
from clinical import tools as tools_module
from clinical.build_tasks import photos_of, task_segment, tool_environment
from clinical.outcome import outcomes_of
from clinical.task import segment_from
from clinical.verdict import ClinicalVerdict
from data import patients_store
from jobs.segment_details.views import without_photo_offer
from prompts.clinical_flow import CLINICAL_WORKFLOW
from sampling.media_findings_templates import photo_addendum
from sandbox import db
from sandbox.api import app, attachments
from sandbox.attachments import ATTACHMENT_ID_PREFIX, attachment_id
from schema.patients import PatientBiodata
from schema.tools import AbstractTask, _TASK_SPECS

MRN, OTHER_MRN = "PT000001", "PT000002"
SESSION = "S-005"
PHOTO, SECOND_PHOTO, OTHER_PATIENTS_PHOTO = "PT000001_S_005_SEG_01.jpg", "PT000001_S_005_SEG_02.jpg", "PT000002_S_001_SEG_01.jpg"
FINDINGS = {PHOTO: "A reddened patch on the back of the hand.", SECOND_PHOTO: "A blistered heel.",
            OTHER_PATIENTS_PHOTO: "A swollen ankle."}
DESCRIPTION = "a photo of the rash on my hand"
ID_FORMAT = re.compile(r"^att_[0-9a-f]{8}$")
FIRST_MARKER_ID = "att_00000001"


# ==========================================================================
# THE SANDBOX, TWO PATIENTS WITH PHOTOS
# ==========================================================================

@pytest.fixture(scope="module")
def sandbox():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)
    original = db.engine
    records = {p["mrn_no"]: p for p in patients_store.load_patients() if p["mrn_no"] in (MRN, OTHER_MRN)}
    with Session(engine) as session:
        for mrn, filenames in ((MRN, (PHOTO, SECOND_PHOTO)), (OTHER_MRN, (OTHER_PATIENTS_PHOTO,))):
            patient = db._patient_row(PatientBiodata.model_validate(records[mrn]), {}, db.ANCHOR)
            session.add(patient)
            for filename in filenames:
                session.add(db.PatientMedia(patient=patient, filename=filename, image_analysis=FINDINGS[filename],
                                            patient_facing_description=DESCRIPTION))
        session.commit()
    db.engine = engine
    yield TestClient(app)
    db.engine = original


@pytest.fixture(autouse=True)
def no_uploads_yet():
    attachments.clear()


def upload(client, filename=PHOTO, mrn=MRN, session=SESSION):
    return client.post("/attachments", json={"session_id": session, "patient_id": mrn, "filename": filename})


def analysis(client, identifier, mrn=MRN, session=SESSION):
    headers = {"X-Session-Id": session} if session else {}
    return client.get(f"/patients/{mrn}/attachments/{identifier}/analysis", headers=headers)


@pytest.fixture
def through_the_tools(sandbox, monkeypatch):
    """The tool layer's HTTP calls answered by the sandbox's app, with every request remembered."""
    sent = []

    def request(method, url, **kwargs):
        sent.append((method, url, kwargs))
        return sandbox.request(method, url, **kwargs)

    monkeypatch.setattr(tools, "BASE_URL", "")
    monkeypatch.setattr(tools, "requests", SimpleNamespace(
        request=request, get=lambda url, **kw: request("GET", url, **kw),
        post=lambda url, **kw: request("POST", url, **kw), ConnectionError=requests.ConnectionError))
    return sent


# ==========================================================================
# THE TAG BECOMES A MARKER
# ==========================================================================

def an_upload_recorder(identifier="att_0000000a"):
    uploaded = []

    def upload_one(media):
        uploaded.append(media)
        return identifier

    return upload_one, uploaded


PHOTOS = (Media(name=PHOTO, description=DESCRIPTION),)


def test_a_tag_becomes_the_marker_of_the_uploaded_photo():
    upload_one, uploaded = an_upload_recorder("att_7f3a2c91")
    delivered, unsent = deliver(f"here it is {ATTACHMENT_TAG} sorry its blurry", PHOTOS, upload_one)
    assert delivered == "here it is [Photo attached: att_7f3a2c91] sorry its blurry"
    assert uploaded == list(PHOTOS) and unsent == ()


def test_the_marker_holds_the_id_and_nothing_else():
    assert ATTACHMENT_MARKER.format(attachment_id="att_7f3a2c91") == "[Photo attached: att_7f3a2c91]"


def test_a_message_with_no_tag_is_left_as_it_was_and_the_photo_stays_unsent():
    upload_one, uploaded = an_upload_recorder()
    delivered, unsent = deliver("  my hand itches  ", PHOTOS, upload_one)
    assert delivered == "  my hand itches  " and unsent == PHOTOS and uploaded == []


def test_a_tag_is_read_in_any_case():
    delivered, _ = deliver("see [PHOTO]", PHOTOS, an_upload_recorder("att_0000000b")[0])
    assert delivered == "see [Photo attached: att_0000000b]"


def test_each_tag_takes_the_next_photo_in_order():
    second = Media(name=SECOND_PHOTO, description="my heel")
    ids = iter(["att_00000001", "att_00000002"])
    delivered, unsent = deliver("[photo] and [photo]", (*PHOTOS, second), lambda media: next(ids))
    assert delivered == "[Photo attached: att_00000001] and [Photo attached: att_00000002]" and unsent == ()


def test_a_tag_with_no_photo_left_is_dropped_and_said_so(caplog):
    upload_one, uploaded = an_upload_recorder()
    with caplog.at_level(logging.WARNING, logger="agentinstruct.attachments"):
        delivered, unsent = deliver("again [photo] please", (), upload_one)
    assert delivered == "again  please" and uploaded == [] and unsent == ()
    assert "no file left" in caplog.text


def test_a_second_tag_after_the_only_photo_is_dropped():
    delivered, unsent = deliver("[photo] [photo]", PHOTOS, an_upload_recorder("att_0000000c")[0])
    assert delivered == "[Photo attached: att_0000000c]" and unsent == ()


def test_an_empty_message_is_left_empty():
    assert deliver("", PHOTOS, an_upload_recorder()[0]) == ("", PHOTOS)


# ==========================================================================
# THE SANDBOX UPLOADS AND OPENS ATTACHMENTS
# ==========================================================================

def test_an_upload_answers_an_opaque_id_and_the_kind(sandbox):
    answered = upload(sandbox)
    assert answered.status_code == 201
    body = answered.json()
    assert ID_FORMAT.match(body["attachment_id"]) and body["kind"] == "photo"
    assert not {PHOTO, MRN, SESSION} & {part for part in re.split(r"[_\W]", body["attachment_id"]) if part}


def test_the_id_names_nothing_of_the_file_the_patient_or_the_session(sandbox):
    identifier = upload(sandbox).json()["attachment_id"]
    for secret in (PHOTO, PHOTO.rsplit(".", 1)[0], MRN, SESSION, "SEG", "jpg"):
        assert secret not in identifier


def test_the_same_upload_gives_the_same_id_so_a_replay_is_stable(sandbox):
    assert upload(sandbox).json() == upload(sandbox).json()


def test_the_id_differs_by_session_and_by_file(sandbox):
    first = upload(sandbox).json()["attachment_id"]
    assert upload(sandbox, session="S-006").json()["attachment_id"] != first
    assert upload(sandbox, filename=SECOND_PHOTO).json()["attachment_id"] != first


def test_the_id_is_the_function_of_session_patient_and_file(sandbox):
    assert upload(sandbox).json()["attachment_id"] == attachment_id(SESSION, MRN, PHOTO)
    assert attachment_id(SESSION, MRN, PHOTO).startswith(ATTACHMENT_ID_PREFIX)


def test_a_file_the_patient_does_not_have_cannot_be_attached(sandbox):
    assert upload(sandbox, filename="never-shared.jpg").status_code == 404
    assert upload(sandbox, filename=OTHER_PATIENTS_PHOTO).status_code == 404


def test_an_unknown_patient_cannot_attach_anything(sandbox):
    assert upload(sandbox, mrn="PT999999").status_code == 404


@pytest.mark.parametrize("blank", ["session_id", "patient_id", "filename"])
def test_an_upload_naming_nothing_is_refused(sandbox, blank):
    body = {"session_id": SESSION, "patient_id": MRN, "filename": PHOTO} | {blank: ""}
    assert sandbox.post("/attachments", json=body).status_code == 422


def test_an_attachment_opens_to_the_finding_of_its_own_photo(sandbox):
    first = upload(sandbox).json()["attachment_id"]
    second = upload(sandbox, filename=SECOND_PHOTO).json()["attachment_id"]
    assert analysis(sandbox, first).json() == {"attachment_id": first, "image_analysis": FINDINGS[PHOTO]}
    assert analysis(sandbox, second).json()["image_analysis"] == FINDINGS[SECOND_PHOTO]


def test_the_analysis_does_not_name_the_file(sandbox):
    identifier = upload(sandbox).json()["attachment_id"]
    assert PHOTO not in json.dumps(analysis(sandbox, identifier).json())


def test_an_id_nobody_uploaded_is_not_found(sandbox):
    assert analysis(sandbox, "att_deadbeef").status_code == 404


def test_an_id_derivable_but_never_uploaded_is_not_found(sandbox):
    assert analysis(sandbox, attachment_id(SESSION, MRN, PHOTO)).status_code == 404


def test_an_attachment_does_not_open_in_another_session(sandbox):
    identifier = upload(sandbox).json()["attachment_id"]
    assert analysis(sandbox, identifier, session="S-006").status_code == 404


def test_an_attachment_does_not_open_without_a_session(sandbox):
    identifier = upload(sandbox).json()["attachment_id"]
    assert analysis(sandbox, identifier, session=None).status_code == 404


def test_an_attachment_does_not_open_for_another_patient(sandbox):
    identifier = upload(sandbox).json()["attachment_id"]
    assert analysis(sandbox, identifier, mrn=OTHER_MRN).status_code == 404


def test_the_filename_path_of_the_old_media_endpoint_is_gone(sandbox):
    assert sandbox.get(f"/patients/{MRN}/media/{PHOTO}").status_code == 404


# ==========================================================================
# THE IMAGE TOOL
# ==========================================================================

def a_store(session=SESSION):
    return SessionStore(session_id=session, days_ago=100)


def test_the_tool_opens_the_attachment_the_session_was_sent(through_the_tools):
    identifier = tools.upload_attachment(MRN, SESSION, PHOTO)
    answered = tools.analyze_image(a_store(), patient_id=MRN, attachment_id=identifier)
    assert answered == {"attachment_id": identifier, "image_analysis": FINDINGS[PHOTO]}


def test_the_tool_resolves_the_finding_of_the_right_segments_photo(through_the_tools):
    first = tools.upload_attachment(MRN, SESSION, PHOTO)
    second = tools.upload_attachment(MRN, SESSION, SECOND_PHOTO)
    assert tools.analyze_image(a_store(), MRN, second)["image_analysis"] == FINDINGS[SECOND_PHOTO]
    assert tools.analyze_image(a_store(), MRN, first)["image_analysis"] == FINDINGS[PHOTO]


def test_an_unknown_attachment_answers_no_such_attachment_in_words(through_the_tools):
    answered = tools.analyze_image(a_store(), patient_id=MRN, attachment_id="att_deadbeef")
    assert answered == {"attachment_id": "att_deadbeef", "image_analysis": tools.NO_IMAGE_FINDING}
    assert tools.NO_IMAGE_FINDING.startswith("No such attachment")


def test_another_sessions_attachment_answers_no_such_attachment(through_the_tools):
    identifier = tools.upload_attachment(MRN, "S-006", PHOTO)
    answered = tools.analyze_image(a_store(), patient_id=MRN, attachment_id=identifier)
    assert answered["image_analysis"] == tools.NO_IMAGE_FINDING


def test_a_filename_is_not_an_attachment(through_the_tools):
    tools.upload_attachment(MRN, SESSION, PHOTO)
    answered = tools.analyze_image(a_store(), patient_id=MRN, attachment_id=PHOTO)
    assert answered["image_analysis"] == tools.NO_IMAGE_FINDING


def test_a_store_with_no_session_opens_nothing(through_the_tools):
    identifier = tools.upload_attachment(MRN, SESSION, PHOTO)
    answered = tools.analyze_image(SessionStore(), patient_id=MRN, attachment_id=identifier)
    assert answered["image_analysis"] == tools.NO_IMAGE_FINDING


def test_the_tool_names_the_session_to_the_sandbox(through_the_tools):
    tools.analyze_image(a_store(), MRN, "att_deadbeef")
    method, _url, kwargs = through_the_tools[-1]
    assert method == "GET" and kwargs["headers"]["X-Session-Id"] == SESSION


def test_the_upload_reports_a_refusal_instead_of_an_id(through_the_tools):
    with pytest.raises(Exception, match="404"):
        tools.upload_attachment(MRN, SESSION, "never-shared.jpg")


IMAGE_TOOLS = [tools.build_image_analysis_tool(SimpleNamespace(choice=lambda _names, name=name: name))
               for name in tools.IMAGE_TOOL_NAME_VARIANTS]


@pytest.mark.parametrize("tool", IMAGE_TOOLS, ids=lambda tool: tool.name)
def test_every_name_of_the_image_tool_takes_an_attachment_id_and_no_filename(tool):
    assert [param["name"] for param in tool.params] == ["patient_id", "attachment_id"]
    assert "filename" not in json.dumps(tool.to_openai()).lower()


@pytest.mark.parametrize("tool", IMAGE_TOOLS, ids=lambda tool: tool.name)
def test_every_name_of_the_image_tool_tells_the_model_where_the_id_comes_from(tool):
    assert "[Photo attached: <id>]" in tool.description
    assert "marker" in next(param for param in tool.params if param["name"] == "attachment_id")["description"]


def test_the_abstract_spec_of_the_image_task_matches_the_tool():
    spec = _TASK_SPECS[AbstractTask.ANALYZE_IMAGE]
    assert [param["name"] for param in spec["params"]] == ["patient_id", "attachment_id"]
    assert spec["description"] == tools._IMAGE_TOOL_DESCRIPTION


def test_the_judges_tool_map_resolves_every_name_of_the_image_tool():
    environment = tool_environment()
    namespaces = json.loads(environment["tool_namespace_map_json"])
    parameters = json.loads(environment["tool_parameter_map_json"])
    for name in tools.IMAGE_TOOL_NAME_VARIANTS:
        assert namespaces[name] == name and parameters[name] == ["patient_id", "attachment_id"]


def test_the_workflow_tells_the_assistant_where_a_photo_shows_and_never_to_use_a_filename():
    assert "[Photo attached: <id>]" in CLINICAL_WORKFLOW and "never a filename" in CLINICAL_WORKFLOW


@pytest.mark.parametrize("module", [tools, sys.modules["sandbox.api"], sys.modules["schema.tools"]],
                         ids=lambda module: module.__name__)
def test_no_module_still_calls_the_parameter_a_filename(module):
    assert "image_filename" not in inspect.getsource(module)


# ==========================================================================
# THE TASK FILE CARRIES THE PHOTO, THE PATIENT IS TOLD HOW IT LOOKS
# ==========================================================================

BRIEF_WITH_PHOTO = ("Base story of the visit. " + photo_addendum(PHOTO, DESCRIPTION)
                    + " Length and register: short bursts.")


def a_stored_segment(**overrides):
    return {"segment_id": "SEG-01", "estimated_turns": 2, "details": BRIEF_WITH_PHOTO,
            "available_media": [{"filename": PHOTO, "patient_facing_description": DESCRIPTION}]} | overrides


def test_the_task_file_carries_each_photo_as_filename_and_description_only():
    seeded = {"available_media": [{"filename": PHOTO, "media_type": "image", "patient_facing_description": DESCRIPTION}]}
    assert photos_of(seeded) == {"available_media": [{"filename": PHOTO, "patient_facing_description": DESCRIPTION}]}


def test_a_segment_with_no_photo_carries_no_media_key():
    assert photos_of({"available_media": []}) == {} and photos_of({}) == {}
    assert "available_media" not in task_segment({"segment_id": "SEG-01", "estimated_turns": 3})


def test_a_stored_photo_becomes_media_the_harness_names_and_the_patient_describes():
    assert segment_from(a_stored_segment()).media == PHOTOS


def test_a_stored_segment_without_a_photo_has_no_media():
    assert segment_from(a_stored_segment(available_media=[])).media == ()
    stored = a_stored_segment()
    del stored["available_media"]
    assert segment_from(stored).media == ()


def test_the_patients_brief_no_longer_names_the_file():
    details = segment_from(a_stored_segment()).details
    assert PHOTO not in details and "AVAILABLE PHOTO" not in details
    assert details == "Base story of the visit. Length and register: short bursts."


def test_the_note_that_offers_a_photo_by_filename_is_cut_whole_wherever_it_sits():
    assert without_photo_offer("Story." + photo_addendum(PHOTO, DESCRIPTION)) == "Story."
    assert without_photo_offer("Story." + photo_addendum(PHOTO, DESCRIPTION) + " More.") == "Story. More."


def test_a_brief_with_no_photo_note_is_left_alone():
    assert without_photo_offer("Story with a photo of my arm.") == "Story with a photo of my arm."


# ==========================================================================
# THE RUNNER SENDS THE PHOTO
# ==========================================================================

class ScriptedChat:
    """One client playing the patient, the assistant and the two judges, told apart by system prompt."""

    def __init__(self, patient_lines, roles=None, open_photos=False):
        self.patient_lines = list(patient_lines)
        self.open_photos = open_photos
        self.seen = {"user": [], "assistant": [], "user_judge": [], "agent_judge": [], "trace_judge": []}
        self.roles = roles or {"USER SYSTEM": "user", "ASSISTANT SYSTEM": "assistant",
                               "USER JUDGE SYSTEM": "user_judge", "ASSISTANT JUDGE SYSTEM": "agent_judge"}

    def complete(self, messages, tools_offered, response_format):
        role = self.roles[messages[0]["content"]]
        self.seen[role].append([dict(message) for message in messages])
        if role == "user":
            return _completion(_said(self.patient_lines.pop(0)))
        if role == "assistant":
            return _completion(self._assistant(messages, tools_offered))
        return _completion(_ruling(ClinicalVerdict(accepted=True, reason="scripted")))

    def _assistant(self, messages, tools_offered):
        marker = re.search(r"\[Photo attached: (att_[0-9a-f]{8})\]", messages[-1]["content"] or "")
        if self.open_photos and marker and messages[-1]["role"] == "user":
            image_tool = next(tool for tool in tools_offered if tool.name in tools_module.IMAGE_TOOL_NAME_VARIANTS)
            call = SimpleNamespace(id="call_1", function=SimpleNamespace(
                name=image_tool.name, arguments=json.dumps({"patient_id": MRN, "attachment_id": marker.group(1)})))
            return SimpleNamespace(content=None, tool_calls=[call], reasoning_content=None, parsed=None)
        return _said("Thank you, I have looked at it.")


def _completion(message):
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _said(content):
    return SimpleNamespace(content=content, tool_calls=None, reasoning_content=None, parsed=None)


def _ruling(verdict):
    return SimpleNamespace(content=verdict.model_dump_json(), tool_calls=None, reasoning_content=None, parsed=verdict)


def a_runner(tmp_path, chat, segments, upload_one=None, store=None):
    cast = {"user": Agent(name="user", system="USER SYSTEM", llm=chat,
                          judge=JudgeAgent(name="uj", system="USER JUDGE SYSTEM", llm=chat)),
            "assistant": Agent(name="assistant", system="ASSISTANT SYSTEM", llm=chat,
                               tools=[tools.build_image_analysis_tool(SimpleNamespace(choice=lambda names: names[0]))],
                               deps=store or SessionStore(session_id=SESSION, days_ago=100),
                               judge=JudgeAgent(name="aj", system="ASSISTANT JUDGE SYSTEM", llm=chat))}
    task = Task(seed_id=f"{MRN}/{SESSION}", segments=segments, user=cast["user"], assistant=cast["assistant"],
                upload=upload_one)
    return Runner(task=task, output_dir=tmp_path, store=store)


def a_segment(**overrides):
    return Segment(**{"segment_id": "SEG-01", "estimated_turns": 2, "details": "You have a rash.",
                      "media": PHOTOS} | overrides)


def the_assistants_first_message(chat):
    return chat.seen["assistant"][0][1]["content"]


def test_the_assistant_is_shown_the_marker_and_not_the_tag(tmp_path):
    chat = ScriptedChat([f"this is it {ATTACHMENT_TAG}", "ok"])
    upload_one, _ = an_upload_recorder(FIRST_MARKER_ID)
    a_runner(tmp_path, chat, [a_segment()], upload_one).converse()
    assert the_assistants_first_message(chat) == f"this is it [Photo attached: {FIRST_MARKER_ID}]"


def test_the_assistants_message_holds_no_filename_patient_or_session(tmp_path):
    chat = ScriptedChat([f"{ATTACHMENT_TAG}", "ok"])
    runner = a_runner(tmp_path, chat, [a_segment()], an_upload_recorder(FIRST_MARKER_ID)[0])
    runner.converse()
    shown = the_assistants_first_message(chat)
    assert shown == f"[Photo attached: {FIRST_MARKER_ID}]"
    for secret in (PHOTO, "SEG_01", MRN, SESSION, "jpg", DESCRIPTION):
        assert secret not in shown
    assert not [seen for seen in chat.seen["assistant"] if PHOTO in json.dumps(seen)]


def test_the_trace_keeps_what_the_patient_wrote_and_what_the_assistant_was_shown(tmp_path):
    chat = ScriptedChat([f"look {ATTACHMENT_TAG}", "ok"])
    runner = a_runner(tmp_path, chat, [a_segment()], an_upload_recorder(FIRST_MARKER_ID)[0])
    runner.converse()
    assert runner.conversation[0] == {"role": "user", "content": f"look [Photo attached: {FIRST_MARKER_ID}]"}
    assert runner.task.user.turns[0]["content"] == f"look {ATTACHMENT_TAG}"


def test_the_assistants_judge_reads_the_marker_the_assistant_was_shown_and_not_the_tag(tmp_path):
    chat = ScriptedChat([f"look {ATTACHMENT_TAG}", "ok"])
    runner = a_runner(tmp_path, chat, [a_segment()], an_upload_recorder(FIRST_MARKER_ID)[0])
    runner.converse()
    request = chat.seen["agent_judge"][0][-1]["content"]
    assert f"User: look [Photo attached: {FIRST_MARKER_ID}]" in request and ATTACHMENT_TAG not in request
    assert f"User: look [Photo attached: {FIRST_MARKER_ID}]" in runner.transcript


def test_the_photo_is_uploaded_once_however_many_times_the_patient_tags_it(tmp_path):
    chat = ScriptedChat([f"{ATTACHMENT_TAG}", f"again {ATTACHMENT_TAG}"])
    upload_one, uploaded = an_upload_recorder(FIRST_MARKER_ID)
    runner = a_runner(tmp_path, chat, [a_segment()], upload_one)
    runner.converse()
    assert uploaded == list(PHOTOS)
    assert runner.conversation[2]["content"] == "again"


def test_a_tag_in_a_segment_with_no_photo_reaches_the_assistant_as_nothing(tmp_path):
    chat = ScriptedChat([f"photo {ATTACHMENT_TAG} here", "ok"])
    runner = a_runner(tmp_path, chat, [a_segment(media=())])
    runner.converse()
    assert the_assistants_first_message(chat) == "photo  here"


def test_a_photo_not_sent_in_its_segment_cannot_be_sent_in_the_next(tmp_path):
    chat = ScriptedChat(["no photo this time", f"{ATTACHMENT_TAG}"])
    segments = [a_segment(estimated_turns=1), a_segment(segment_id="SEG-02", estimated_turns=1, media=())]
    upload_one, uploaded = an_upload_recorder()
    a_runner(tmp_path, chat, segments, upload_one).converse()
    assert uploaded == []


def test_a_replay_gives_the_assistant_the_same_id(tmp_path, through_the_tools):
    store = SessionStore(session_id=SESSION, days_ago=100)
    chat = ScriptedChat([f"{ATTACHMENT_TAG}", f"{ATTACHMENT_TAG}"])
    segments = [a_segment(estimated_turns=1)]
    runner = a_runner(tmp_path, chat, segments, lambda media: tools.upload_attachment(MRN, SESSION, media.name), store)
    runner.converse()
    first = runner.conversation[0]["content"]
    runner.reset()
    runner.converse()
    assert ID_FORMAT.match(first.removeprefix("[Photo attached: ").removesuffix("]"))
    assert runner.conversation[0]["content"] == first


def test_a_task_with_a_photo_and_no_way_to_upload_it_is_refused():
    with pytest.raises(ValueError, match="cannot upload"):
        Task(seed_id="S", segments=[a_segment()], user=None, assistant=None)


def test_a_task_with_no_photo_needs_no_upload():
    assert Task(seed_id="S", segments=[a_segment(media=())], user=None, assistant=None).upload is None


# ==========================================================================
# WHAT THE PATIENT IS TOLD
# ==========================================================================

def opening_of(segment):
    return segment_opening(segment)


def test_the_patient_is_told_how_its_photo_looks_and_how_to_send_it():
    opening = opening_of(a_segment())
    assert PHOTO_OFFER.format(description=DESCRIPTION) in opening
    assert f'"{DESCRIPTION}"' in opening and ATTACHMENT_TAG in opening


def test_the_patient_is_not_told_the_filename():
    opening = opening_of(a_segment())
    assert PHOTO not in opening and "jpg" not in opening and "SEG_01" not in opening
    assert "never type a filename" in opening


def test_a_segment_with_no_photo_mentions_no_photo_and_no_tag():
    opening = opening_of(a_segment(media=()))
    assert ATTACHMENT_TAG not in opening and "photo" not in opening.lower()


def test_the_photo_is_offered_on_the_first_turn_only():
    segment = a_segment()
    assert ATTACHMENT_TAG in Runner.scripted_prompt(None, segment, 1, "")
    assert ATTACHMENT_TAG not in Runner.scripted_prompt(None, segment, 2, "How can I help?")


def test_the_patients_system_prompt_never_mentions_the_tag_or_a_photo():
    from prompts.user_agent_prompt import USER_AGENT_SYSTEM_PROMPT

    assert ATTACHMENT_TAG not in USER_AGENT_SYSTEM_PROMPT and "photo" not in USER_AGENT_SYSTEM_PROMPT.lower()
    assert "Never type a filename" in USER_AGENT_SYSTEM_PROMPT


# ==========================================================================
# THE MANDATED IMAGE TOOL
# ==========================================================================

def a_trace_in_which_the_assistant_called(*names):
    messages = [{"role": "assistant", "tool_calls": [{"id": f"c{index}", "function": {"name": name, "arguments": "{}"}}]}
                for index, name in enumerate(names)]
    return {"agent_turns": [{"messages": messages}]}


def a_photo_segment_that_mandates_the_image_tool(estimated_turns=2):
    return {"segment_id": "SEG-01", "estimated_turns": estimated_turns, "mandatory_tools": ["analyze_image"],
            "expected_outcome": "SELF_CARE_ADVICE", "available_media": [{"filename": PHOTO}]}


def test_a_patient_who_never_sends_the_photo_leaves_the_mandated_image_tool_unsatisfied(tmp_path):
    chat = ScriptedChat(["my hand itches", "still itches"])
    runner = a_runner(tmp_path, chat, [a_segment()], an_upload_recorder()[0])
    trace = runner.run()
    found = outcomes_of(trace, {"segments": [a_photo_segment_that_mandates_the_image_tool()]})[0]
    assert found.missing_tools == ("analyze_image",)


def test_an_assistant_that_opens_the_photo_satisfies_the_mandated_image_tool():
    trace = a_trace_in_which_the_assistant_called("process_image")
    trace["status"] = "COMPLETED"
    found = outcomes_of(trace, {"segments": [a_photo_segment_that_mandates_the_image_tool(estimated_turns=1)]})[0]
    assert found.missing_tools == ()
