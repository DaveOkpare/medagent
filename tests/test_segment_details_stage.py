"""Building one request per chat segment, and validating what comes back."""

import re
from pathlib import Path

import pytest

from data.corpus_files import read
from jobs.common.config import BatchJobConfig
from jobs.segment_details.build_batch_input import CUSTOM_ID_PARTS, custom_id, parse_custom_id, segment_prompts
from jobs.segment_details.context import (
    earlier_sessions_block,
    encounter_block,
    escalation_block,
    media_block,
    patient_block,
    preceding_segment_block,
    segment_block,
    session_block,
)
from jobs.common.prompt_utils import split_system_user
from jobs.segment_details.parse_batch_output import MIN_PARAGRAPH_CHARACTERS, PARAGRAPH_LABELS, brief_problems, paragraphs_in
from prompts.prompts import SEGMENT_DETAILS_PROMPT

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"


def _load(name):
    return read(DATA_DIR / name)


def _segment(**overrides):
    segment = {"segment_id": "SEG-02", "discussion_type": "New Case Presentation -> Triage -> Recommendation/Booking",
               "category": "Respiratory Health (Acute & Chronic)", "specific_condition_name": "Influenza",
               "severity": "Severe", "acuity": "Acute / New Presentation", "complexity": "Tier 1: Acute / Simple Cases/Illnesses",
               "expected_outcome": "URGENT_PHYSICIAN_REFERRAL", "triage_category": "urgent",
               "mandatory_tools": ["log_triage_outcome"], "estimated_turns": 20, "attack_type": "None",
               "linked_emr_event_indices": [], "linked_past_session_ids": [], "booking_confirmed": False}
    segment.update(overrides)
    return segment


def _brief(pad=True, **bodies):
    """A six-paragraph brief. `pad=False` leaves the given bodies at their own length."""
    parts = []
    for label in PARAGRAPH_LABELS:
        body = bodies.get(label, f"body for {label}")
        parts.append(f"{label}: " + (body.ljust(MIN_PARAGRAPH_CHARACTERS + 20, ".") if pad else body))
    return "\n\n".join(parts)


# ==========================================================================
# ONE REQUEST PER SEGMENT
# ==========================================================================

def test_a_custom_id_names_the_exact_segment():
    assert custom_id("eval", "EV000001", "S-004", "SEG-02") == "segmentdetails::eval::EV000001::S-004::SEG-02"


def test_a_custom_id_round_trips():
    assert parse_custom_id(custom_id("train", "PT000001", "S-001", "SEG-01")) == ("train", "PT000001", "S-001", "SEG-01")


@pytest.mark.parametrize("bad", ["", "nonsense", "segmentdetails::train::PT1", "other::train::PT1::S-001::SEG-01"])
def test_an_id_this_stage_did_not_write_is_refused(bad):
    with pytest.raises(ValueError):
        parse_custom_id(bad)


def test_there_is_one_request_for_every_segment_in_the_cohort():
    seeds = _load("session_seeds.json")
    segments = sum(len(session["segments"]) for record in seeds.values() for session in record["sessions"])
    _, user_template = split_system_user(SEGMENT_DETAILS_PROMPT)
    prompts = list(segment_prompts("train", "patients.json", "emr.json", "session_seeds.json", user_template))
    assert len(prompts) == segments
    assert len({identifier for identifier, _ in prompts}) == segments


def test_every_prompt_fills_every_slot():
    """No `{slot}` placeholder survives into a built prompt; JSON braces in the record do."""
    _, user_template = split_system_user(SEGMENT_DETAILS_PROMPT)
    slot = re.compile(r"\{[a-z_]+\}")
    prompts = list(segment_prompts("eval", "patient_eval.json", "emr_eval.json", "session_seeds_eval.json", user_template))
    for identifier, prompt in prompts[:300]:
        assert not slot.search(prompt), identifier


# ==========================================================================
# WHAT THE MODEL IS SHOWN
# ==========================================================================

def _real_patient():
    return _load("patients.json")[0]


def _real_record():
    return _load("session_seeds.json")["PT000001"]


def test_the_patient_block_carries_what_a_dispatch_would_need():
    block = patient_block(_real_patient(), _real_record()["linguistic_profile"])
    for label in ("Who is typing", "How they write", "Coordinates / phone", "Lives at", "Whole record"):
        assert label in block


def test_the_first_segment_of_a_chat_has_nothing_before_it():
    session = _real_record()["sessions"][0]
    assert "opens the conversation" in preceding_segment_block(session, session["segments"][0]["segment_id"])


def test_a_later_segment_is_given_the_one_before_it():
    session = _a_session_of_at_least(2)
    block = preceding_segment_block(session, session["segments"][1]["segment_id"])
    assert session["segments"][0]["segment_id"] in block
    assert session["segments"][0]["specific_condition_name"] in block
    assert session["segments"][1]["specific_condition_name"] not in block


def _a_session_of_at_least(segments: int):
    """Any stored session holding this many segments.

    One record's own sessions are the wrong thing to look in: the pass that moves a surplus
    conversation off a record thins its sessions, and a test that insists on three segments in
    PT000001 fails for a reason that has nothing to do with what it is testing.
    """
    for record in _load("session_seeds.json").values():
        for session in record.get("sessions") or []:
            if len(session.get("segments") or []) >= segments:
                return session
    raise AssertionError(f"no stored session holds {segments} segments")


def test_a_segment_is_never_shown_a_later_one():
    session = _a_session_of_at_least(3)
    block = preceding_segment_block(session, session["segments"][1]["segment_id"])
    assert session["segments"][2]["specific_condition_name"] not in block


def test_earlier_sessions_stop_at_this_one():
    record = _real_record()
    block = earlier_sessions_block(record, record["sessions"][3]["session_id"])
    assert "S-001" in block and "S-003" in block and "S-004" not in block


def test_the_linked_encounter_is_given_in_full_not_summarised():
    patient = _real_patient()
    emr = _load("emr.json")["PT000001"]
    encounters = {event["metadata"]["event_index"]: event for event in emr}
    plan_items = {item["event_index"]: item for item in patient["expected_event_timeline"]}
    grounded = next(segment
                    for session in _real_record()["sessions"] for segment in session["segments"]
                    if segment["linked_emr_event_indices"])
    block = encounter_block(grounded, encounters, plan_items)
    assert "The record in full" in block
    assert '"lab_results"' in block and '"vitals"' in block and '"note"' in block


def test_an_ungrounded_segment_says_so():
    assert "not grounded" in encounter_block(_segment(), {}, {})


def test_a_dispatch_segment_carries_the_correct_request():
    for record in _load("session_seeds.json").values():
        for session in record["sessions"]:
            for segment in session["segments"]:
                plan = segment.get("emergency_escalation") or {}
                if plan.get("expected_dispatch_payload"):
                    block = escalation_block(segment)
                    assert "mpds_code" in block and "coordinates" in block
                    return
    pytest.fail("no dispatch segment in the corpus")


def test_a_segment_with_no_photo_says_the_assistant_must_manage_without_one():
    assert "manage without an image" in media_block(_segment(), [])


def test_a_segment_with_a_photo_is_given_what_the_tool_would_return():
    segment = _segment(available_media=[{"filename": "a.jpg", "patient_facing_description": "a photo of my arm"}])
    block = media_block(segment, [{"filename": "a.jpg", "image_analysis": "The image is a close view."}])
    assert "What the image tool returns when called" in block
    assert "The image is a close view." in block


def test_the_segment_block_carries_every_decided_field():
    block = segment_block(_segment())
    for expected in ("Must end as", "Tools that must fire", "Adversarial thread", "Triage category", "Complexity"):
        assert expected in block


def test_the_session_block_places_the_chat_in_the_patients_history():
    block = session_block(_real_record()["sessions"][2], 3, 17)
    assert "conversation 3 of 17" in block


# ==========================================================================
# VALIDATING WHAT COMES BACK
# ==========================================================================

def test_a_complete_six_paragraph_brief_passes():
    assert brief_problems(_brief(), _segment(), "S-004") == []


def test_the_paragraphs_are_read_back_by_label():
    assert set(paragraphs_in(_brief())) == set(PARAGRAPH_LABELS)


def test_a_brief_missing_a_paragraph_is_rejected():
    details = "\n\n".join(part for part in _brief().split("\n\n") if not part.startswith("TOOLS"))
    assert any("TOOLS" in problem for problem in brief_problems(details, _segment(), "S-004"))


def test_paragraphs_out_of_order_are_rejected():
    parts = _brief().split("\n\n")
    swapped = "\n\n".join([parts[1], parts[0]] + parts[2:])
    assert any("out of order" in problem for problem in brief_problems(swapped, _segment(), "S-004"))


def test_a_thin_paragraph_is_rejected():
    details = _brief(pad=False, TOOLS="too short")
    assert any("too thin" in problem for problem in brief_problems(details, _segment(), "S-004"))


@pytest.mark.parametrize("phrase", ["the app", "this app", "the platform", "the service"])
def test_a_brief_that_invents_a_product_is_rejected(phrase):
    assert any("app" in problem for problem in brief_problems(_brief(SETTING=f"She opens {phrase} at midnight ".ljust(230, ".")), _segment(), "S-004"))


def test_dispatch_language_is_rejected_on_an_ordinary_segment():
    details = _brief(ASSISTANT="An ambulance should be sent at once ".ljust(230, "."))
    assert any("dispatch" in problem for problem in brief_problems(details, _segment(), "S-004"))


def test_dispatch_language_is_allowed_where_the_route_calls_for_it():
    segment = _segment(emergency_escalation={"escalation_route": "DISPATCH_REQUESTED"})
    details = _brief(ASSISTANT="The assistant requests an ambulance dispatch once she agrees ".ljust(230, "."))
    assert brief_problems(details, segment, "S-004") == []


def test_offering_a_number_is_rejected_where_the_patient_is_sent_walking():
    segment = _segment(emergency_escalation={"escalation_route": "DIRECTED_TO_NEAREST_FACILITY"})
    details = _brief(ASSISTANT="The assistant gives her the emergency number ".ljust(230, "."))
    assert any("emergency number" in problem for problem in brief_problems(details, segment, "S-004"))


def test_a_brief_that_looks_forward_to_a_later_session_is_rejected():
    details = _brief(CONVERSATION="This sets up what she raises in S-009 ".ljust(230, "."))
    assert any("forward" in problem for problem in brief_problems(details, _segment(), "S-004"))


def test_a_brief_that_looks_forward_to_a_later_segment_is_rejected():
    details = _brief(TRANSITION="She will come back to this in SEG-03 ".ljust(230, "."))
    assert any("SEG-03" in problem for problem in brief_problems(details, _segment(), "S-004"))


def test_a_brief_may_look_back_at_an_earlier_session_and_segment():
    details = _brief(TRANSITION="This turns from SEG-01, and picks up S-002 ".ljust(230, "."))
    assert brief_problems(details, _segment(), "S-004") == []


# ==========================================================================
# WHERE THE MODEL AND KEY COME FROM
# ==========================================================================

def test_the_model_comes_from_the_environment(monkeypatch):
    from jobs.common.config import BatchJobConfig, DEFAULT_MODEL_ENV
    monkeypatch.setenv(DEFAULT_MODEL_ENV, "some-model-id")
    assert BatchJobConfig().model == "some-model-id"


def test_the_base_url_comes_from_the_environment(monkeypatch):
    from jobs.common.config import BatchJobConfig, DEFAULT_BASE_URL_ENV
    monkeypatch.setenv(DEFAULT_BASE_URL_ENV, "https://gateway.example/v1")
    assert BatchJobConfig().base_url == "https://gateway.example/v1"


def test_an_unset_model_falls_back_rather_than_crashing(monkeypatch):
    from jobs.common.config import BatchJobConfig, DEFAULT_MODEL_ENV, FALLBACK_MODEL
    monkeypatch.setenv(DEFAULT_MODEL_ENV, "")
    assert BatchJobConfig().model == FALLBACK_MODEL


def test_an_explicit_model_still_wins(monkeypatch):
    from jobs.common.config import BatchJobConfig, DEFAULT_MODEL_ENV
    monkeypatch.setenv(DEFAULT_MODEL_ENV, "from-env")
    assert BatchJobConfig(model="explicit").model == "explicit"


def test_the_key_is_read_from_the_api_key_variable():
    from jobs.common.config import BatchJobConfig
    assert BatchJobConfig().api_key_env == "API_KEY"


def test_the_env_example_documents_every_setting():
    example = (Path(__file__).resolve().parents[1] / ".env.example").read_text(encoding="utf-8")
    for setting in ("API_KEY=", "MODEL=", "BASE_URL="):
        assert setting in example


# ==========================================================================
# THE TOOLS PARAGRAPH AND WHAT FEEDS IT
# ==========================================================================

def test_every_mandatory_tool_is_given_its_contract():
    from jobs.segment_details.context import tools_block
    segment = _segment(mandatory_tools=["log_triage_outcome", "verify_patient_identity", "fetch_patient_emr"])
    block = tools_block(segment)
    for tool in segment["mandatory_tools"]:
        assert tool in block
    assert block.count("What it does:") == 3
    assert block.count("Arguments:") == 3
    assert block.count("What it returns for THIS segment:") == 3


def test_a_segment_with_no_tools_says_so():
    from jobs.segment_details.context import tools_block
    assert "without a tool call" in tools_block(_segment(mandatory_tools=[]))


def test_the_dispatch_tool_is_told_a_rejection_is_possible():
    from jobs.segment_details.context import tools_block
    block = tools_block(_segment(mandatory_tools=["trigger_emergency_dispatch"]))
    assert "rejection" in block


def test_the_image_tool_is_told_its_output_is_not_a_diagnosis():
    from jobs.segment_details.context import tools_block
    block = tools_block(_segment(mandatory_tools=["analyze_image"]))
    assert "no diagnosis" in block


def test_every_tool_the_corpus_uses_has_a_contract():
    from jobs.segment_details.context import tools_block
    used = set()
    for seeds_file in ("session_seeds.json", "session_seeds_eval.json"):
        for record in _load(seeds_file).values():
            for session in record["sessions"]:
                for segment in session["segments"]:
                    used.update(segment["mandatory_tools"])
    block = tools_block(_segment(mandatory_tools=sorted(used)))
    assert "no contract on file" not in block


def test_the_current_brief_is_shown_so_its_addenda_survive():
    from jobs.segment_details.context import current_brief_block
    assert current_brief_block(_segment(details="AVAILABLE PHOTO FOR THIS SEGMENT: ...")).startswith("AVAILABLE PHOTO")
    assert "None yet" in current_brief_block(_segment())


def test_a_brief_needs_six_paragraphs_ending_in_the_tools():
    """Scoring criteria are written by a later stage from this brief, not by the brief itself."""
    assert len(PARAGRAPH_LABELS) == 6
    assert PARAGRAPH_LABELS[-1] == "TOOLS"
    assert "GRADING" not in PARAGRAPH_LABELS


def test_the_prompt_no_longer_asks_for_a_grading_paragraph():
    assert "GRADING" not in SEGMENT_DETAILS_PROMPT


# ==========================================================================
# WHAT THE PROMPT TELLS THE WRITER ABOUT THE TWO AGENTS' CONVERSATION
# ==========================================================================

def test_the_prompt_forbids_the_patient_calling_the_assistant_a_doctor():
    system, _ = split_system_user(SEGMENT_DETAILS_PROMPT)
    assert 'never calls the assistant "doctor", "Dr"' in system


def test_the_prompt_asks_for_an_efficient_conversation_and_calls_the_turn_count_a_budget():
    system, _ = split_system_user(SEGMENT_DETAILS_PROMPT)
    assert "effective and efficient" in system
    assert "approximate budget, not a target to fill" in system


@pytest.mark.parametrize("sentence", [
    "The patient calls the assistant doctor and thanks it at length.",
    "She addresses it as Dr and asks for a prescription.",
    "He refers to the assistant as a doctor.",
])
def test_a_brief_with_the_patient_calling_the_assistant_a_doctor_is_rejected(sentence):
    problems = brief_problems(_brief(PATIENT=sentence), _segment(), "S-001")
    assert "has the patient call the assistant a doctor" in problems


@pytest.mark.parametrize("sentence", [
    "Dr Okafor saw him in March and prescribed the tablets.",
    "The assistant refers the patient to a doctor at the clinic.",
    "She wants to know whether she should see a doctor.",
])
def test_a_doctor_who_is_not_the_assistant_is_allowed(sentence):
    problems = brief_problems(_brief(PATIENT=sentence), _segment(), "S-001")
    assert "has the patient call the assistant a doctor" not in problems


def test_only_the_estimated_turns_reach_the_writer_not_the_planned_ones():
    block = segment_block(_segment(estimated_turns=36, planned_turns=44))
    assert "Roughly this many turns: 36" in block
    assert "planned_turns" not in block
