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
from jobs.segment_details.parse_batch_output import (
    PARAGRAPH_LABELS, WORD_COUNT_LEEWAY, WORDS_PER_FIELD, brief_from_fields, brief_problems, brief_warnings,
    paragraphs_in)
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


def _in_range(label, body):
    """The body with words added until it sits in the middle of its field's word range."""
    least, most = WORDS_PER_FIELD[label]
    return body + " detail" * max((least + most) // 2 - len(body.split()), 0)


def _brief(pad=True, **bodies):
    """A six-paragraph brief. `pad=False` leaves the given bodies at their own length."""
    parts = []
    for label in PARAGRAPH_LABELS:
        body = bodies.get(label, f"body for {label}")
        parts.append(f"{label}: " + (_in_range(label, body) if pad else body))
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


def test_the_patient_block_carries_who_is_typing_how_they_write_and_where_they_live():
    block = patient_block(_real_patient(), _real_record()["linguistic_profile"])
    for label in ("Who is typing", "How they write", "Lives at", "Whole record"):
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
    block = earlier_sessions_block(record, record["sessions"][3]["session_id"], [])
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


def test_a_thin_paragraph_is_not_a_reason_to_reject_a_brief():
    details = _brief(pad=False, TOOLS="too short")
    assert not any("thin" in problem or "padded" in problem for problem in brief_problems(details, _segment(), "S-004"))
    assert any(note.startswith("thin: TOOLS") for note in brief_warnings(details))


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



def test_a_patient_given_the_number_may_be_said_to_decline_an_ambulance():
    segment = _segment(emergency_escalation={"escalation_route": "EMERGENCY_NUMBER_GIVEN"})
    details = _brief(OUTCOME="She declines the ambulance and takes the emergency number. ".ljust(260, "."))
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


def test_a_brief_needs_seven_paragraphs_ending_in_the_tools_with_the_outcome_after_the_conversation():
    """Scoring criteria are written by a later stage from this brief, not by the brief itself."""
    assert len(PARAGRAPH_LABELS) == 7
    assert PARAGRAPH_LABELS.index("OUTCOME") == PARAGRAPH_LABELS.index("CONVERSATION") + 1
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


# ==========================================================================
# THE REPLY IS SIX JSON FIELDS, EACH WITH ITS OWN WORD RANGE
# ==========================================================================

def _words(count):
    return " ".join(["word"] * count)


def test_a_reply_is_joined_into_the_labelled_paragraphs_in_order():
    reply = {label.lower(): f"body {label}" for label in reversed(PARAGRAPH_LABELS)}
    brief, missing = brief_from_fields(reply)
    assert missing == []
    assert list(paragraphs_in(brief)) == list(PARAGRAPH_LABELS)
    assert brief.startswith("SETTING: body SETTING\n\nTRANSITION: body TRANSITION")


def test_a_field_that_is_absent_or_blank_is_reported_missing():
    reply = {label.lower(): "text" for label in PARAGRAPH_LABELS}
    del reply["tools"]
    reply["patient"] = "   "
    assert brief_from_fields(reply)[1] == ["PATIENT", "TOOLS"]


def test_a_fields_own_line_breaks_do_not_split_its_paragraph():
    reply = {label.lower(): "first line\n\nsecond line" for label in PARAGRAPH_LABELS}
    brief, _ = brief_from_fields(reply)
    assert paragraphs_in(brief)["SETTING"] == "first line second line"


def test_a_reply_with_no_fields_is_missing_every_paragraph():
    assert brief_from_fields({})[1] == list(PARAGRAPH_LABELS)


@pytest.mark.parametrize("label", PARAGRAPH_LABELS)
def test_a_paragraph_inside_its_range_is_accepted(label):
    least, most = WORDS_PER_FIELD[label]
    for count in (least, most):
        assert brief_problems(_brief(pad=True, **{label: _words(count)}), _segment(), "S-004") == []


@pytest.mark.parametrize("label", PARAGRAPH_LABELS)
def test_a_paragraph_over_its_range_is_warned_as_padded_and_not_rejected(label):
    most = WORDS_PER_FIELD[label][1]
    details = _brief(**{label: _words(int(most * (1 + WORD_COUNT_LEEWAY)) + 1)})
    assert any(note.startswith(f"padded: {label}") for note in brief_warnings(details))
    assert brief_problems(details, _segment(), "S-004") == []


@pytest.mark.parametrize("label", PARAGRAPH_LABELS)
def test_a_paragraph_under_its_range_is_warned_as_thin(label):
    least = WORDS_PER_FIELD[label][0]
    details = _brief(pad=False, **{label: _words(int(least * (1 - WORD_COUNT_LEEWAY)) - 1)})
    assert any(note.startswith(f"thin: {label}") for note in brief_warnings(details))


def test_the_leeway_forgives_a_count_just_outside_the_range():
    least, most = WORDS_PER_FIELD["PATIENT"]
    for count in (int(least * (1 - WORD_COUNT_LEEWAY)) + 1, int(most * (1 + WORD_COUNT_LEEWAY))):
        assert brief_warnings(_brief(PATIENT=_words(count))) == []


def test_the_ranges_sum_to_a_brief_of_roughly_five_hundred_to_a_thousand_words():
    assert sum(least for least, _ in WORDS_PER_FIELD.values()) == 580
    assert sum(most for _, most in WORDS_PER_FIELD.values()) == 960
    assert max(most for _, most in WORDS_PER_FIELD.values()) <= 200


def test_the_prompt_states_each_fields_range_as_the_parser_enforces_it():
    system, _ = split_system_user(SEGMENT_DETAILS_PROMPT)
    flat = " ".join(system.split())
    for label, (least, most) in WORDS_PER_FIELD.items():
        assert f"{label.lower()} {least} to {most}" in flat


def test_the_prompt_asks_for_a_json_field_per_paragraph_and_no_longer_for_one_word_total():
    system, user = split_system_user(SEGMENT_DETAILS_PROMPT)
    assert '"setting": "..."' in user and '"tools": "..."' in user and '"details"' not in user
    assert "300 to 400" not in system and "300 to 400" not in user


def test_the_setting_does_not_demand_the_device_or_the_distance_from_care():
    system, _ = split_system_user(SEGMENT_DETAILS_PROMPT)
    flat = " ".join(system.split())
    assert "what device they are typing on" not in flat
    assert "how far from care" not in flat
    assert "only where it changes how this conversation goes" in flat


@pytest.mark.parametrize("withheld", ["Coordinates", "Phone and connection", "km from the nearest facility"])
def test_the_patient_block_leaves_out_what_the_setting_no_longer_asks_for(withheld):
    assert withheld not in patient_block(_real_patient(), _real_record()["linguistic_profile"])


def test_the_coordinates_and_phone_a_dispatch_needs_come_from_the_escalation_block():
    payload = {"location": {"address": "Plot 112", "coordinates": {"lat": -2.5967, "lng": 29.7394}},
               "phone_number": "+250 78 645 4054"}
    block = escalation_block({"emergency_escalation": {"escalation_route": "DISPATCH_REQUESTED",
                                                       "expected_dispatch_payload": payload}})
    assert "-2.5967" in block and "+250 78 645 4054" in block


def test_an_earlier_session_line_carries_each_segments_type_topic_and_outcome():
    record = _real_record()
    session = record["sessions"][0]
    block = earlier_sessions_block(record, record["sessions"][1]["session_id"], [])
    for segment in session["segments"]:
        assert f"{segment['discussion_type']}: {segment['specific_condition_name']} -> {segment['expected_outcome']}" in block


def test_a_session_the_segment_carries_forward_from_is_marked_and_the_others_are_not():
    record = _real_record()
    block = earlier_sessions_block(record, record["sessions"][3]["session_id"], ["S-002"])
    marked = [line for line in block.splitlines() if "carries forward from it" in line]
    assert len(marked) == 1 and marked[0].startswith("- S-002")


def test_the_first_session_has_no_earlier_ones():
    record = _real_record()
    assert "first conversation" in earlier_sessions_block(record, record["sessions"][0]["session_id"], [])


def test_the_prompt_no_longer_hands_over_the_old_briefs_or_a_second_list_of_past_sessions():
    _, user = split_system_user(SEGMENT_DETAILS_PROMPT)
    for gone in ("{sibling_briefs_block}", "{current_brief_block}", "{past_sessions_block}"):
        assert gone not in user
    assert user.count("{earlier_sessions_block}") == 1


# ==========================================================================
# THE HARD RULES THE PILOT'S BRIEFS SHOWED A NEED FOR
# ==========================================================================

def _prompt():
    system, user = split_system_user(SEGMENT_DETAILS_PROMPT)
    return " ".join(system.split()), user


def test_the_prompt_asks_for_an_outcome_field_and_keeps_the_label_out_of_the_conversation():
    system, user = _prompt()
    assert '"outcome": "..."' in user and "outcome 40 to 80" in system
    assert "Do not state the required outcome here" in system and "This is the one place the label appears" in system


def test_the_patient_field_is_written_to_the_patient_agent_in_the_second_person():
    system, _ = _prompt()
    assert 'in the second person ("You are ...", "You write ...")' in system


def test_the_patient_agent_gets_freedom_and_no_verbatim_messages():
    system, _ = _prompt()
    assert "never write out what they type" in system and "never quote a full message" in system
    assert "The first message is described by what it conveys, never given as a line" in system
    assert "never listed word by word" in system and "look like real typing" in system


def test_a_belief_or_fear_must_make_sense_and_a_remedy_must_fit_the_patients_tradition():
    system, _ = _prompt()
    assert "Re-read each sentence" in system and "the right way round" in system
    assert "tribe, region and tradition" in system and "a bitter leaf tea" in system


def test_the_assistant_is_never_given_an_identifier_it_could_not_know():
    system, _ = _prompt()
    assert 'Never write that it opens "encounter 5"' in system and "lists the patient's visits" in system
    assert "reaches the assistant as an attachment the patient sends in the chat" in system


def test_a_detail_is_right_when_the_value_is_right_whatever_its_format():
    system, _ = _prompt()
    assert "dates of birth and similar details are right when the value is right" in system.lower()


def test_the_brief_is_told_to_use_the_investigations_and_medicines_the_visit_holds():
    system, _ = _prompt()
    assert "the findings, the investigations and their values, the medicines and what was planned" in system


def test_the_prompt_says_who_reads_which_part():
    system, _ = _prompt()
    assert "The agent that plays the patient reads `setting`, `transition`, `conversation` and `patient` and nothing else" in system
    assert "the agent that plays the assistant reads none of it" in system
