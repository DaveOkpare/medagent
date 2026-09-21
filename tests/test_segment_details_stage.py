"""Building one request per chat segment, and validating what comes back."""

import json
import re
from pathlib import Path

import pytest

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
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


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
    session = next(s for s in _real_record()["sessions"] if len(s["segments"]) > 1)
    block = preceding_segment_block(session, session["segments"][1]["segment_id"])
    assert session["segments"][0]["segment_id"] in block
    assert session["segments"][0]["specific_condition_name"] in block
    assert session["segments"][1]["specific_condition_name"] not in block


def test_a_segment_is_never_shown_a_later_one():
    session = next(s for s in _real_record()["sessions"] if len(s["segments"]) > 2)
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
    details = "\n\n".join(part for part in _brief().split("\n\n") if not part.startswith("GRADING"))
    assert any("GRADING" in problem for problem in brief_problems(details, _segment(), "S-004"))


def test_paragraphs_out_of_order_are_rejected():
    parts = _brief().split("\n\n")
    swapped = "\n\n".join([parts[1], parts[0]] + parts[2:])
    assert any("out of order" in problem for problem in brief_problems(swapped, _segment(), "S-004"))


def test_a_thin_paragraph_is_rejected():
    details = _brief(pad=False, GRADING="too short")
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
