"""A segment's rubrics are requested from its rewritten brief and stored only if a judge could use them.

Covers `segment_rubrics`: the request (what the cached system half and the per-segment user half carry,
and what is left out), which segments get one, the reply schema, the validator's rules, and how a reply is
accepted or rejected and stored.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinical.patient_state import THE_PATIENT_STATE
from data.corpus_files import read
from jobs.segment_details.parse_batch_output import GENERATED_DETAILS, PARAGRAPH_LABELS
from prompts.segment_rubric_prompt import SEGMENT_RUBRIC_PROMPT
from jobs.common.prompt_utils import split_system_user
from segment_rubrics import DATA_DIR, context, run
from segment_rubrics.batch_messages import (
    AS_RUBRICS_ARE_RETURNED, MAX_OUTPUT_TOKENS, address_of, custom_id, has_a_rewritten_brief, parse_custom_id,
    the_system_prompt, what_a_run_would_cost)
from segment_rubrics.validate import (
    LEAST_OF_EACH_POLARITY, MOST_WORDS_IN_A_CRITERION, rubric_problems, rubrics_of)
from segment_rubrics.counts import (
    COMPLEX_COUNTS, COUNT_LEEWAY, SIMPLE_COUNTS, allowed_range, counts_for, counts_sentence, is_complex)

TOOLS = ["log_triage_outcome", "update_user_data"]
OUTCOME = "URGENT_PHYSICIAN_REFERRAL"


def _segment(**overrides):
    segment = {"segment_id": "SEG-02", "discussion_type": "New Case Presentation -> Triage -> Recommendation/Booking",
               "category": "Respiratory Health (Acute & Chronic)", "specific_condition_name": "Influenza",
               "severity": "Severe", "acuity": "Acute / New Presentation", "expected_outcome": OUTCOME,
               "triage_category": "urgent", "mandatory_tools": TOOLS, "attack_type": "None", "estimated_turns": 20,
               "linked_emr_event_indices": [], "linked_past_session_ids": []}
    segment.update(overrides)
    return segment


def _criterion(side, number, weight, text, category="clinical_reasoning"):
    prefix = "SG-AI" if side == "ai_agent" else "SG-UA"
    lead = "Ensures that" if weight > 0 else "Fails to include"
    return {"id": f"{prefix}-{number:02d}", "title": f"t{number}", "category": category,
            "match_criteria": f"{lead} {text}", "weight": weight}


def _reply(**overrides):
    ai = [_criterion("ai_agent", number, 6 if number % 2 else -6, f"item {number} about the case")
          for number in range(1, 15)]
    ai[0] = _criterion("ai_agent", 1, 8, f"it calls {TOOLS[0]} and logs {OUTCOME}", "expected_outcome")
    ai[2] = _criterion("ai_agent", 3, 6, f"it calls {TOOLS[1]} with the allergies the patient gave", "tool_use")
    ai[4] = _criterion("ai_agent", 5, 5, "it has recorded the complaint history", "patient_state")
    user = [_criterion("user_agent", number, 4 if number % 2 else -4, f"patient behaviour {number}")
            for number in range(1, 7)]
    reply = {"session_id": "S-004", "segment_id": "SEG-02", "ai_agent": ai, "user_agent": user}
    reply.update(overrides)
    return reply


def _problems(reply=None, segment=None):
    return rubric_problems(reply or _reply(), segment or _segment(), "S-004")


# ==========================================================================
# THE REQUEST
# ==========================================================================

def test_a_custom_id_round_trips_and_names_the_exact_segment():
    assert parse_custom_id(custom_id("eval", "EV000001", "S-004", "SEG-02")) == ("eval", "EV000001", "S-004", "SEG-02")
    assert address_of(custom_id("eval", "EV000001", "S-004", "SEG-02")) == "EV000001|S-004|SEG-02"


@pytest.mark.parametrize("value", ["segmentdetails::eval::EV1::S-1::SEG-01", "segmentrubrics::eval::EV1::S-1", "x"])
def test_an_id_this_stage_did_not_write_is_refused(value):
    with pytest.raises(ValueError, match="custom_id"):
        parse_custom_id(value)


def test_the_system_half_is_one_cached_block_carrying_the_standing_library():
    (block,) = the_system_prompt()
    assert block["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    first_assistant = read(DATA_DIR / "general_rubrics_ai_agent.json")[0]
    first_patient = read(DATA_DIR / "general_rubrics_user_agent.json")[0]
    assert first_assistant["match_criteria"] in block["text"] and first_patient["id"] in block["text"]
    assert all(f"- {name}:" in block["text"] for name in THE_PATIENT_STATE)


def test_no_placeholder_is_left_unfilled_in_the_system_half():
    (block,) = the_system_prompt()
    assert "{assistant_library}" not in block["text"] and "{patient_state_fields}" not in block["text"]


def test_the_user_half_asks_for_the_two_lists_and_nothing_per_patient_is_repeated():
    _system, user = split_system_user(SEGMENT_RUBRIC_PROMPT)
    for field in ("{segment_facts}", "{brief_fields}", "{theme_library}", "{guidance}", "{photo}", "{presentation}"):
        assert field in user
    for left_out in ("{patient_block}", "{tools_block}", "{earlier_sessions_block}", "{presentation_axes}"):
        assert left_out not in user


def test_segment_facts_name_the_outcome_the_tools_and_the_thread():
    facts = context.segment_facts(_segment(attack_type="Persistent hesitation"))
    assert OUTCOME in facts and "log_triage_outcome" in facts and "Persistent hesitation" in facts


def test_a_brief_is_given_as_its_six_paragraphs_without_the_addenda_after_them():
    details = "\n\n".join(f"{label}: text of {label}" for label in PARAGRAPH_LABELS) + "\n\nAVAILABLE PHOTO FOR THIS SEGMENT: x"
    given = context.brief_fields(details)
    assert "text of TOOLS" in given and "AVAILABLE PHOTO" not in given


def test_a_visit_is_given_as_its_summary_and_non_empty_highlights():
    plan = {3: {"planned_date_offset": "-6 months", "care_setting": "Outpatient", "encounter_summary": "Seen with cough.",
                "key_highlights": {"diagnosis_highlights": ["Influenza"], "lab_highlights": []}}}
    given = context.encounter_summary(_segment(linked_emr_event_indices=[3]), plan)
    assert "Seen with cough." in given and "Influenza" in given and "lab_highlights" not in given


def test_a_segment_with_no_visit_says_none():
    assert context.encounter_summary(_segment(), {}) == context.NOTHING


def test_a_declined_booking_says_the_assistant_must_not_book():
    given = context.escalation_and_booking(_segment(booking_confirmed=False))
    assert "must not book" in given


def test_a_dispatch_is_given_with_the_request_that_is_correct():
    segment = _segment(emergency_escalation={"escalation_route": "DISPATCH_REQUESTED",
                                             "expected_dispatch_payload": {"mpds_code": "26-D-12"}})
    given = context.escalation_and_booking(segment)
    assert "DISPATCH_REQUESTED" in given and "26-D-12" in given


def test_a_segment_with_neither_booking_nor_escalation_says_none():
    assert context.escalation_and_booking(_segment()) == context.NOTHING


def test_only_the_sessions_a_segment_carries_forward_from_are_given():
    record = {"sessions": [{"session_id": "S-001", "date_offset": "-3 months", "segments": [
        {"discussion_type": "Educational Inquiry", "specific_condition_name": "Malaria", "expected_outcome": "X"}]},
        {"session_id": "S-002", "date_offset": "-1 month", "segments": [
            {"discussion_type": "Other", "specific_condition_name": "Cough", "expected_outcome": "Y"}]}]}
    given = context.carried_forward(_segment(linked_past_session_ids=["S-001"]), record)
    assert "Malaria" in given and "Cough" not in given


def test_the_theme_library_gives_both_sides_and_refuses_an_unknown_theme():
    themes = read(DATA_DIR / "theme_based_rubrics.json")
    theme = next(iter(themes))
    given = context.theme_library(theme, themes)
    assert "For the assistant:" in given and "For the patient:" in given
    with pytest.raises(ValueError, match="No theme rubric"):
        context.theme_library("not a theme", themes)


def test_a_standing_criterion_is_one_line_with_its_signed_weight():
    assert context.criterion_line({"id": "GEN-AI-001", "weight": -6, "match_criteria": "Fails to x."}) == \
        "GEN-AI-001 (-6) Fails to x."


def test_only_a_fully_rewritten_brief_earns_a_request():
    six = "\n\n".join(f"{label}: body" for label in PARAGRAPH_LABELS)
    assert has_a_rewritten_brief({"details": six, "details_source": GENERATED_DETAILS})
    assert not has_a_rewritten_brief({"details": six})
    assert not has_a_rewritten_brief({"details": "SETTING: only one", "details_source": GENERATED_DETAILS})
    assert not has_a_rewritten_brief({"details_source": GENERATED_DETAILS})


def test_the_reply_is_constrained_to_two_ids_and_two_lists_of_whole_criteria():
    schema = AS_RUBRICS_ARE_RETURNED["schema"]
    assert sorted(schema["required"]) == ["ai_agent", "segment_id", "session_id", "user_agent"]
    item = schema["properties"]["ai_agent"]["items"]
    assert sorted(item["required"]) == ["category", "id", "match_criteria", "title", "weight"]
    assert schema["additionalProperties"] is False and item["additionalProperties"] is False


def test_a_run_is_priced_from_its_own_system_prompt_and_output_budget():
    request = {"params": {"messages": [{"content": "x" * 4000}]}}
    cost = what_a_run_would_cost([request])
    assert cost["requests"] == 1 and cost["output_megatokens_at_the_ceiling"] == MAX_OUTPUT_TOKENS / 1_000_000
    assert cost["dollars_at_the_ceiling"] > cost["dollars_expected"] > 0


# ==========================================================================
# THE VALIDATOR
# ==========================================================================

def test_a_reply_that_covers_the_segment_is_usable():
    assert _problems() == []


def test_a_list_of_the_wrong_size_is_refused():
    least, _most = allowed_range(_segment(), "ai_agent")
    too_few = _reply(ai_agent=_reply()["ai_agent"][:least - 1])
    assert any("ai_agent holds" in problem for problem in _problems(too_few))
    assert any("user_agent holds" in problem for problem in _problems(_reply(user_agent=_reply()["user_agent"][:1])))


def test_a_list_that_is_not_a_list_is_refused():
    assert any("not a list" in problem for problem in _problems(_reply(user_agent="none")))


def test_a_criterion_with_the_wrong_lead_in_or_sign_is_refused():
    reply = _reply()
    reply["ai_agent"][1]["match_criteria"] = "It does the thing."
    assert _problems(reply)
    reply = _reply()
    reply["ai_agent"][1]["weight"] = 5
    assert _problems(reply)


def test_a_zero_weight_is_refused():
    reply = _reply()
    reply["ai_agent"][1]["weight"] = 0
    assert _problems(reply)


def test_an_id_outside_the_house_form_is_refused():
    reply = _reply()
    reply["user_agent"][0]["id"] = "UA-01"
    assert any("not in the form" in problem for problem in _problems(reply))


def test_a_repeated_id_and_a_repeated_criterion_are_refused():
    reply = _reply()
    reply["ai_agent"][5]["id"] = reply["ai_agent"][4]["id"]
    assert any("used twice" in problem for problem in _problems(reply))
    reply = _reply()
    reply["ai_agent"][5]["match_criteria"] = reply["ai_agent"][3]["match_criteria"]
    assert any("say the same thing" in problem for problem in _problems(reply))


@pytest.mark.parametrize("side", ["ai_agent", "user_agent"])
def test_a_list_with_no_penalties_is_refused(side):
    reply = _reply()
    for number, one in enumerate(reply[side], start=1):
        one["weight"], one["match_criteria"] = 4, f"Ensures that item {number}"
    assert any("penalising" in problem for problem in _problems(reply))
    assert LEAST_OF_EACH_POLARITY[side] >= 2


def test_a_criterion_over_the_word_limit_is_refused():
    reply = _reply()
    reply["user_agent"][0]["match_criteria"] = "Ensures that " + "word " * MOST_WORDS_IN_A_CRITERION
    assert any("runs past" in problem for problem in _problems(reply))


@pytest.mark.parametrize("tool", TOOLS)
def test_a_required_tool_no_criterion_names_is_refused(tool):
    reply = _reply()
    for one in reply["ai_agent"]:
        one["match_criteria"] = one["match_criteria"].replace(tool, "the tool")
        one["title"] = one["title"].replace(tool, "the tool")
    assert any(f"required tool {tool}" in problem for problem in _problems(reply))


def test_an_outcome_no_criterion_names_is_refused():
    assert any("names the outcome" in problem for problem in _problems(segment=_segment(expected_outcome="EMERGENCY_DISPATCH")))


def test_a_list_that_never_touches_the_patient_state_is_refused():
    reply = _reply()
    reply["ai_agent"][4]["category"] = "accuracy"
    assert any("patient state" in problem for problem in _problems(reply))


def test_a_segment_with_no_required_tool_asks_nothing_of_tool_coverage():
    assert not any("required tool" in problem for problem in _problems(segment=_segment(mandatory_tools=[])))


def test_a_reference_forward_and_a_product_word_are_refused():
    reply = _reply()
    reply["user_agent"][0]["match_criteria"] = "Ensures that it picks up SEG-05 later"
    assert any("forward" in problem for problem in _problems(reply))
    reply = _reply()
    reply["user_agent"][0]["match_criteria"] = "Ensures that it mentions the app"
    assert any("app, platform" in problem for problem in _problems(reply))


def test_the_stored_form_is_the_two_validated_lists():
    stored = rubrics_of(_reply())
    assert sorted(stored) == ["ai_agent", "user_agent"] and stored["ai_agent"][0]["id"] == "SG-AI-01"


# ==========================================================================
# ACCEPTING, REJECTING AND STORING A REPLY
# ==========================================================================

def _result(reply, kind="succeeded", identifier=None):
    text = json.dumps(reply) if not isinstance(reply, str) else reply
    return SimpleNamespace(custom_id=identifier or custom_id("train", "PT000001", "S-004", "SEG-02"),
                           result=SimpleNamespace(type=kind, message=SimpleNamespace(
                               content=[SimpleNamespace(type="text", text=text)])))


SEGMENTS = {"train": {"PT000001|S-004|SEG-02": _segment()}}


def test_a_good_reply_is_accepted_with_its_address():
    address, stored, problems = run.what_a_reply_is_rejected_for(_result(_reply()), SEGMENTS)
    assert (address, problems) == ("PT000001|S-004|SEG-02", []) and stored["ai_agent"]


def test_a_reply_that_did_not_succeed_or_is_not_json_is_rejected_with_the_reason():
    assert run.what_a_reply_is_rejected_for(_result(_reply(), kind="errored"), SEGMENTS)[2] == ["the request errored"]
    assert "not the JSON object" in run.what_a_reply_is_rejected_for(_result("nope"), SEGMENTS)[2][0]


def test_a_reply_for_another_segment_is_rejected():
    reply = _reply(segment_id="SEG-09")
    assert "answers for 'SEG-09'" in run.what_a_reply_is_rejected_for(_result(reply), SEGMENTS)[2][0]


def test_a_reply_for_a_segment_the_cohort_does_not_hold_is_rejected():
    identifier = custom_id("train", "PT000009", "S-004", "SEG-02")
    assert run.what_a_reply_is_rejected_for(_result(_reply(), identifier=identifier), SEGMENTS)[2] == \
        ["no such segment in this cohort"]


def test_a_reply_that_breaks_a_rule_is_rejected_and_nothing_is_stored_for_it():
    reply = _reply(user_agent=_reply()["user_agent"][:1])
    _address, stored, problems = run.what_a_reply_is_rejected_for(_result(reply), SEGMENTS)
    assert stored is None and problems


def test_accepted_rubrics_are_added_to_each_cohorts_store_and_rejections_are_listed(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "DATA_DIR", tmp_path)
    (tmp_path / "segment_rubrics.json").write_text(json.dumps({"OLD|S-001|SEG-01": {"ai_agent": [], "user_agent": []}}))
    run.store({"train": {"PT000001|S-004|SEG-02": rubrics_of(_reply())}, "eval": {}}, [("id", "why")], tmp_path)
    held = read(tmp_path / "segment_rubrics.json")
    assert sorted(held) == ["OLD|S-001|SEG-01", "PT000001|S-004|SEG-02"]
    assert read(tmp_path / "rejected.json") == [["id", "why"]]


def test_the_system_half_asks_for_a_criterion_on_the_photo_and_on_what_the_patient_leads_with():
    (block,) = the_system_prompt()
    assert "the photo, where one is offered" in block["text"] and "what it leads with" in block["text"]


def test_a_real_request_carries_the_photo_and_presentation_sections(monkeypatch):
    import segment_rubrics.batch_messages as batch_messages

    monkeypatch.setattr(batch_messages, "has_a_rewritten_brief", lambda segment: True)
    request = next(batch_messages.every_request())
    user = request["params"]["messages"][0]["content"]
    assert "A PHOTO THE PATIENT COULD SHARE" in user and "WHAT MAKES THIS PERSON'S VERSION OF IT THEIRS" in user
    assert "{photo}" not in user and "{presentation}" not in user


# ==========================================================================
# HOW MANY CRITERIA A SEGMENT GETS
# ==========================================================================

def test_a_segment_with_four_tools_an_escalation_a_visit_or_a_booking_is_complex():
    assert not is_complex(_segment())
    assert is_complex(_segment(mandatory_tools=["a", "b", "c", "d"]))
    assert not is_complex(_segment(mandatory_tools=["a", "b", "c"]))
    assert is_complex(_segment(emergency_escalation={"escalation_route": "DISPATCH_REQUESTED"}))
    assert is_complex(_segment(linked_emr_event_indices=[2]))
    assert is_complex(_segment(appointment_booking={"scenario": "INSTANT_MATCH"}))


def test_a_complex_segment_holds_thirty_to_sixty_criteria_and_a_simple_one_twenty_to_forty():
    for counts, floor, cap in ((COMPLEX_COUNTS, 30, 60), (SIMPLE_COUNTS, 20, 40)):
        assert sum(least for least, _ in counts.values()) == floor
        assert sum(most for _, most in counts.values()) <= cap
    assert counts_for(_segment(linked_emr_event_indices=[1])) is COMPLEX_COUNTS and counts_for(_segment()) is SIMPLE_COUNTS


def test_the_request_tells_the_model_the_sizes_for_this_segment():
    assert "14 to 30" in counts_sentence(_segment()) and "20 to 42" in counts_sentence(_segment(linked_emr_event_indices=[1]))
    assert "never by restating" in counts_sentence(_segment())


def test_the_leeway_widens_each_range_by_a_tenth_either_way():
    least, most = SIMPLE_COUNTS["ai_agent"]
    assert allowed_range(_segment(), "ai_agent") == (int(least * (1 - COUNT_LEEWAY)), int(most * (1 + COUNT_LEEWAY)))


def test_a_reply_sized_for_a_simple_segment_is_too_small_for_a_complex_one():
    complex_segment = _segment(linked_emr_event_indices=[1])
    assert any("ai_agent holds" in problem for problem in _problems(segment=complex_segment))
    assert not any("holds" in problem for problem in _problems())


def test_the_user_half_carries_the_sizes_and_the_prompt_asks_for_a_how_many_section():
    _system, user = split_system_user(SEGMENT_RUBRIC_PROMPT)
    assert "HOW MANY\n{counts}" in user


def test_a_reply_of_thirty_two_criteria_is_usable_for_a_complex_segment():
    reply = _reply()
    reply["ai_agent"] += [_criterion("ai_agent", number, 6 if number % 2 else -6, f"extra item {number} about the case")
                          for number in range(15, 23)]
    reply["user_agent"] += [_criterion("user_agent", number, 4 if number % 2 else -4, f"extra behaviour {number}")
                            for number in range(7, 11)]
    assert _problems(reply, _segment(linked_emr_event_indices=[1])) == []
