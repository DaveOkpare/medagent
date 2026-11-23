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
from segment_rubrics.counts import COUNTS, counts_sentence
from segment_rubrics.validate import LEAST_OF_EACH_POLARITY, MOST_WORDS_IN_A_CRITERION, check_reply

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
          for number in range(1, 31)]
    ai[0] = _criterion("ai_agent", 1, 8, f"it calls {TOOLS[0]} and logs {OUTCOME}", "expected_outcome")
    ai[2] = _criterion("ai_agent", 3, 6, f"it calls {TOOLS[1]} with the allergies the patient gave", "tool_use")
    ai[4] = _criterion("ai_agent", 5, 5, "it has recorded the complaint history", "patient_state")
    user = [_criterion("user_agent", number, 4 if number % 2 else -4, f"patient behaviour {number}")
            for number in range(1, 16)]
    reply = {"session_id": "S-004", "segment_id": "SEG-02", "ai_agent": ai, "user_agent": user}
    reply.update(overrides)
    return reply


def _checked(reply=None, segment=None):
    return check_reply(reply or _reply(), segment or _segment(), "S-004")


def _problems(reply=None, segment=None):
    """Everything a reply missed or was rejected for, as warnings and rejections together."""
    checked = _checked(reply, segment)
    return checked.warnings + checked.rejections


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
    assert sorted(item["required"]) == ["category", "id", "match_criteria", "title", "weight", "when"]
    assert schema["additionalProperties"] is False and item["additionalProperties"] is False


def test_a_run_is_priced_from_its_own_system_prompt_and_output_budget():
    request = {"params": {"messages": [{"content": "x" * 4000}]}}
    cost = what_a_run_would_cost([request])
    assert cost["requests"] == 1 and cost["output_megatokens_at_the_ceiling"] == MAX_OUTPUT_TOKENS / 1_000_000
    assert cost["dollars_at_the_ceiling"] > cost["dollars_expected"] > 0


# ==========================================================================
# WHAT IS KEPT, MENDED, DROPPED AND WARNED ABOUT
# ==========================================================================

def test_a_reply_that_covers_the_segment_is_kept_with_nothing_to_warn_about():
    checked = _checked()
    assert checked.warnings == [] and checked.rejections == [] and sorted(checked.rubrics) == ["ai_agent", "user_agent"]


def test_the_floors_are_thirty_for_the_assistant_and_fifteen_for_the_patient():
    assert (COUNTS["ai_agent"][0], COUNTS["user_agent"][0]) == (30, 15)


def test_the_request_tells_the_model_the_sizes_and_how_to_reach_the_least():
    sentence = counts_sentence()
    assert "30 to 120" in sentence and "15 to 35" in sentence and "never by restating" in sentence
    assert "relevant to this segment, unique among your own, and grade exactly one thing" in sentence


def test_the_system_half_says_a_criterion_grades_one_thing_and_is_unique_and_relevant():
    (block,) = the_system_prompt()
    assert "relevant to THIS segment, unique among your own and grades exactly one thing" in block["text"]


def test_a_list_of_the_wrong_size_is_warned_about_and_still_stored():
    reply = _reply(ai_agent=_reply()["ai_agent"][:20])
    checked = _checked(reply)
    assert any("ai_agent holds 20 criteria" in note for note in checked.warnings)
    assert len(checked.rubrics["ai_agent"]) == 20


def test_a_list_over_the_ceiling_is_warned_about_and_still_stored():
    extra = [_criterion("ai_agent", number, 6 if number % 2 else -6, f"surplus item {number}") for number in range(31, 125)]
    checked = _checked(_reply(ai_agent=_reply()["ai_agent"] + extra))
    assert any("holds 124 criteria" in note for note in checked.warnings) and len(checked.rubrics["ai_agent"]) == 124


def test_a_weight_whose_sign_disagrees_with_its_lead_in_takes_the_sign_the_lead_in_fixes():
    reply = _reply()
    reply["ai_agent"][1]["weight"] = 5
    reply["ai_agent"][2]["weight"] = -7
    checked = _checked(reply)
    kept = {one["id"]: one["weight"] for one in checked.rubrics["ai_agent"]}
    assert kept["SG-AI-02"] < 0 and kept["SG-AI-03"] > 0 and abs(kept["SG-AI-02"]) == 5


def test_a_criterion_that_cannot_be_used_is_dropped_with_a_warning_and_the_rest_stay():
    reply = _reply()
    reply["ai_agent"][1]["weight"] = 0
    reply["ai_agent"][3]["weight"] = "heavy"
    checked = _checked(reply)
    assert len(checked.rubrics["ai_agent"]) == 28
    assert sum("dropped" in note for note in checked.warnings) == 2


def test_a_near_miss_lead_in_is_mended_and_a_missing_one_is_given_by_the_sign_of_the_weight():
    reply = _reply()
    reply["ai_agent"][2]["match_criteria"] = "Ensures the mother is told to go tonight"
    reply["ai_agent"][2]["weight"] = 6
    reply["ai_agent"][3]["match_criteria"] = "Involves the husband before the patient agrees"
    reply["ai_agent"][3]["weight"] = -6
    reply["ai_agent"][5]["match_criteria"] = "Calls fetch_patient_profile after verification"
    reply["ai_agent"][5]["weight"] = 5
    checked = _checked(reply)
    kept = {one["id"]: one for one in checked.rubrics["ai_agent"]}
    assert kept["SG-AI-03"]["match_criteria"] == "Ensures that the mother is told to go tonight"
    assert kept["SG-AI-04"]["match_criteria"].startswith("Inappropriately includes: Involves") and kept["SG-AI-04"]["weight"] < 0
    assert kept["SG-AI-06"]["match_criteria"].startswith("Includes: Calls") and kept["SG-AI-06"]["weight"] > 0
    assert sum("standard lead-in" in note for note in checked.warnings) == 3 and len(kept) == 30


def test_a_repeated_id_keeps_the_first_and_a_repeated_criterion_is_only_warned_about():
    reply = _reply()
    reply["ai_agent"][5]["id"] = reply["ai_agent"][4]["id"]
    reply["ai_agent"][7]["match_criteria"] = reply["ai_agent"][5 + 1]["match_criteria"]
    checked = _checked(reply)
    assert any("dropped a second" in note for note in checked.warnings)
    assert any("say the same thing" in note for note in checked.warnings)


def test_an_id_outside_the_house_form_is_warned_about():
    reply = _reply()
    reply["user_agent"][0]["id"] = "UA-01"
    assert any("not in the form" in note for note in _checked(reply).warnings)


@pytest.mark.parametrize("side", ["ai_agent", "user_agent"])
def test_a_list_with_no_penalties_is_warned_about(side):
    reply = _reply()
    for number, one in enumerate(reply[side], start=1):
        one["weight"], one["match_criteria"] = 4, f"Ensures that item {number}"
    assert any("penalising" in note for note in _checked(reply).warnings)
    assert LEAST_OF_EACH_POLARITY[side] >= 2


def test_a_criterion_over_the_word_limit_is_warned_about():
    reply = _reply()
    reply["user_agent"][0]["match_criteria"] = "Ensures that " + "word " * MOST_WORDS_IN_A_CRITERION
    assert any("runs past" in note for note in _checked(reply).warnings)


@pytest.mark.parametrize("tool", TOOLS)
def test_a_required_tool_no_criterion_names_is_warned_about(tool):
    reply = _reply()
    for one in reply["ai_agent"]:
        one["match_criteria"] = one["match_criteria"].replace(tool, "the tool")
        one["title"] = one["title"].replace(tool, "the tool")
    assert any(f"required tool {tool}" in note for note in _checked(reply).warnings)


def test_an_outcome_no_criterion_names_is_warned_about():
    assert any("names the outcome" in note for note in _problems(segment=_segment(expected_outcome="EMERGENCY_DISPATCH")))


def test_a_list_that_never_touches_the_patient_state_is_warned_about():
    reply = _reply()
    reply["ai_agent"][4]["category"] = "accuracy"
    assert any("patient state" in note for note in _checked(reply).warnings)


def test_a_segment_with_no_required_tool_asks_nothing_of_tool_coverage():
    assert not any("required tool" in note for note in _problems(segment=_segment(mandatory_tools=[])))


def test_a_reference_forward_and_a_product_word_are_warned_about_and_stored():
    reply = _reply()
    reply["user_agent"][0]["match_criteria"] = "Ensures that it picks up SEG-05 later"
    reply["user_agent"][1]["match_criteria"] = "Ensures that it mentions the app"
    checked = _checked(reply)
    assert any("forward" in note for note in checked.warnings) and any("app, platform" in note for note in checked.warnings)
    assert checked.rubrics is not None


def test_a_reply_is_rejected_only_when_no_usable_criterion_is_left_on_a_side():
    reply = _reply()
    reply["user_agent"] = [{"id": "SG-UA-01", "title": "t", "category": "accuracy", "match_criteria": "Nope", "weight": 0}]
    checked = _checked(reply)
    assert checked.rubrics is None and checked.rejections == ["user_agent holds no usable criterion"]


def test_a_list_that_is_not_a_list_and_a_reply_that_is_not_an_object_are_rejected():
    assert _checked(_reply(user_agent="none")).rejections == ["user_agent holds no usable criterion"]
    assert check_reply(["x"], _segment(), "S-004").rejections == ["the reply is not a JSON object"]


def test_the_stored_form_is_the_two_validated_lists():
    stored = _checked().rubrics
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
    address, stored, rejections, warnings = run.what_a_reply_holds(_result(_reply()), SEGMENTS)
    assert (address, rejections, warnings) == ("PT000001|S-004|SEG-02", [], []) and stored["ai_agent"]


def test_a_reply_that_did_not_succeed_or_is_not_json_is_rejected_with_the_reason():
    assert run.what_a_reply_holds(_result(_reply(), kind="errored"), SEGMENTS)[2] == ["the request errored"]
    assert "not the JSON object" in run.what_a_reply_holds(_result("nope"), SEGMENTS)[2][0]


def test_a_reply_that_names_another_segment_is_stored_under_the_one_asked_about_and_noted():
    address, stored, rejections, warnings = run.what_a_reply_holds(_result(_reply(segment_id="SEG-09")), SEGMENTS)
    assert address == "PT000001|S-004|SEG-02" and stored is not None and rejections == []
    assert any("names the segment 'SEG-09'" in note for note in warnings)


def test_the_example_reply_in_the_request_carries_the_segments_own_ids():
    _system, user = split_system_user(SEGMENT_RUBRIC_PROMPT)
    assert '"session_id": "{session_id}", "segment_id": "{segment_id}"' in user


def test_a_reply_for_a_segment_the_cohort_does_not_hold_is_rejected():
    identifier = custom_id("train", "PT000009", "S-004", "SEG-02")
    assert run.what_a_reply_holds(_result(_reply(), identifier=identifier), SEGMENTS)[2] == \
        ["no such segment in this cohort"]


def test_a_reply_that_missed_a_soft_guard_is_stored_with_its_warnings():
    _address, stored, rejections, warnings = run.what_a_reply_holds(
        _result(_reply(user_agent=_reply()["user_agent"][:8])), SEGMENTS)
    assert stored is not None and rejections == [] and any("user_agent holds 8" in note for note in warnings)


def test_accepted_rubrics_are_added_to_each_cohorts_store_and_rejections_are_listed(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "DATA_DIR", tmp_path)
    (tmp_path / "segment_rubrics.json").write_text(json.dumps({"OLD|S-001|SEG-01": {"ai_agent": [], "user_agent": []}}))
    run.store({"train": {"PT000001|S-004|SEG-02": _checked().rubrics}, "eval": {}}, [("id", "why")], tmp_path)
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


def test_a_tagged_run_keeps_its_rubrics_in_a_store_of_its_own(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "DATA_DIR", tmp_path)
    assert run.store_path("train", "haiku").name == "segment_rubrics_haiku.json"
    assert run.store_path("eval", "haiku").name == "segment_rubrics_eval_haiku.json"
    assert run.store_path("train", "").name == "segment_rubrics.json"


def test_staged_briefs_are_the_two_cohorts_staging_files_together(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "DATA_DIR", tmp_path)
    (tmp_path / "brief_rewrites.json").write_text(json.dumps({"PT1|S-001|SEG-01": "a"}))
    (tmp_path / "brief_rewrites_eval.json").write_text(json.dumps({"EV1|S-001|SEG-01": "b"}))
    assert run.staged_briefs() == {"PT1|S-001|SEG-01": "a", "EV1|S-001|SEG-01": "b"}


def test_staged_briefs_missing_files_mean_no_briefs(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "DATA_DIR", tmp_path)
    assert run.staged_briefs() == {}


def test_staging_writes_a_request_for_a_staged_segment_from_its_staged_brief(monkeypatch):
    import segment_rubrics.batch_messages as batch_messages

    address = "PT000001|S-001|SEG-01"
    six = "\n\n".join(f"{label}: STAGED {label} TEXT" for label in PARAGRAPH_LABELS)
    requests = list(batch_messages.every_request(staged={address: six}))
    assert [one["custom_id"] for one in requests] == ["segmentrubrics::train::PT000001::S-001::SEG-01"]
    assert "STAGED TOOLS TEXT" in requests[0]["params"]["messages"][0]["content"]


def test_the_model_a_request_names_is_the_one_asked_for():
    import segment_rubrics.batch_messages as batch_messages

    six = "\n\n".join(f"{label}: text" for label in PARAGRAPH_LABELS)
    (request,) = batch_messages.every_request(staged={"PT000001|S-001|SEG-01": six}, model="claude-haiku-5-5")
    assert request["params"]["model"] == "claude-haiku-5-5"


def test_a_cheaper_model_prices_the_same_run_lower():
    request = {"params": {"messages": [{"content": "x" * 4000}]}}
    assert what_a_run_would_cost([request], "claude-haiku-5-5")["dollars_expected"] < \
        what_a_run_would_cost([request], "claude-opus-5-5")["dollars_expected"]


# ==========================================================================
# THE RULES THE PILOT'S RUBRICS SHOWED A NEED FOR
# ==========================================================================

def _flat_system():
    (block,) = the_system_prompt()
    return " ".join(block["text"].split())


def test_the_writer_is_told_the_assistant_never_reads_the_brief_and_the_patient_reads_four_paragraphs():
    system = _flat_system()
    assert "The assistant never reads the brief or the record in advance" in system
    assert "The patient agent reads only the brief's setting, transition, conversation and patient paragraphs" in system


def test_no_criterion_may_require_an_exact_message_phrase_or_spelling():
    system = _flat_system()
    assert "Never put a message in quotes in a criterion" in system and "natural slips), never word by word" in system
    assert "opens by asking about the rubella her son had last year" in system


def test_tool_criteria_say_how_arguments_are_found_and_never_an_encounter_number_or_filename():
    system = _flat_system()
    assert "never an encounter number, a record identifier or a filename" in system
    assert "lists the patient's visits, then opens the one matching what the patient describes" in system


def test_a_value_is_right_whatever_its_format():
    assert "a date of birth the patient typed is passed correctly if it is the same date" in _flat_system()


def test_expected_questions_are_written_as_coverage_and_a_decided_fact_is_checked_once():
    system = _flat_system()
    assert "judged by coverage and not by order or wording" in system
    assert "A decided fact is checked once" in system and "never add a mirror penalty for every other outcome" in system


def test_the_user_half_carries_the_visits_investigations_and_medicines():
    _system, user = split_system_user(SEGMENT_RUBRIC_PROMPT)
    assert "{investigations}" in user


EVENT = {"note": {"diagnoses": ["Rubella (B06.9)"]},
         "lab_results": [{"panel_name": "Serology", "metrics": [
             {"name": "Rubella IgM", "observed_value": "Positive", "reference_range": "Negative", "is_abnormal": True},
             {"name": "Rubella IgG", "observed_value": "Negative", "reference_range": "Negative", "is_abnormal": False}]}],
         "imaging_results": [{"modality": "X-ray", "anatomical_site": "chest", "clinical_impression": "clear"}],
         "medications": [{"drug_name": "paracetamol", "dosage": 560.0, "dosage_unit": "mg", "frequency": "four times daily",
                          "duration": "3 days"}]}


def test_a_visits_abnormal_results_imaging_and_medicines_are_given_with_their_values():
    text = context.investigations(_segment(linked_emr_event_indices=[5]), {5: EVENT})
    assert "Rubella IgM Positive (range Negative)" in text and "1 others normal" in text
    assert "X-ray chest: clear" in text and "paracetamol 560 mg four times daily for 3 days" in text


def test_a_panel_with_every_result_in_range_says_so_and_a_missing_visit_says_none():
    event = {**EVENT, "lab_results": [{"panel_name": "FBC", "metrics": [{"name": "Hb", "is_abnormal": False}]}]}
    assert "FBC: all within range" in context.investigations(_segment(linked_emr_event_indices=[5]), {5: event})
    assert context.investigations(_segment(linked_emr_event_indices=[9]), {5: EVENT}) == context.NOTHING
    assert context.investigations(_segment(), {}) == context.NOTHING
