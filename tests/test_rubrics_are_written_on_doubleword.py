"""Segment rubrics on Doubleword's OpenAI-compatible batch API: the request line, the reply, the price, the library sample."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import read
from segment_rubrics import DATA_DIR, context
from segment_rubrics.batch_messages import FULL_LIBRARY, SAMPLED_LIBRARY, SAMPLED_PER_CATEGORY, the_system_prompt
from segment_rubrics.batch_messages import AS_RUBRICS_ARE_RETURNED
from segment_rubrics.doubleword import RATES, chat_request, dollars_of, reply_of, the_tag_of

MODEL = "deepseek-ai/DeepSeek-V4-Flash-0731"
REQUEST = {"custom_id": "segmentrubrics::train::PT000001::S-001::SEG-01",
           "params": {"system": [{"type": "text", "text": "SYSTEM TEXT"}],
                      "output_config": {"format": AS_RUBRICS_ARE_RETURNED},
                      "messages": [{"role": "user", "content": "USER TEXT"}]}}


def test_a_request_becomes_a_chat_completions_batch_line_with_the_wire_spelling_of_its_id():
    line = chat_request(REQUEST, MODEL)
    assert line["custom_id"] == "segmentrubrics__train__PT000001__S-001__SEG-01"
    assert (line["method"], line["url"]) == ("POST", "/v1/chat/completions")
    assert line["body"]["model"] == MODEL
    assert [m["role"] for m in line["body"]["messages"]] == ["system", "user"]
    assert line["body"]["messages"][0]["content"] == "SYSTEM TEXT"
    assert line["body"]["messages"][1]["content"] == "USER TEXT"


def test_no_cache_marker_is_sent_because_an_explicit_one_only_added_the_write_surcharge_in_a_batch():
    assert "cache_control" not in json.dumps(chat_request(REQUEST, MODEL))


def test_a_cache_write_costs_twice_the_input_rate_and_is_not_counted_as_plain_input():
    input_rate, _output, _cached = RATES[MODEL]
    spend = dollars_of([{"prompt_tokens": 1_000_000, "completion_tokens": 0, "cache_creation_input_tokens": 1_000_000}], MODEL)
    assert spend["cache_write_tokens"] == 1_000_000 and spend["dollars"] == pytest.approx(2 * input_rate, abs=1e-4)


def test_a_cache_read_reported_in_the_anthropic_field_is_counted_too():
    spend = dollars_of([{"prompt_tokens": 1_000_000, "completion_tokens": 0, "cache_read_input_tokens": 400_000}], MODEL)
    assert spend["cached_tokens"] == 400_000


def test_the_reply_is_constrained_to_the_rubric_schema():
    schema = chat_request(REQUEST, MODEL)["body"]["response_format"]["json_schema"]
    assert schema["strict"] is True and sorted(schema["schema"]["required"]) == [
        "ai_agent", "segment_id", "session_id", "user_agent"]


def _line(content, status=200, finish="stop"):
    return {"custom_id": "x", "response": {"status_code": status, "body": {"choices": [
        {"message": {"content": content}, "finish_reason": finish}], "usage": {}}}}


def test_a_reply_is_the_json_the_model_wrote():
    assert reply_of(_line('{"ai_agent": []}')) == ({"ai_agent": []}, "")


def test_a_failed_request_and_a_reply_that_is_not_json_say_why():
    assert "status 500" in reply_of(_line("", status=500))[1]
    reply, why = reply_of(_line('{"ai_agent": [', finish="length"))
    assert reply is None and "finish_reason length" in why


def test_a_line_with_no_response_is_a_failure_not_a_crash():
    assert reply_of({"custom_id": "x", "error": {"message": "boom"}})[0] is None


def test_the_tag_names_the_model_and_the_library():
    assert the_tag_of("google/gemma-4-31B-it", "sample") == "gemma-4-31b-it_sample"
    assert the_tag_of(MODEL, "full") == "deepseek-v4-flash-0731_full"


def test_cached_input_is_priced_at_the_cached_rate_and_output_at_its_own():
    input_rate, output_rate, cached_rate = RATES[MODEL]
    spend = dollars_of([{"prompt_tokens": 2_000_000, "completion_tokens": 1_000_000,
                         "prompt_tokens_details": {"cached_tokens": 1_000_000}}], MODEL)
    assert spend["dollars"] == pytest.approx(input_rate + cached_rate + output_rate, abs=1e-4)
    assert spend["cached_share_of_input"] == 0.5


def test_a_reply_with_no_cache_detail_counts_all_its_input_as_uncached():
    spend = dollars_of([{"prompt_tokens": 1_000_000, "completion_tokens": 0}], MODEL)
    assert spend["cached_tokens"] == 0 and spend["dollars"] == pytest.approx(RATES[MODEL][0], abs=1e-4)


def test_no_replies_cost_nothing_and_have_no_per_reply_figure():
    assert dollars_of([], MODEL)["dollars"] == 0 and dollars_of([], MODEL)["dollars_a_reply"] is None


def test_every_priced_model_has_a_cheaper_cached_input():
    for input_rate, _output, cached_rate in RATES.values():
        assert cached_rate <= input_rate


def test_the_sampled_library_keeps_the_weightiest_few_of_every_category():
    criteria = read(DATA_DIR / "general_rubrics_ai_agent.json")
    sampled = context.sampled_library(criteria, SAMPLED_PER_CATEGORY)
    assert {one["category"] for one in sampled} == {one["category"] for one in criteria}
    assert len(sampled) <= SAMPLED_PER_CATEGORY * len({one["category"] for one in criteria})
    first = next(iter({one["category"] for one in criteria}))
    heaviest = max(abs(one["weight"]) for one in criteria if one["category"] == first)
    assert max(abs(one["weight"]) for one in sampled if one["category"] == first) == heaviest


def test_a_category_smaller_than_the_sample_is_kept_whole():
    ones = [{"id": "A", "category": "x", "weight": 1}, {"id": "B", "category": "y", "weight": -9},
            {"id": "C", "category": "x", "weight": 5}]
    assert [one["id"] for one in context.sampled_library(ones, 5)] == ["A", "C", "B"]
    assert [one["id"] for one in context.sampled_library(ones, 1)] == ["C", "B"]


def test_the_sampled_system_half_is_much_shorter_and_says_it_is_a_sample():
    full, sample = the_system_prompt(FULL_LIBRARY)[0]["text"], the_system_prompt(SAMPLED_LIBRARY)[0]["text"]
    assert len(sample) < len(full) / 2
    assert "a sample of the library" in sample and "every criterion of the library" in full


def test_a_reasoning_effort_is_sent_only_when_one_is_asked_for():
    assert "reasoning_effort" not in chat_request(REQUEST, MODEL)["body"]
    assert chat_request(REQUEST, MODEL, "none")["body"]["reasoning_effort"] == "none"


def test_a_run_with_its_thinking_switched_off_is_stored_apart_from_one_with_it_on():
    assert the_tag_of(MODEL, "sample", "none") == "deepseek-v4-flash-0731_sample_think-none"
    assert the_tag_of(MODEL, "sample") == "deepseek-v4-flash-0731_sample"
