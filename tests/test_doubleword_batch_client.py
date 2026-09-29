"""The batch provider: the line shape it writes, how far a job has got, and reading a reply back."""

import json
from dataclasses import dataclass

import pytest

from jobs.common.doubleword_batch_client import (
    CHAT_ENDPOINT,
    _progress,
    parsed_object,
    reply_text,
    write_input,
)

BODY = {"model": "openai/gpt-oss-120b", "temperature": 0.85, "max_tokens": 4000}


@dataclass
class Counts:
    """`request_counts` as the API reports it."""

    total: int
    completed: int
    failed: int


# ---- the input file ------------------------------------------------------------------------------


def test_every_line_carries_the_route_and_the_model_settings(tmp_path):
    path = tmp_path / "in.jsonl"
    written = write_input(iter([{"custom_id": "a", "messages": [{"role": "user", "content": "hello"}]}]), path, BODY)
    line = json.loads(path.read_text(encoding="utf-8"))
    assert written == 1
    assert line["method"] == "POST" and line["url"] == CHAT_ENDPOINT
    assert line["body"]["model"] == BODY["model"] and line["body"]["messages"][0]["content"] == "hello"


def test_an_empty_run_writes_an_empty_file(tmp_path):
    path = tmp_path / "nested" / "in.jsonl"
    assert write_input(iter([]), path, BODY) == 0
    assert path.read_text(encoding="utf-8") == ""


def test_typographic_characters_survive_the_round_trip(tmp_path):
    path = tmp_path / "in.jsonl"
    write_input(iter([{"custom_id": "a", "messages": [{"role": "user", "content": "co‑trimoxazole"}]}]), path, BODY)
    assert "co‑trimoxazole" in json.loads(path.read_text(encoding="utf-8"))["body"]["messages"][0]["content"]


# ---- how far a job has got -----------------------------------------------------------------------


def test_progress_counts_failures_as_settled():
    assert _progress(Counts(total=200, completed=150, failed=50)) == 100.0


def test_progress_of_a_job_that_has_not_started_is_zero():
    assert _progress(Counts(total=200, completed=0, failed=0)) == 0.0


def test_a_job_holding_no_requests_does_not_divide_by_zero():
    assert _progress(Counts(total=0, completed=0, failed=0)) == 0.0


# ---- reading the reply ---------------------------------------------------------------------------


def test_the_reply_is_read_out_of_the_batch_envelope():
    answer = {"custom_id": "x", "response": {"body": {"choices": [{"message": {"content": '{"a": 1}'}}]}}}
    assert reply_text(answer) == '{"a": 1}'


def test_a_reply_that_is_all_thinking_and_no_answer_reads_as_empty():
    answer = {"response": {"body": {"choices": [{"message": {"reasoning_content": "thinking..."}}]}}}
    assert reply_text(answer) == ""


def test_an_answer_with_no_choices_reads_as_empty():
    assert reply_text({"response": {"body": {"choices": []}}}) == ""


@pytest.mark.parametrize("text", [
    '{"a": 1}',
    '```json\n{"a": 1}\n```',
    'Here is the note:\n{"a": 1}\nHope that helps.',
])
def test_json_is_found_however_it_is_wrapped(text):
    assert parsed_object(text) == {"a": 1}


@pytest.mark.parametrize("text", ["", "no braces here", "{not json at all"])
def test_a_reply_without_usable_json_is_none(text):
    assert parsed_object(text) is None


def test_a_reply_that_is_a_bare_list_is_not_an_object():
    assert parsed_object("[1, 2, 3]") is None


# ---- salvaging a reply that will not decode --------------------------------------------------------


def test_a_measurement_written_outside_its_quotes_is_still_read():
    """`29.3 pg` is the value the model reported; only the quoting is wrong."""
    reply = '{"metrics": [{"name": "MCH", "observed_value": 29.3 pg, "is_abnormal": false}]}'
    assert parsed_object(reply)["metrics"][0]["observed_value"] == "29.3 pg"


def test_a_reply_that_already_decodes_is_not_touched():
    assert parsed_object('{"observed_value": "29.3 pg", "count": 5, "ratio": 1.5}') == {
        "observed_value": "29.3 pg", "count": 5, "ratio": 1.5}


def test_a_plain_number_is_left_as_a_number():
    assert parsed_object('{"day": 3}')["day"] == 3


def test_a_reply_broken_some_other_way_is_still_none():
    assert parsed_object('{"metrics": [{"name": "MCH",,}]}') is None
