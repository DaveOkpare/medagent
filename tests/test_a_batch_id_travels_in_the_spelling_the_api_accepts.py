"""The Message Batches API takes ids of letters, digits, `_` and `-` only; this repo's ids use `::`.

Covers `briefs.batches`: the two spellings are one-to-one, an id that could not survive is refused before a
request is sent, and a batch is started with the wire spelling while its results come back in the repo's own.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from briefs.batches import WHAT_THE_API_ACCEPTS, as_the_api_names_it, as_this_repo_names_it, every_result, start_batch

AN_ID = "segmentdetails::train::PT000001::S-001::SEG-01"


def test_the_wire_spelling_is_one_the_api_accepts():
    assert WHAT_THE_API_ACCEPTS.match(as_the_api_names_it(AN_ID))


def test_the_two_spellings_round_trip():
    assert as_this_repo_names_it(as_the_api_names_it(AN_ID)) == AN_ID


@pytest.mark.parametrize("identifier", [
    "segmentdetails::eval::EV000001::S-045::SEG-04",
    "segmentrubrics::eval::EV000001::S-045::SEG-04"])
def test_the_longest_ids_this_repo_writes_fit_in_sixty_four_characters(identifier):
    assert len(as_the_api_names_it(identifier)) <= 64


def test_an_id_that_already_holds_the_wire_separator_is_refused():
    with pytest.raises(ValueError, match="cannot be told apart"):
        as_the_api_names_it("segmentdetails::train::PT_1__x::S-001::SEG-01")


def test_an_id_with_a_character_the_api_refuses_is_refused_here():
    with pytest.raises(ValueError, match="would refuse"):
        as_the_api_names_it("segmentdetails::train::PT 1::S-001::SEG-01")


def test_an_id_too_long_for_the_api_is_refused_here():
    with pytest.raises(ValueError, match="would refuse"):
        as_the_api_names_it("x" * 65)


def test_a_batch_is_started_with_the_wire_spelling_and_the_callers_requests_are_left_alone():
    sent = {}
    client = SimpleNamespace(messages=SimpleNamespace(batches=SimpleNamespace(
        create=lambda requests: sent.update(requests=requests) or SimpleNamespace(id="msgbatch_1"))))
    requests = [{"custom_id": AN_ID, "params": {}}]
    assert start_batch(client, requests) == "msgbatch_1"
    assert sent["requests"][0]["custom_id"] == "segmentdetails__train__PT000001__S-001__SEG-01"
    assert requests[0]["custom_id"] == AN_ID


def test_results_come_back_in_this_repos_spelling():
    wire = as_the_api_names_it(AN_ID)
    client = SimpleNamespace(messages=SimpleNamespace(batches=SimpleNamespace(
        results=lambda batch_id: iter([SimpleNamespace(custom_id=wire, result="r")]))))
    (result,) = list(every_result(client, "msgbatch_1"))
    assert result.custom_id == AN_ID and result.result == "r"


def test_a_real_sdk_result_can_have_its_id_restored():
    from anthropic.types.messages import MessageBatchIndividualResponse

    wire = as_the_api_names_it(AN_ID)
    result = MessageBatchIndividualResponse.model_construct(custom_id=wire, result=None)
    client = SimpleNamespace(messages=SimpleNamespace(batches=SimpleNamespace(results=lambda batch_id: iter([result]))))
    assert next(every_result(client, "b")).custom_id == AN_ID and result.custom_id == wire
