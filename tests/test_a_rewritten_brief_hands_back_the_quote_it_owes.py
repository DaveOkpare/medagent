"""A rewritten brief hands back the quote it owes, and the requests are built right."""

import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data.corpus_files import read
from briefs.batch_messages import (
    AS_A_BRIEF_IS_RETURNED,
    MAX_OUTPUT_TOKENS,
    MODEL,
    REQUESTS_TO_A_BATCH,
    ARequestAndWhatItOwes,
    as_requests_are_batched,
    the_system_prompt,
    what_a_run_would_cost,
)
from briefs.quoted_recap import (
    AS_THE_QUOTE_IS_HANDED_OVER,
    AS_THE_RULE_IS_GIVEN,
    every_recap_quoted_in,
    the_quote_a_rewrite_owes,
    what_the_quote_is_missing,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
SEEDS_FILES = {"main": "session_seeds.json", "eval": "session_seeds_eval.json"}
# What the corpus holds today, measured. 5,265 briefs quote the recap of the visit their segment
# cites; 1,500 more cite a visit with a recap available and quote nothing, which is why a rewrite
# owes the span its own brief quotes rather than a quote wherever a visit is cited.
BRIEFS_OWING_A_QUOTE = 5265
BRIEFS_OWING_NOTHING = 11407
# The three openers, which the rule has to offer and the detector has to read.
AS_A_BRIEF_OPENS_A_QUOTE = ("Back then:", "what actually happened then:", "Context:")
A_RECAP = "Seen in clinic with four weeks of itchy ring-shaped lesions. KOH positive."


def _read(filename: str) -> Any:
    """One corpus file."""
    return read(DATA_DIR / filename)


def _as_requests(how_many: int) -> List[Dict[str, Any]]:
    """That many requests, each carrying a prompt of a known length."""
    return [{"custom_id": f"segmentdetails::train::PT{at:06d}::S-001::SEG-01",
             "params": {"messages": [{"role": "user", "content": "x" * 400}]}}
            for at in range(how_many)]


def test_the_rule_offers_every_opener_the_detector_reads() -> None:
    for opener in AS_A_BRIEF_OPENS_A_QUOTE:
        assert opener in AS_THE_RULE_IS_GIVEN


def test_the_rule_and_the_block_that_hands_the_span_over_name_the_same_thing() -> None:
    """A rule naming a block the request does not carry is a rule about nothing."""
    heading = AS_THE_QUOTE_IS_HANDED_OVER.strip().splitlines()[0]
    assert heading in AS_THE_RULE_IS_GIVEN


@pytest.mark.parametrize("opener", AS_A_BRIEF_OPENS_A_QUOTE)
def test_a_quote_under_any_of_the_three_openers_is_read(opener: str) -> None:
    assert every_recap_quoted_in(f'TRANSITION: {opener} "{A_RECAP}" and now he is back.') == [
        A_RECAP]


def test_a_brief_quoting_nothing_quotes_nothing() -> None:
    assert every_recap_quoted_in("TRANSITION: he opens the chat himself.") == []


def test_a_brief_that_quotes_a_recap_owes_that_recap_back() -> None:
    assert the_quote_a_rewrite_owes(f'Back then: "{A_RECAP}" Now he is back.') == A_RECAP


@pytest.mark.parametrize("brief", ["", "TRANSITION: he opens the chat himself."])
def test_a_brief_that_quotes_nothing_owes_nothing(brief: str) -> None:
    assert the_quote_a_rewrite_owes(brief) is None


def test_a_brief_with_no_text_at_all_owes_nothing() -> None:
    """A segment may arrive with no brief, and a rewrite of nothing owes nothing."""
    assert the_quote_a_rewrite_owes(None) is None


def test_the_recap_is_owed_rather_than_a_shorter_phrase_quoted_beside_it() -> None:
    """161 briefs quote a phrase as well; losing the recap to one of them would be the fault."""
    brief = f'Back then: "{A_RECAP}" She now says Context: "dizzy" when asked.'
    assert the_quote_a_rewrite_owes(brief) == A_RECAP


def test_a_rewrite_that_carries_the_span_back_is_accepted() -> None:
    assert what_the_quote_is_missing(f'TRANSITION: Back then: "{A_RECAP}" Now he is back.',
                                     A_RECAP) == []


@pytest.mark.parametrize("opener", AS_A_BRIEF_OPENS_A_QUOTE)
def test_the_span_may_come_back_under_any_of_the_three_openers(opener: str) -> None:
    assert what_the_quote_is_missing(f'TRANSITION: {opener} "{A_RECAP}"', A_RECAP) == []


def test_a_rewrite_owing_nothing_is_accepted_whatever_it_quotes() -> None:
    """The 11,407 that quote nothing now are free prose, so the rule does not reach them."""
    assert what_the_quote_is_missing('Back then: "something else entirely"', None) == []
    assert what_the_quote_is_missing("no quote at all", None) == []


def test_a_rewrite_that_paraphrases_the_span_is_rejected() -> None:
    problems = what_the_quote_is_missing(
        "TRANSITION: he was seen a while back for some itchy rings.", A_RECAP)
    assert len(problems) == 1
    assert "carries no quote" in problems[0]


def test_a_rewrite_that_quotes_something_else_is_rejected() -> None:
    problems = what_the_quote_is_missing('Back then: "an admission for a quinsy next door"',
                                         A_RECAP)
    assert len(problems) == 1
    assert "other than the span it owes" in problems[0]


def test_a_span_trimmed_by_a_character_is_not_the_span() -> None:
    """A separate check compares the quote with the record by exact text, so near is not it."""
    assert what_the_quote_is_missing(f'Back then: "{A_RECAP[:-1]}"', A_RECAP) != []
    assert what_the_quote_is_missing(f'Back then: "{A_RECAP} "', A_RECAP) != []


def test_the_system_prompt_is_one_cached_block_carrying_the_rule() -> None:
    blocks = the_system_prompt()
    assert len(blocks) == 1
    assert blocks[0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert blocks[0]["text"].endswith(AS_THE_RULE_IS_GIVEN)


def test_the_reply_is_constrained_to_the_two_ids_and_a_field_a_paragraph() -> None:
    schema = AS_A_BRIEF_IS_RETURNED["schema"]
    wanted = ["assistant", "conversation", "outcome", "patient", "segment_id", "session_id", "setting", "tools", "transition"]
    assert sorted(schema["properties"]) == wanted
    assert sorted(schema["required"]) == wanted
    assert schema["additionalProperties"] is False


def test_the_model_is_named_in_full_with_no_date_suffix() -> None:
    assert MODEL == "claude-opus-5-5"


@pytest.mark.parametrize("how_many,chunks", [(0, 0), (1, 1), (REQUESTS_TO_A_BATCH, 1),
                                             (REQUESTS_TO_A_BATCH + 1, 2),
                                             (REQUESTS_TO_A_BATCH * 2, 2),
                                             (REQUESTS_TO_A_BATCH * 2 + 1, 3)])
def test_the_requests_chunk_at_the_boundary_and_nowhere_else(how_many: int, chunks: int) -> None:
    assert len(as_requests_are_batched(_as_requests(how_many))) == chunks


def test_chunking_keeps_every_request_once_and_in_order() -> None:
    requests = _as_requests(REQUESTS_TO_A_BATCH + 7)
    rejoined = [request for chunk in as_requests_are_batched(requests) for request in chunk]
    assert rejoined == requests


def test_no_chunk_is_empty() -> None:
    for chunk in as_requests_are_batched(_as_requests(REQUESTS_TO_A_BATCH + 1)):
        assert chunk


def test_a_run_of_nothing_costs_nothing() -> None:
    estimate = what_a_run_would_cost([])
    assert estimate["requests"] == 0
    assert estimate["batches"] == 0
    assert estimate["dollars_expected"] == 0.0


def test_the_estimate_rises_with_the_work_and_the_ceiling_is_the_higher_of_the_two() -> None:
    smaller = what_a_run_would_cost(_as_requests(10))
    larger = what_a_run_would_cost(_as_requests(100))
    assert larger["dollars_expected"] > smaller["dollars_expected"] > 0
    assert larger["dollars_at_the_ceiling"] > larger["dollars_expected"]


def test_the_expected_output_is_under_the_ceiling_it_is_allowed() -> None:
    estimate = what_a_run_would_cost(_as_requests(1))
    assert 0 < estimate["output_megatokens_expected"] < estimate[
        "output_megatokens_at_the_ceiling"]
    assert estimate["output_megatokens_at_the_ceiling"] == MAX_OUTPUT_TOKENS / 1_000_000


@pytest.mark.parametrize("cohort", sorted(SEEDS_FILES))
def test_every_corpus_brief_satisfies_the_rule_a_rewrite_is_held_to(cohort: str) -> None:
    """A brief handed back unchanged must pass, or the rule is not preservation."""
    failing = [(mrn, session["session_id"], segment["segment_id"])
               for mrn, held in _read(SEEDS_FILES[cohort]).items()
               for session in held["sessions"] for segment in session["segments"]
               if what_the_quote_is_missing(segment["details"],
                                            the_quote_a_rewrite_owes(segment["details"]))]
    assert failing == [], failing[:5]


def test_the_corpus_owes_as_many_quotes_as_the_contract_counts() -> None:
    owing = Counter()
    for seeds_file in SEEDS_FILES.values():
        for held in _read(seeds_file).values():
            for session in held["sessions"]:
                for segment in session["segments"]:
                    owing[the_quote_a_rewrite_owes(segment["details"]) is not None] += 1
    assert owing[True] == BRIEFS_OWING_A_QUOTE
    assert owing[False] == BRIEFS_OWING_NOTHING


def test_a_request_carries_the_span_it_owes_beside_it() -> None:
    asked = ARequestAndWhatItOwes(request={"custom_id": "x", "params": {}}, owes=A_RECAP)
    assert asked.owes == A_RECAP
    with pytest.raises(AttributeError):
        asked.owes = None


# ==========================================================================
# THE PILOT
# ==========================================================================

def test_a_pilot_is_ten_distinct_segments_of_both_cohorts() -> None:
    from briefs.batch_messages import PILOT_SEGMENTS, pilot_ids

    ids = pilot_ids()
    assert len(ids) == len(set(ids)) == PILOT_SEGMENTS
    assert {identifier.split("::")[1] for identifier in ids} == {"train", "eval"}


def test_a_pilot_can_be_smaller_than_the_kinds_it_would_cover() -> None:
    from briefs.batch_messages import pilot_ids

    assert len(pilot_ids(3)) == 3 and pilot_ids(0) == []


def test_only_the_chosen_segments_are_rendered() -> None:
    from briefs.batch_messages import every_request, pilot_ids

    ids = pilot_ids(2)
    assert {one.request["custom_id"] for one in every_request(set(ids))} == set(ids)
