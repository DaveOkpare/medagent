"""Build the Message Batches requests that rewrite every segment's brief.

One request per segment, 16,672 of them, because the brief has to be specific enough that a
grader can write that segment's own rubrics from it alone, and because the `custom_id` then names
the segment an answer belongs to -- so merging a result back is a lookup rather than a
reconciliation. The id and the prompt are the ones `jobs/segment_details` already writes; what is
new here is the provider, the cached system prompt, the quoted-recap rule and the chunking.

The system half of the prompt is identical in all 16,672 requests and runs to some 1,600 tokens,
so it is sent as a cached block: above the minimum cacheable prefix, and read back at a tenth of
the price on every request after the first.

Requests are chunked rather than sent as one batch. A batch takes up to 100,000 requests and
256 MB, and the whole cohort is about 170 MB of prompt -- close enough to the cap that one
oversized request would reject the lot, and a single batch would also mean a single thing to lose.

This module builds dicts and never imports the SDK, so the requests can be written out and read
without a key or a network.
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Collection, Dict, Iterator, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from briefs import DATA_DIR
from data.corpus_files import read
from briefs.quoted_recap import (AS_THE_QUOTE_IS_HANDED_OVER, AS_THE_RULE_IS_GIVEN,
                                 the_quote_a_rewrite_owes)
from data.segment_details import as_a_details_id, every_brief_of
from jobs.common.prompt_utils import split_system_user
from jobs.segment_details.build_batch_input import COHORTS, custom_id, parse_custom_id, segment_prompts
from jobs.segment_details.parse_batch_output import PARAGRAPH_LABELS
from prompts.prompts import SEGMENT_DETAILS_PROMPT

# A batch runs for minutes to hours, so the default five-minute lifetime would let the cached system prompt
# lapse between requests; the one-hour lifetime keeps it warm for the whole run.
A_BATCH_CACHE = {"type": "ephemeral", "ttl": "1h"}
MODEL = "claude-opus-5-5"
# A brief is a writing task against a packet of facts, not a problem to reason over at length.
AN_EFFORT = "medium"
# Six fields of 550 to 880 words come to roughly 1,500 tokens; the rest is headroom for the thinking
# that counts against the same ceiling.
MAX_OUTPUT_TOKENS = 8000
# Well under the API's 100,000 requests and 256 MB, so one oversized request cannot reject a whole
# cohort's work and no single failure loses more than a chunk.
REQUESTS_TO_A_BATCH = 2000
# What the reply holds: a field per paragraph of the brief, joined into the stored brief by
# `brief_from_fields`. `session_id` and `segment_id` come back so a reply that answers for another
# segment is caught rather than written onto the wrong one.
_BRIEF_FIELDS = tuple(label.lower() for label in PARAGRAPH_LABELS)
AS_A_BRIEF_IS_RETURNED: Dict[str, Any] = {
    "type": "json_schema",
    "schema": {"type": "object",
               "properties": {name: {"type": "string"} for name in ("session_id", "segment_id", *_BRIEF_FIELDS)},
               "required": ["session_id", "segment_id", *_BRIEF_FIELDS],
               "additionalProperties": False}}
# Batch requests are billed at half the standard rate. Claude Opus 5.5 is $4 and $20 per million
# tokens, so a batch pays $2 and $10.
DOLLARS_PER_MILLION_INPUT_TOKENS = 2.0
DOLLARS_PER_MILLION_OUTPUT_TOKENS = 10.0
# Characters to a token, near enough for an estimate printed before anything is spent.
CHARACTERS_TO_A_TOKEN = 4
A_MILLION = 1_000_000
# What one brief is expected to cost in output: six fields of 550 to 880 words is
# around fifteen hundred tokens, and thinking at medium effort is billed as output alongside it. The
# ceiling is reported next to it, because the two differ by more than threefold and a run priced
# only at the ceiling reads as unaffordable when it is not.
EXPECTED_OUTPUT_TOKENS_A_BRIEF = 2500
# How many segments a pilot covers: one of each kind of segment, not a sample to measure a rate from.
PILOT_SEGMENTS = 10


def the_system_prompt() -> List[Dict[str, Any]]:
    """The brief prompt's system half, as one cached block.

    Returns:
        The single system block, carrying the quoted-recap rule this pipeline adds and the cache
        breakpoint that makes it a tenth of the price from the second request on.
    """
    system, _user_template = split_system_user(SEGMENT_DETAILS_PROMPT)
    return [{"type": "text", "text": system + AS_THE_RULE_IS_GIVEN,
             "cache_control": A_BATCH_CACHE}]


@dataclass(frozen=True)
class ARequestAndWhatItOwes:
    """One request, and the span the brief it replaces quotes.

    The two travel together because the span is read off the brief being replaced, which is only
    the brief being replaced until `apply` runs. Written out at build time, it is what `collect`
    holds a reply to however long the batch takes and however often it is collected.
    """

    request: Dict[str, Any]
    owes: Optional[str]


def pilot_ids(how_many: int = PILOT_SEGMENTS) -> List[str]:
    """Custom ids of a small pilot that covers the kinds of segment a full run will meet.

    The first segment, in corpus order, of each kind in turn -- an emergency, a stand-in speaker, a scripted
    booking, one from the held-out cohort, then one of each discussion type -- skipping any already chosen.

    Args:
        how_many: How many segments to choose.

    Returns:
        At most `how_many` custom ids, in the order the kinds are listed.
    """
    first_of: Dict[str, str] = {}
    for cohort, _patients_file, _emr_file, seeds_file in COHORTS:
        for mrn, record in read(DATA_DIR / seeds_file).items():
            for session in record["sessions"]:
                for segment in session["segments"]:
                    identifier = custom_id(cohort, mrn, session["session_id"], segment["segment_id"])
                    kinds = [f"type: {segment['discussion_type']}", f"cohort: {cohort}"]
                    kinds += [name for name, present in (("emergency", segment.get("emergency_escalation")),
                                                         ("speaker", segment.get("speaker")),
                                                         ("booking", segment.get("appointment_booking"))) if present]
                    for kind in kinds:
                        first_of.setdefault(kind, identifier)
    chosen: List[str] = []
    wanted = ["emergency", "speaker", "booking", "cohort: eval"]
    wanted += sorted(kind for kind in first_of if kind.startswith("type: "))
    for kind in wanted:
        identifier = first_of.get(kind)
        if identifier is not None and identifier not in chosen:
            chosen.append(identifier)
    return chosen[:how_many]


def every_brief_by_cohort() -> Dict[str, Dict[str, str]]:
    """Every brief the corpus holds now, by cohort and then by the address of its segment.

    The cohorts are kept apart rather than pooled, because a record number alone does not say
    which cohort it belongs to.

    Returns:
        The briefs, under the cohort names the brief stage uses.
    """
    return {cohort: every_brief_of(
                read(DATA_DIR / seeds_file))
            for cohort, _patients_file, _emr_file, seeds_file in COHORTS}


def every_request(only: Optional[Collection[str]] = None) -> Iterator[ARequestAndWhatItOwes]:
    """One batch request per segment, across both cohorts.

    Yielded rather than returned so a smoke run of a handful of requests renders a handful of
    prompts instead of all 16,672 and then discards them.

    Args:
        only: Custom ids to build requests for; every segment when `None`.

    Yields:
        Each request -- a `custom_id` and the `params` of a non-streaming message -- beside the
        span its reply has to hand back, which is `None` for the 11,407 segments that owe none.
    """
    _system, user_template = split_system_user(SEGMENT_DETAILS_PROMPT)
    system = the_system_prompt()
    briefs = every_brief_by_cohort()
    for cohort, patients_file, emr_file, seeds_file in COHORTS:
        for identifier, written in segment_prompts(cohort, patients_file, emr_file, seeds_file,
                                                   user_template, only):
            _cohort, mrn, session_id, segment_id = parse_custom_id(identifier)
            owed = the_quote_a_rewrite_owes(
                briefs[cohort].get(as_a_details_id(mrn, session_id, segment_id), ""))
            if owed:
                written += AS_THE_QUOTE_IS_HANDED_OVER.format(quote=owed)
            yield ARequestAndWhatItOwes(
                request={"custom_id": identifier,
                         "params": {"model": MODEL,
                                    "max_tokens": MAX_OUTPUT_TOKENS,
                                    "system": system,
                                    "output_config": {"effort": AN_EFFORT,
                                                      "format": AS_A_BRIEF_IS_RETURNED},
                                    "messages": [{"role": "user", "content": written}]}},
                owes=owed)


def as_requests_are_batched(requests: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """The requests split into batches no bigger than the API takes comfortably.

    Args:
        requests: Every request.

    Returns:
        The requests in order, in chunks of at most `REQUESTS_TO_A_BATCH`. An empty list of
        requests gives no chunks rather than one empty chunk.
    """
    return [requests[at:at + REQUESTS_TO_A_BATCH]
            for at in range(0, len(requests), REQUESTS_TO_A_BATCH)]


def what_a_run_would_cost(requests: List[Dict[str, Any]]) -> Dict[str, float]:
    """What one run of the brief requests would cost, near enough to decide on.

    Args:
        requests: The requests.

    Returns:
        The estimate `price_requests` gives, for the brief's system prompt and output budget.
    """
    system_characters = sum(len(block["text"]) for block in the_system_prompt())
    return price_requests(requests, system_characters, EXPECTED_OUTPUT_TOKENS_A_BRIEF, MAX_OUTPUT_TOKENS)


def price_requests(requests: List[Dict[str, Any]], system_characters: int, expected_output_tokens: int,
                   max_output_tokens: int) -> Dict[str, float]:
    """What a run of batch requests would cost, near enough to decide on.

    The system prompt is counted once per batch rather than once per request, because every
    request after the first of a batch reads it from the cache.

    Args:
        requests: The requests.
        system_characters: The length of the cached system prompt.
        expected_output_tokens: What one reply is expected to cost in output, thinking included.
        max_output_tokens: The output ceiling of one request.

    Returns:
        The estimate, in requests, batches, millions of tokens each way, and dollars both as
        expected and at the output ceiling.
    """
    prompt_characters = sum(len(request["params"]["messages"][0]["content"]) for request in requests)
    how_many_batches = len(as_requests_are_batched(requests))
    input_megatokens = (prompt_characters + system_characters * how_many_batches) / (
        CHARACTERS_TO_A_TOKEN * A_MILLION)
    dollars_in = input_megatokens * DOLLARS_PER_MILLION_INPUT_TOKENS
    expected_out = len(requests) * expected_output_tokens / A_MILLION
    ceiling_out = len(requests) * max_output_tokens / A_MILLION
    # Three places, not two: a smoke run of a handful of requests is thousandths of a megatoken,
    # and rounding those to a hundredth prints a run that would cost something as costing nothing.
    return {"requests": len(requests),
            "batches": how_many_batches,
            "input_megatokens": round(input_megatokens, 3),
            "output_megatokens_expected": round(expected_out, 3),
            "output_megatokens_at_the_ceiling": round(ceiling_out, 3),
            "dollars_expected": round(
                dollars_in + expected_out * DOLLARS_PER_MILLION_OUTPUT_TOKENS, 2),
            "dollars_at_the_ceiling": round(
                dollars_in + ceiling_out * DOLLARS_PER_MILLION_OUTPUT_TOKENS, 2)}
