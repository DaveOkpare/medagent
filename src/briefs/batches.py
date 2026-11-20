"""Every call this pipeline makes to the Message Batches API.

Keeping them in one module is why the rest of the pipeline can be built, priced and tested with
no key and no network: everything else here makes dicts and reads strings.

Submit and collect are separate commands because a batch runs for up to 24 hours, so the batch
ids are written to the run directory as each one starts and a collect days later reads them back.
"""

import copy
import os
import re
import time
from typing import Any, Dict, Iterator, List

import anthropic
from dotenv import load_dotenv

# What `processing_status` reads once a batch has stopped running, whatever became of its requests.
A_BATCH_HAS_ENDED = "ended"
SECONDS_BETWEEN_POLLS = 60
A_KEY_IS_READ_FROM = "ANTHROPIC_API_KEY"
# The API takes a `custom_id` of letters, digits, `_` and `-`, at most 64 long, so the `::` this
# repo's ids join their parts with travels as `__`. No part of an id contains `__`, which is what
# keeps the two spellings one-to-one.
BETWEEN_THE_PARTS_HERE, BETWEEN_THE_PARTS_ON_THE_WIRE = "::", "__"
WHAT_THE_API_ACCEPTS = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def connect() -> anthropic.Anthropic:
    """A client for the account whose key the environment holds.

    Returns:
        The client.

    Raises:
        RuntimeError: If no key is set, so the failure names the missing variable rather than
            arriving later as an authentication error from the middle of a submit.
    """
    load_dotenv()
    if not os.environ.get(A_KEY_IS_READ_FROM):
        msg = (f"{A_KEY_IS_READ_FROM} is not set: put it in the environment or in the repo's "
               f".env before submitting a batch")
        raise RuntimeError(msg)
    return anthropic.Anthropic()


def as_the_api_names_it(identifier: str) -> str:
    """A `custom_id` in the spelling the API accepts.

    Args:
        identifier: An id as this repo writes it, such as `segmentdetails::train::PT000001::S-001::SEG-01`.

    Returns:
        The id with `::` spelled `__`.

    Raises:
        ValueError: If the id already holds `__`, which would make the two spellings ambiguous, or the
            spelling is one the API would still refuse.
    """
    if BETWEEN_THE_PARTS_ON_THE_WIRE in identifier:
        msg = f"the id {identifier!r} holds {BETWEEN_THE_PARTS_ON_THE_WIRE!r}, so it cannot be told apart on the wire"
        raise ValueError(msg)
    wire = identifier.replace(BETWEEN_THE_PARTS_HERE, BETWEEN_THE_PARTS_ON_THE_WIRE)
    if not WHAT_THE_API_ACCEPTS.match(wire):
        msg = f"the API would refuse the id {wire!r}: letters, digits, '_' and '-' only, 64 at most"
        raise ValueError(msg)
    return wire


def as_this_repo_names_it(wire: str) -> str:
    """The id this repo wrote, from the one the API returned."""
    return wire.replace(BETWEEN_THE_PARTS_ON_THE_WIRE, BETWEEN_THE_PARTS_HERE)


def start_batch(client: anthropic.Anthropic, requests: List[Dict[str, Any]]) -> str:
    """Start one batch.

    Args:
        client: The client.
        requests: The requests of this batch, each with this repo's own `custom_id`.

    Returns:
        The batch's id.
    """
    on_the_wire = [{**request, "custom_id": as_the_api_names_it(request["custom_id"])} for request in requests]
    return client.messages.batches.create(requests=on_the_wire).id


def the_batch(client: anthropic.Anthropic, batch_id: str) -> Any:
    """One batch as it stands now.

    Args:
        client: The client.
        batch_id: Which batch.

    Returns:
        The batch, carrying its `processing_status` and `request_counts`.
    """
    return client.messages.batches.retrieve(batch_id)


def wait_for_batch(client: anthropic.Anthropic, batch_id: str, label: str) -> Any:
    """Poll one batch until it stops running.

    Args:
        client: The client.
        batch_id: Which batch.
        label: What to call it while reporting progress.

    Returns:
        The batch, ended.
    """
    while True:
        batch = the_batch(client, batch_id)
        if batch.processing_status == A_BATCH_HAS_ENDED:
            return batch
        counted = batch.request_counts
        print(f"[{label}] {batch.processing_status}: {counted.succeeded} done, "
              f"{counted.processing} running, {counted.errored} errored")
        time.sleep(SECONDS_BETWEEN_POLLS)


def every_result(client: anthropic.Anthropic, batch_id: str) -> Iterator[Any]:
    """Every result of one ended batch.

    Results arrive in no particular order, so each one is read by its own `custom_id` and never
    by its position.

    Args:
        client: The client.
        batch_id: Which batch.

    Yields:
        One result per request, its `custom_id` back in this repo's spelling.
    """
    for result in client.messages.batches.results(batch_id):
        restored = copy.copy(result)
        restored.custom_id = as_this_repo_names_it(result.custom_id)
        yield restored
