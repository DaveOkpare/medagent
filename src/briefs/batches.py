"""Every call this pipeline makes to the Message Batches API.

Keeping them in one module is why the rest of the pipeline can be built, priced and tested with
no key and no network: everything else here makes dicts and reads strings.

Submit and collect are separate commands because a batch runs for up to 24 hours, so the batch
ids are written to the run directory as each one starts and a collect days later reads them back.
"""

import os
import time
from typing import Any, Iterator, List

import anthropic
from dotenv import load_dotenv

# What `processing_status` reads once a batch has stopped running, whatever became of its requests.
A_BATCH_HAS_ENDED = "ended"
SECONDS_BETWEEN_POLLS = 60
A_KEY_IS_READ_FROM = "ANTHROPIC_API_KEY"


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


def start_batch(client: anthropic.Anthropic, requests: List[Any]) -> str:
    """Start one batch.

    Args:
        client: The client.
        requests: The requests of this batch.

    Returns:
        The batch's id.
    """
    return client.messages.batches.create(requests=requests).id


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
        One result per request.
    """
    yield from client.messages.batches.results(batch_id)
