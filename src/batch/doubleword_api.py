"""Every call to the Doubleword inference API lives here.

Doubleword implements OpenAI's own `/v1/batches` contract, so the OpenAI SDK reaches it unchanged
once it is pointed at the right base URL. Needs `DOUBLEWORD_API_KEY` in the environment or `.env`.
"""

import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from jobs.common.doubleword_batch_client import BASE_URL, CHAT_ENDPOINT, TERMINAL_STATES, UPLOAD_PURPOSE

COMPLETION_WINDOW = "24h"
COMPLETED = "completed"
REQUEST_TIMEOUT_SECONDS = 600  # generous, so a slow upload cannot hit httpx's write timeout
UPLOAD_ATTEMPTS = 3
SECONDS_BETWEEN_POLLS = 30
PERCENT = 100.0
REPO_ROOT_ENV = Path(__file__).resolve().parents[2] / ".env"


def connect() -> OpenAI:
    """A client for the inference API, keyed from the environment or the repo-root `.env`."""
    load_dotenv(REPO_ROOT_ENV)  # a real environment variable still wins over the file
    return OpenAI(base_url=BASE_URL, timeout=REQUEST_TIMEOUT_SECONDS, max_retries=4)


def upload(client: OpenAI, path: Path) -> Any:
    """Upload one input file, retrying the transient network failures large files hit.

    Args:
        client: The client `connect` returned.
        path: The JSONL to upload.

    Returns:
        The uploaded file, whose `id` starts the batch.
    """
    for attempt in range(1, UPLOAD_ATTEMPTS + 1):
        try:
            with path.open("rb") as handle:
                return client.files.create(file=handle, purpose=UPLOAD_PURPOSE)
        except Exception as error:
            if attempt == UPLOAD_ATTEMPTS:
                raise
            print(f"   {path.name} upload failed ({type(error).__name__}), attempt {attempt} of {UPLOAD_ATTEMPTS}")
            time.sleep(5 * attempt)


def start_batch(client: OpenAI, input_file_id: str) -> str:
    """Start a batch over an uploaded input file, returning its id."""
    return client.batches.create(input_file_id=input_file_id, endpoint=CHAT_ENDPOINT,
                                 completion_window=COMPLETION_WINDOW).id


def get_batch(client: OpenAI, batch_id: str) -> Any:
    """The batch as the API currently reports it."""
    return client.batches.retrieve(batch_id)


def percent_done(batch: Any) -> float:
    """How far through a batch is, since the API reports counts rather than a percentage."""
    counts = getattr(batch, "request_counts", None)
    total = getattr(counts, "total", 0) or 0
    settled = (getattr(counts, "completed", 0) or 0) + (getattr(counts, "failed", 0) or 0)
    return PERCENT * settled / total if total else 0.0


def wait_for_batch(client: OpenAI, batch_id: str, label: str) -> Any:
    """Poll until the batch stops running, whether it succeeded or not.

    Args:
        client: The client `connect` returned.
        batch_id: The id `start_batch` returned.
        label: What to call this batch in the progress lines.

    Returns:
        The finished batch.
    """
    while True:
        batch = get_batch(client, batch_id)
        print(f"[{label}] {batch.status} {percent_done(batch):.0f}%")
        if batch.status in TERMINAL_STATES:
            return batch
        time.sleep(SECONDS_BETWEEN_POLLS)


def download(client: OpenAI, file_id: str, path: Path) -> None:
    """Stream one file of answers to disk."""
    with client.files.with_streaming_response.content(file_id) as response, path.open("wb") as out:
        for chunk in response.iter_bytes():
            out.write(chunk)
