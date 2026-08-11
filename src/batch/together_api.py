"""Every call to the Together SDK lives here. Needs TOGETHER_API_KEY in the environment or .env."""

import time
from pathlib import Path

from dotenv import load_dotenv
from together import Together

ENDPOINT = "/v1/chat/completions"
FINISHED_STATUSES = {"COMPLETED", "FAILED", "EXPIRED", "CANCELLED"}
REQUEST_TIMEOUT_SECONDS = 600  # generous, so a slow upload cannot hit httpx's write timeout
UPLOAD_ATTEMPTS = 3
SECONDS_BETWEEN_POLLS = 30
REPO_ROOT_ENV = Path(__file__).resolve().parents[2] / ".env"


def connect() -> Together:
    load_dotenv(REPO_ROOT_ENV)  # a real environment variable still wins over the file
    return Together(timeout=REQUEST_TIMEOUT_SECONDS, max_retries=4)


def upload(client: Together, path: Path):
    """Upload one input file, retrying the transient network failures large files hit."""
    for attempt in range(1, UPLOAD_ATTEMPTS + 1):
        try:
            return client.files.upload(file=str(path), purpose="batch-api", check=False)
        except Exception as error:
            if attempt == UPLOAD_ATTEMPTS:
                raise
            print(f"   {path.name} upload failed ({type(error).__name__}), attempt {attempt} of {UPLOAD_ATTEMPTS}")
            time.sleep(5 * attempt)


def start_batch(client: Together, input_file_id: str) -> str:
    return client.batches.create(input_file_id=input_file_id, endpoint=ENDPOINT).job.id


def get_batch(client: Together, batch_id: str):
    return client.batches.retrieve(batch_id)


def wait_for_batch(client: Together, batch_id: str, label: str):
    """Poll until the batch stops running, whether it succeeded or not."""
    while True:
        batch = get_batch(client, batch_id)
        print(f"[{label}] {batch.status} {batch.progress or 0:.0f}%")
        if batch.status in FINISHED_STATUSES:
            return batch
        time.sleep(SECONDS_BETWEEN_POLLS)


def download(client: Together, file_id: str, path: Path) -> None:
    with client.files.with_streaming_response.content(id=file_id) as response, path.open("wb") as out:
        for chunk in response.iter_bytes():
            out.write(chunk)
