"""Together's batch API, in the shape the rest of `jobs` expects of a batch provider.

`openai_batch_client` speaks to an endpoint that implements OpenAI's own `/v1/batches` contract.
Together's batch API is close but not identical: the file is uploaded with `purpose="batch-api"`,
the create call nests the job under `job`, and the finished output is a stream rather than a body.
This wraps those differences so a stage can submit, poll and download without knowing them.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

CHAT_ENDPOINT = "/v1/chat/completions"
UPLOAD_PURPOSE = "batch-api"
TERMINAL_STATES = ("COMPLETED", "FAILED", "CANCELLED", "EXPIRED")
API_KEY_ENV = "TOGETHER_API_KEY"


def client():
    """The Together client, keyed from the environment.

    Returns:
        A `together.Together` instance.

    Raises:
        RuntimeError: If no API key is set.
    """
    import together

    key = os.environ.get(API_KEY_ENV)
    if not key:
        msg = f"{API_KEY_ENV} is not set"
        raise RuntimeError(msg)
    return together.Together(api_key=key)


def write_input(requests: Iterator[Dict[str, Any]], path: Path, body: Dict[str, Any]) -> int:
    """Write a batch input file, giving every request the same model settings.

    Args:
        requests: Dicts carrying `custom_id` and `messages`.
        path: Where to write the JSONL.
        body: Model settings merged into each request body (model, temperature, max_tokens).

    Returns:
        How many requests were written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with path.open("w", encoding="utf-8") as handle:
        for request in requests:
            line = {"custom_id": request["custom_id"], "body": {**body, "messages": request["messages"]}}
            handle.write(json.dumps(line, ensure_ascii=False) + "\n")
            written += 1
    return written


def submit(path: Path) -> str:
    """Upload a batch input file and start the job.

    Args:
        path: The JSONL written by `write_input`.

    Returns:
        The batch job id.
    """
    connection = client()
    uploaded = connection.files.upload(file=path, purpose=UPLOAD_PURPOSE, check=False)
    return connection.batches.create(endpoint=CHAT_ENDPOINT, input_file_id=uploaded.id).job.id


def status(job_id: str) -> Dict[str, Any]:
    """Where a batch job has got to.

    Args:
        job_id: The id `submit` returned.

    Returns:
        Its status, progress, output file and any error.
    """
    job = client().batches.retrieve(job_id)
    return {"status": job.status, "progress": job.progress, "output_file_id": job.output_file_id,
            "error": job.error, "error_file_id": job.error_file_id, "finished": job.status in TERMINAL_STATES}


def download(job_id: str, path: Path) -> int:
    """Fetch a finished job's answers.

    Args:
        job_id: The id `submit` returned.
        path: Where to write the answers.

    Returns:
        How many answer lines were written.

    Raises:
        RuntimeError: If the job has produced no output file yet.
    """
    reported = status(job_id)
    if not reported["output_file_id"]:
        msg = f"batch {job_id} has no output yet: {reported}"
        raise RuntimeError(msg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(client().files.content(reported["output_file_id"]).read())
    return sum(1 for _ in path.open(encoding="utf-8"))


def reply_text(answer: Dict[str, Any]) -> str:
    """The model's reply, out of whichever envelope the batch used.

    A reasoning model splits its output between `reasoning_content` and `content`; only the latter
    is the answer, so a reply that ran out of tokens while thinking reads as empty rather than as
    a truncated note.

    Args:
        answer: One parsed line of the output file.

    Returns:
        The reply text, empty when there is none.
    """
    for holder in (answer.get("response") or {}, answer):
        body = holder.get("body") if isinstance(holder.get("body"), dict) else holder
        choices = (body or {}).get("choices") or []
        if choices:
            return (choices[0].get("message") or {}).get("content") or ""
    return ""


def parsed_object(text: str) -> Optional[Dict[str, Any]]:
    """The JSON object in a reply, or `None` when there is not one.

    Args:
        text: The reply text.

    Returns:
        The decoded object, or `None`.
    """
    stripped = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    opening = stripped.find("{")
    if opening < 0:
        return None
    try:
        decoded = json.loads(stripped[opening: stripped.rfind("}") + 1])
    except json.JSONDecodeError:
        return None
    return decoded if isinstance(decoded, dict) else None
