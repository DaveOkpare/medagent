"""Doubleword's batch API, in the shape the rest of `jobs` expects of a batch provider.

Doubleword implements OpenAI's own `/v1/batches` contract, so the OpenAI SDK speaks to it unchanged
once it is pointed at `https://api.doubleword.ai/v1`. Two things it does differently are worth
having wrapped: answers are readable while the job is still running, which is what makes a job that
dies partway still worth collecting, and progress has to be counted off `request_counts` because
there is no single progress number.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

BASE_URL = "https://api.doubleword.ai/v1"
CHAT_ENDPOINT = "/v1/chat/completions"
UPLOAD_PURPOSE = "batch"
COMPLETION_WINDOW = "24h"
TERMINAL_STATES = ("completed", "failed", "cancelled", "expired")
API_KEY_ENV = "DOUBLEWORD_API_KEY"
PERCENT = 100.0


def client():
    """The OpenAI client, pointed at Doubleword and keyed from the environment.

    Returns:
        An `openai.OpenAI` instance.

    Raises:
        RuntimeError: If no API key is set.
    """
    from openai import OpenAI

    key = os.environ.get(API_KEY_ENV)
    if not key:
        msg = f"{API_KEY_ENV} is not set"
        raise RuntimeError(msg)
    return OpenAI(api_key=key, base_url=BASE_URL)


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
            line = {"custom_id": request["custom_id"], "method": "POST", "url": CHAT_ENDPOINT,
                    "body": {**body, "messages": request["messages"]}}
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
    with path.open("rb") as handle:
        uploaded = connection.files.create(file=handle, purpose=UPLOAD_PURPOSE)
    started = connection.batches.create(input_file_id=uploaded.id, endpoint=CHAT_ENDPOINT,
                                        completion_window=COMPLETION_WINDOW)
    return started.id


def _progress(counts: Any) -> float:
    """How far through a job is, as a percentage of the requests it holds."""
    total = getattr(counts, "total", 0) or 0
    done = (getattr(counts, "completed", 0) or 0) + (getattr(counts, "failed", 0) or 0)
    return round(PERCENT * done / total, 2) if total else 0.0


def status(job_id: str) -> Dict[str, Any]:
    """Where a batch job has got to.

    Args:
        job_id: The id `submit` returned.

    Returns:
        Its status, progress, output file and any error.
    """
    job = client().batches.retrieve(job_id)
    errors = getattr(job, "errors", None)
    return {"status": job.status, "progress": _progress(job.request_counts),
            "output_file_id": job.output_file_id, "error": errors.data if errors else None,
            "error_file_id": job.error_file_id, "finished": job.status in TERMINAL_STATES}


def download(job_id: str, path: Path) -> int:
    """Fetch a job's answers, including those of a job still running.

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
