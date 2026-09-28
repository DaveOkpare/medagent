"""Builds the JSONL request files a Together batch runs on.

Each stage's build_requests() produces OpenAI-shaped requests, so every one of
them is reshaped into the line format Together expects before being written to disk.
"""

import json
from pathlib import Path

from batch.stage import Stage
from jobs.common.config import BatchJobConfig
from jobs.common.doubleword_batch_client import CHAT_ENDPOINT

MODEL = "openai/gpt-oss-120b"
MAX_OUTPUT_TOKENS = 64000
# Together accepts input files up to 100 MB, but uploads that big time out on a slow link.
MAX_FILE_BYTES = 40 * 1024 * 1024


def build_request_lines(stage: Stage, response_format: dict, limit: int | None = None) -> list[dict]:
    """One line per unit of work the stage has not generated yet."""
    config = BatchJobConfig(
        model=MODEL,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        response_format=response_format,
        reasoning_effort="medium",  # also tells build_chat_request to omit temperature
    )
    return [_to_batch_line(request) for request in stage.build_requests(config)[:limit]]


def write_input_files(lines: list[dict], run_dir: Path) -> list[Path]:
    """Write the lines as one or more JSONL files, none of them over the size cap."""
    paths = []
    for index, group in enumerate(_split_by_size(lines)):
        path = run_dir / f"batch_input_{index:02d}.jsonl"
        path.write_text("\n".join(group) + "\n", encoding="utf-8")
        paths.append(path)
    return paths


def _to_batch_line(request: dict) -> dict:
    """One line as the batch API wants it: the route, and `max_tokens` for the token limit."""
    body = dict(request["body"])
    body["max_tokens"] = body.pop("max_completion_tokens")
    body["reasoning"] = {"enabled": True}
    return {"custom_id": request["custom_id"], "method": "POST", "url": CHAT_ENDPOINT, "body": body}


def _split_by_size(lines: list[dict]) -> list[list[str]]:
    groups: list[list[str]] = []
    group_bytes = 0
    for line in lines:
        text = json.dumps(line, ensure_ascii=False)
        line_bytes = len(text.encode("utf-8")) + 1  # +1 for the newline
        if not groups or group_bytes + line_bytes > MAX_FILE_BYTES:
            groups.append([])
            group_bytes = 0
        groups[-1].append(text)
        group_bytes += line_bytes
    return groups
