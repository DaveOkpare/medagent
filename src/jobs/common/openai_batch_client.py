"""
Thin wrapper around the OpenAI Python SDK's Batch API. Deliberately dumb --
no retry/backoff cleverness, no hidden state beyond what each stage's
run.py writes to disk (batch_state.json) -- so a submitted batch can be
collected hours or days later from a completely fresh process, which is the
whole point of using the async Batch API instead of a synchronous loop.

Batch API lifecycle used here:
  1. files.create(purpose="batch")  -- upload the JSONL request file
  2. batches.create(...)            -- kick off the batch, get a batch_id back
  3. batches.retrieve(batch_id)     -- poll status (validating/in_progress/
     finalizing/completed/failed/expired/cancelled) any time later
  4. files.content(output_file_id)  -- download the JSONL of successful results
  5. files.content(error_file_id)   -- download the JSONL of per-request errors, if any
"""

import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from openai import OpenAI

from .config import BatchJobConfig

TERMINAL_STATUSES = {"completed", "failed", "expired", "cancelled"}

# Repo-root .env, regardless of the CWD a script is invoked from --
# src/jobs/common/openai_batch_client.py -> parents[3] == repo root.
_REPO_ROOT_ENV = Path(__file__).resolve().parents[3] / ".env"


def get_client(config: BatchJobConfig) -> OpenAI:
    # Idempotent and safe to call repeatedly; override=False (the default) means
    # a real environment variable already set takes precedence over .env's value.
    load_dotenv(_REPO_ROOT_ENV)

    api_key = os.environ.get(config.api_key_env)
    if not api_key:
        raise RuntimeError(
            f"Set {config.api_key_env} in your environment or in {_REPO_ROOT_ENV} before submitting a "
            f"batch job (or point BatchJobConfig.api_key_env at whichever variable holds your provider's key)."
        )
    kwargs: Dict[str, Any] = {"api_key": api_key}
    if config.base_url:
        kwargs["base_url"] = config.base_url
    return OpenAI(**kwargs)


def build_chat_request(custom_id: str, system_prompt: str, user_prompt: str, config: BatchJobConfig) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "model": config.model,
        # Reasoning-class models (o-series, gpt-5.x) reject the legacy `max_tokens` param --
        # `max_completion_tokens` is the current Chat Completions name for both reasoning and
        # non-reasoning models, so use it unconditionally rather than branching on model name.
        "max_completion_tokens": config.max_output_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    # Reasoning-class models only accept the default temperature (1) -- the API rejects any
    # other explicit value outright, so omit the param entirely rather than sending a value
    # the model can't honor. config.reasoning_effort being set is the same "this is a
    # reasoning-class model" signal already used to attach reasoning_effort below.
    if not config.reasoning_effort:
        body["temperature"] = config.temperature
    if config.response_format:
        body["response_format"] = config.response_format
    if config.reasoning_effort:
        body["reasoning_effort"] = config.reasoning_effort
    return {"custom_id": custom_id, "method": "POST", "url": config.endpoint, "body": body}


def submit_batch(client: OpenAI, input_path: Path, config: BatchJobConfig, metadata: Optional[Dict[str, str]] = None) -> str:
    with open(input_path, "rb") as f:
        uploaded = client.files.create(file=f, purpose="batch")
    batch = client.batches.create(
        input_file_id=uploaded.id,
        endpoint=config.endpoint,
        completion_window=config.completion_window,
        metadata=metadata or {},
    )
    return batch.id


def poll_batch(client: OpenAI, batch_id: str, poll_interval_seconds: int = 30, timeout_seconds: Optional[int] = None):
    start = time.time()
    while True:
        batch = client.batches.retrieve(batch_id)
        if batch.status in TERMINAL_STATUSES:
            return batch
        if timeout_seconds and (time.time() - start) > timeout_seconds:
            raise TimeoutError(f"Batch {batch_id} still '{batch.status}' after {timeout_seconds}s -- try collecting again later instead of raising the timeout.")
        time.sleep(poll_interval_seconds)


def download_batch_output(client: OpenAI, batch, output_path: Path) -> Optional[Path]:
    if not getattr(batch, "output_file_id", None):
        return None
    content = client.files.content(batch.output_file_id)
    content.write_to_file(str(output_path))
    return output_path


def download_batch_errors(client: OpenAI, batch, error_path: Path) -> Optional[Path]:
    if not getattr(batch, "error_file_id", None):
        return None
    content = client.files.content(batch.error_file_id)
    content.write_to_file(str(error_path))
    return error_path
