"""
Shared batch-job configuration. One place to change model/provider for every
stage (eventplan, event_timeline, and future stages) without touching the
pipeline code itself.

Default provider is OpenAI's Batch API (https://platform.openai.com/docs/guides/batch),
but `base_url` lets this point at any OpenAI-Chat-Completions-compatible
endpoint (Azure OpenAI, OpenRouter, a self-hosted vLLM/TGI gateway, etc.) --
the OpenAI Python SDK is a thin HTTP client, so pointing it elsewhere is just
a base_url + api_key swap, provided that endpoint also implements the
`/v1/files`, `/v1/batches`, and `/v1/chat/completions` surface the Batch API
needs. If your target provider only exposes synchronous chat completions
(no batch endpoint), don't use this pipeline's submit/collect flow --
call `jobs.common.openai_batch_client.build_chat_request(...)["body"]`
per-record through a normal synchronous client loop instead.
"""

import os
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Repo-root .env, regardless of the CWD a script is invoked from --
# src/jobs/common/config.py -> parents[3] == repo root. Loaded at import so the defaults
# below can read it; a real environment variable already set still wins.
_REPO_ROOT_ENV = Path(__file__).resolve().parents[3] / ".env"
load_dotenv(_REPO_ROOT_ENV)

DEFAULT_MODEL_ENV = "MODEL"
DEFAULT_BASE_URL_ENV = "BASE_URL"
FALLBACK_MODEL = "gpt-5.5"


def _from_env(name: str, fallback: Optional[str] = None) -> Optional[str]:
    """One setting read from the environment or the repo-root .env, falling back if unset."""
    value = (os.environ.get(name) or "").strip()
    return value or fallback


class BatchJobConfig(BaseModel):
    """Which model a batch stage runs against, and where.

    `model` and `base_url` come from the repo-root .env (`MODEL`, `BASE_URL`) so that
    switching provider or model is an edit to one untracked file rather than a code change.
    Either can still be overridden per call by passing it in.
    """

    model: str = Field(default_factory=lambda: _from_env(DEFAULT_MODEL_ENV, FALLBACK_MODEL))
    base_url: Optional[str] = Field(default_factory=lambda: _from_env(DEFAULT_BASE_URL_ENV))
    api_key_env: str = "API_KEY"  # matches this repo's .env / .env.example convention; openai_batch_client.get_client() loads .env automatically
    temperature: float = 0.9
    # 4000 was too tight for Inpatient/ICU/Emergency encounters (long daily_notes /
    # hospital_course_narrative + more extensive labs/meds) -- confirmed empirically via
    # smoke_test.py, where an Inpatient Ward note hit 4000/4000 completion tokens and the
    # response truncated mid-JSON (JSONDecodeError). Outpatient SOAP notes typically use
    # 1200-2000, so this leaves real headroom without materially changing per-request cost
    # for the common case.
    max_output_tokens: int = 8000
    completion_window: Literal["24h"] = "24h"
    endpoint: str = "/v1/chat/completions"
    # None disables JSON mode entirely (some third-party endpoints don't support it) --
    # generation then relies purely on the prompt's own JSON-formatting instructions,
    # with schema validation happening downstream in each stage's parse_batch_output.py.
    response_format: Optional[dict] = {"type": "json_object"}
    # Chat Completions `reasoning_effort` param for reasoning-capable models (o-series,
    # gpt-5.x). Both eventplan and event_timeline are multi-step clinical reasoning tasks
    # (plan a whole coherent history / write one note consistent with a full prior plan),
    # so default to at least "medium". Set to None if your base_url target doesn't accept
    # this parameter (it's then simply omitted from the request body).
    reasoning_effort: Optional[Literal["minimal", "low", "medium", "high"]] = "medium"
