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

from typing import Literal, Optional

from pydantic import BaseModel


class BatchJobConfig(BaseModel):
    model: str = "gpt-5.5"
    base_url: Optional[str] = None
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
