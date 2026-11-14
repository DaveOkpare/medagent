"""Reasoning traces are stored beside the stage's own output, so the record it
writes holds only the generated data.

Sidecar shape: {custom_id: {"reasoning": ..., "reasoning_tokens": ...}}
"""

import json
from pathlib import Path

from batch import DATA_DIR

from data.corpus_files import read


def sidecar_path(stage_name: str) -> Path:
    return DATA_DIR / f"{stage_name}_reasoning.json"


def save_traces(output_path: Path, stage_name: str) -> int:
    """Add every trace in a batch output file to the stage's sidecar, and report how many."""
    traces = _read_traces(output_path)
    if not traces:
        return 0

    path = sidecar_path(stage_name)
    saved = read(path) if path.exists() else {}
    saved.update(traces)
    path.write_text(json.dumps(saved, indent=2, ensure_ascii=False), encoding="utf-8")
    return len(traces)


def _read_traces(output_path: Path) -> dict:
    traces = {}
    for line in output_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue

        record = json.loads(line)
        custom_id = record.get("custom_id")
        if not custom_id:
            continue

        message, usage = _message_and_usage(record)
        # Providers disagree on what the trace field is called.
        trace = message.get("reasoning_content") or message.get("reasoning") or ""
        tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        if trace or tokens is not None:
            traces[custom_id] = {"reasoning": trace, "reasoning_tokens": tokens}
    return traces


def _message_and_usage(record: dict) -> tuple[dict, dict]:
    body = (record.get("response") or {}).get("body") or {}
    choices = body.get("choices") or [{}]
    return choices[0].get("message") or {}, body.get("usage") or {}
