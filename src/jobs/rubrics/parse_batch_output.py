"""Validates each rubrics batch response against schema.rubrics.SessionRubricSet
and merges the result into data/session_seeds.json's matching session's
`rubrics` field."""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from pydantic import ValidationError

from data.session_seeds_store import load_session_seeds, save_session_seeds
from jobs.common.io_utils import read_jsonl
from schema.rubrics import SessionRubricSet


def parse_output_file(path: Path) -> Tuple[Dict[str, Dict[str, Any]], List[Tuple[str, str]]]:
    """Returns {"mrn_no::session_id": {"user_agent": [...], "ai_agent": [...]}}."""
    results: Dict[str, Dict[str, Any]] = {}
    errors: List[Tuple[str, str]] = []

    for line in read_jsonl(path):
        custom_id = line.get("custom_id", "")
        parts = custom_id.split("::")
        key = "::".join(parts[1:]) if len(parts) >= 3 else custom_id

        if line.get("error"):
            errors.append((key, str(line["error"])))
            continue

        try:
            content = line["response"]["body"]["choices"][0]["message"]["content"]
            validated = SessionRubricSet.model_validate(json.loads(content))
        except (ValidationError, ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            errors.append((key, f"{type(e).__name__}: {e}"))
            continue

        if len(parts) >= 3 and (validated.mrn_no != parts[1] or validated.session_id != parts[2]):
            errors.append((key, f"model's own mrn_no/session_id ({validated.mrn_no}/{validated.session_id}) "
                                 f"doesn't match the request it answered -- not merged"))
            continue

        results[key] = {
            "user_agent": [c.model_dump(mode="json") for c in validated.user_agent],
            "ai_agent": [c.model_dump(mode="json") for c in validated.ai_agent],
        }

    return results, errors


def parse_and_merge(path: Path) -> Tuple[int, List[Tuple[str, str]]]:
    results, errors = parse_output_file(path)
    session_seeds = load_session_seeds()
    merged = 0

    for mrn_no, record in session_seeds.items():
        for session in record["sessions"]:
            key = f"{mrn_no}::{session['session_id']}"
            rubrics = results.get(key)
            if rubrics is None:
                continue
            session["rubrics"] = rubrics
            merged += 1

    save_session_seeds(session_seeds)
    return merged, errors
