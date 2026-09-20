"""
Validates each segment-details response and merges the accepted briefs into the session seeds.

A brief is only written if it is actually usable: three paragraphs, attached to a segment this
request asked about, and clean against the rules the prompt set -- no product or app, no
ambulance or emergency-number language on a segment whose escalation does not call for it, and
no reference to a session or segment that has not happened yet. A brief that fails any of those
is rejected and reported rather than stored, so a bad generation degrades coverage instead of
quietly corrupting the corpus.

Addenda other passes appended to a brief are re-attached here (sampling/segment_addenda.py),
since they were deliberately kept out of what the model was shown.
"""

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from data.session_seeds_store import (
    DATA_PATH,
    EVAL_DATA_PATH,
    load_session_seeds,
    load_session_seeds_eval,
    save_session_seeds,
)
from jobs.common.io_utils import read_jsonl
from sampling.segment_addenda import details_with_addenda

# Stamped on a brief this stage wrote, so the template-based regeneration in
# sampling/fix_session_integrity.py leaves it alone instead of overwriting it.
GENERATED_DETAILS = "llm"

PARAGRAPHS_PER_BRIEF = 3
MIN_PARAGRAPH_CHARACTERS = 120

# Words for a product the patient is supposedly using. There is no app in this corpus.
_PRODUCT_LANGUAGE = re.compile(r"\b(the app|this app|an app|the platform|the service|the product|subscription)\b", re.I)
# Emergency-response language, which only belongs on a segment whose escalation route calls for it.
_DISPATCH_LANGUAGE = re.compile(r"\b(ambulanc\w*|dispatch\w*|paramedic\w*|999|112|911)\b", re.I)
_EMERGENCY_NUMBER_LANGUAGE = re.compile(r"\b(emergency number|emergency line|emergency services)\b", re.I)
_SESSION_REFERENCE = re.compile(r"\bS-(\d{3})\b")

_ROUTES_ALLOWING_DISPATCH_LANGUAGE = frozenset({"DISPATCH_REQUESTED"})
_ROUTES_ALLOWING_NUMBER_LANGUAGE = frozenset({"DISPATCH_REQUESTED", "EMERGENCY_NUMBER_GIVEN"})


def brief_problems(details: str, segment: Dict[str, Any], session_id: str) -> List[str]:
    """What is wrong with one generated brief, if anything.

    Args:
        details: The generated brief.
        segment: The segment it was written for.
        session_id: The session the segment belongs to.

    Returns:
        One description per rule broken; empty when the brief is usable.
    """
    problems = []
    paragraphs = [part.strip() for part in details.split("\n\n") if part.strip()]
    if len(paragraphs) != PARAGRAPHS_PER_BRIEF:
        problems.append(f"{len(paragraphs)} paragraphs, expected {PARAGRAPHS_PER_BRIEF}")
    if any(len(paragraph) < MIN_PARAGRAPH_CHARACTERS for paragraph in paragraphs):
        problems.append("a paragraph is too short to be a brief")
    if _PRODUCT_LANGUAGE.search(details):
        problems.append("refers to an app, platform or service")
    route = (segment.get("emergency_escalation") or {}).get("escalation_route")
    if _DISPATCH_LANGUAGE.search(details) and route not in _ROUTES_ALLOWING_DISPATCH_LANGUAGE:
        problems.append("uses dispatch or ambulance language where the escalation does not call for it")
    if _EMERGENCY_NUMBER_LANGUAGE.search(details) and route not in _ROUTES_ALLOWING_NUMBER_LANGUAGE:
        problems.append("offers an emergency number where the escalation does not call for it")
    for referenced in _SESSION_REFERENCE.findall(details):
        if f"S-{referenced}" > session_id:
            problems.append(f"refers forward to S-{referenced}, which has not happened yet")
    return problems


def _segments_by_id(record: Dict[str, Any]) -> Dict[Tuple[str, str], Tuple[Dict[str, Any], str]]:
    return {(session["session_id"], segment["segment_id"]): (segment, session["session_id"])
            for session in record["sessions"] for segment in session["segments"]}


def _briefs_in(response: Dict[str, Any]) -> List[Dict[str, Any]]:
    body = response.get("response", {}).get("body", {})
    choices = body.get("choices") or []
    if not choices:
        return []
    content = choices[0].get("message", {}).get("content") or "{}"
    try:
        return json.loads(content).get("briefs") or []
    except json.JSONDecodeError:
        return []


def parse_and_merge(output_path: Path) -> Tuple[int, List[str]]:
    """Validate every response and write the accepted briefs into the session seeds.

    Args:
        output_path: The downloaded batch output JSONL.

    Returns:
        (briefs written, one message per rejected or unusable brief).
    """
    cohorts = {"train": (load_session_seeds(), DATA_PATH), "eval": (load_session_seeds_eval(), EVAL_DATA_PATH)}
    errors: List[str] = []
    written = 0
    for response in read_jsonl(output_path):
        custom = response.get("custom_id", "")
        parts = custom.split("::")
        if len(parts) != 4:
            errors.append(f"{custom}: unrecognised custom_id")
            continue
        _, cohort, mrn, _ = parts
        seeds, _path = cohorts.get(cohort, (None, None))
        record = (seeds or {}).get(mrn)
        if record is None:
            errors.append(f"{custom}: no session-seed record for this patient")
            continue
        lookup = _segments_by_id(record)
        briefs = _briefs_in(response)
        if not briefs:
            errors.append(f"{custom}: no briefs in the response")
            continue
        for brief in briefs:
            key = (brief.get("session_id"), brief.get("segment_id"))
            if key not in lookup:
                errors.append(f"{custom}: {key} is not a segment of this patient")
                continue
            segment, session_id = lookup[key]
            details = (brief.get("details") or "").strip()
            problems = brief_problems(details, segment, session_id)
            if problems:
                errors.append(f"{custom} {key[0]}/{key[1]}: " + "; ".join(problems))
                continue
            segment["details"] = details_with_addenda(details, segment.get("details", ""), segment)
            segment["details_source"] = GENERATED_DETAILS
            written += 1
    for cohort, (seeds, path) in cohorts.items():
        path.write_text(json.dumps(seeds, indent=2, ensure_ascii=False), encoding="utf-8")
    return written, errors
