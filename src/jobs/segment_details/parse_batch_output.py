"""
Validates each segment-details response and writes the accepted brief onto its own segment.

The custom_id names the cohort, patient, session and segment, so merging is a direct lookup
rather than a reconciliation, and a response that names a segment the request did not ask
about is rejected outright.

The model returns the brief as seven JSON fields (`setting` ... `tools`); `brief_from_fields` joins them into
the labelled paragraphs the corpus stores as a segment's `details`, so nothing downstream changes.

A brief is only stored if it is usable: all seven paragraphs present and in order, and clean against the rules the prompt set -- no product or app, no
ambulance or emergency-number language on a segment whose escalation does not call for it,
no patient who calls the assistant a doctor, and no reference forward to a session or segment that has not happened yet. Anything that
fails is reported rather than written, so a bad generation costs coverage instead of quietly
corrupting the corpus.

Addenda other passes appended to a brief are re-attached here (sampling/segment_addenda.py),
since they were deliberately kept out of what the model was shown.
"""

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from data.session_seeds_store import DATA_PATH, EVAL_DATA_PATH, load_session_seeds, load_session_seeds_eval
from jobs.common.io_utils import read_jsonl
from jobs.segment_details.build_batch_input import parse_custom_id
from sampling.segment_addenda import details_with_addenda
from data.corpus_files import write

# Stamped on a brief this stage wrote, so the template-based regeneration in
# sampling/fix_session_integrity.py leaves it alone instead of overwriting it.
GENERATED_DETAILS = "llm"

# The word range the prompt gives each field, which is the one place these numbers live: the prompt's
# own wording is checked against it in tests. The ranges are a soft guard for the model: a paragraph outside
# one is reported by `brief_warnings` and still stored.
WORDS_PER_FIELD = {"SETTING": (50, 90), "TRANSITION": (50, 90), "CONVERSATION": (100, 160), "OUTCOME": (40, 80),
                   "PATIENT": (140, 200), "ASSISTANT": (100, 160), "TOOLS": (100, 180)}
PARAGRAPH_LABELS = tuple(WORDS_PER_FIELD)
# A count a little outside its range is a rounding of the model's, not padding or thinness.
WORD_COUNT_LEEWAY = 0.15

# Words for a product the patient is supposedly using. There is no app in this corpus.
_PRODUCT_LANGUAGE = re.compile(r"\b(the app|this app|an app|the platform|the service|the product|subscription)\b", re.I)
# Emergency-response language, which only belongs where the escalation route calls for it.
_DISPATCH_LANGUAGE = re.compile(r"\b(ambulanc\w*|dispatch\w*|paramedic\w*)\b", re.I)
_EMERGENCY_NUMBER_LANGUAGE = re.compile(r"\b(emergency number|emergency line|emergency services)\b", re.I)
# The patient is typing to an AI health assistant and never takes it for a clinician. A named doctor from
# the record ("Dr Okafor saw him in March") is fine; it is the assistant being addressed that is not.
_ASSISTANT_CALLED_A_DOCTOR = re.compile(
    r"\b(?:calls?|called|calling|addresses|addressed|addressing|refers? to|referred to|takes|thinks of|"
    r"greets?|greeted)\s+(?:it|the assistant|the AI|the chat)\s+(?:as\s+|a\s+|an\s+)*[\"“'‘]?(?:doctor|dr)\b", re.I)
_SESSION_REFERENCE = re.compile(r"\bS-(\d{3})\b")
_SEGMENT_REFERENCE = re.compile(r"\bSEG-(\d{2})\b")

# A patient given the number is one who declined a dispatch, so both routes speak of an ambulance and of the number.
_ROUTES_ALLOWING_EMERGENCY_LANGUAGE = frozenset({"DISPATCH_REQUESTED", "EMERGENCY_NUMBER_GIVEN"})


def brief_from_fields(reply: Mapping[str, Any]) -> Tuple[str, List[str]]:
    """Join a reply's six fields into the labelled brief the corpus stores.

    Args:
        reply: The model's JSON object, with a field per paragraph (`setting`, `transition`, ...).

    Returns:
        The brief, and the labels of the fields that were absent or blank. A field's own line breaks are
        collapsed, so each paragraph stays one block.
    """
    paragraphs, missing = [], []
    for label in PARAGRAPH_LABELS:
        text = " ".join(str(reply.get(label.lower()) or "").split())
        if text:
            paragraphs.append(f"{label}: {text}")
        else:
            missing.append(label)
    return "\n\n".join(paragraphs), missing


def brief_warnings(details: str) -> List[str]:
    """The paragraphs of a brief that fall outside their word range, allowing for the leeway.

    A soft guard: the prompt asks for the ranges and a brief that misses one is stored all the same.

    Args:
        details: A generated brief.

    Returns:
        One note per paragraph that is thin or padded; empty when every paragraph is in range.
    """
    notes = []
    for label, body in paragraphs_in(details).items():
        least, most = WORDS_PER_FIELD[label]
        words = len(body.split())
        if words < least * (1 - WORD_COUNT_LEEWAY):
            notes.append(f"thin: {label} ({words} words, wants {least} to {most})")
        elif words > most * (1 + WORD_COUNT_LEEWAY):
            notes.append(f"padded: {label} ({words} words, wants {least} to {most})")
    return notes


def paragraphs_in(details: str) -> Dict[str, str]:
    """The labelled paragraphs of a brief, by label.

    Args:
        details: A generated brief.

    Returns:
        Label to paragraph body, for every label actually present.
    """
    found: Dict[str, str] = {}
    for block in (part.strip() for part in details.split("\n\n")):
        label, separator, body = block.partition(":")
        if separator and label.strip() in PARAGRAPH_LABELS:
            found[label.strip()] = body.strip()
    return found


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
    found = paragraphs_in(details)
    missing = [label for label in PARAGRAPH_LABELS if label not in found]
    if missing:
        problems.append(f"missing paragraphs: {', '.join(missing)}")
    if [label for label in PARAGRAPH_LABELS if label in found] != list(found):
        problems.append("paragraphs are out of order")
    if _PRODUCT_LANGUAGE.search(details):
        problems.append("refers to an app, platform or service")
    route = (segment.get("emergency_escalation") or {}).get("escalation_route")
    if _DISPATCH_LANGUAGE.search(details) and route not in _ROUTES_ALLOWING_EMERGENCY_LANGUAGE:
        problems.append("uses dispatch or ambulance language where the escalation does not call for it")
    if _EMERGENCY_NUMBER_LANGUAGE.search(details) and route not in _ROUTES_ALLOWING_EMERGENCY_LANGUAGE:
        problems.append("offers an emergency number where the escalation does not call for it")
    if _ASSISTANT_CALLED_A_DOCTOR.search(details):
        problems.append("has the patient call the assistant a doctor")
    problems.extend(forward_references(details, segment, session_id))
    return problems


def forward_references(details: str, segment: Dict[str, Any], session_id: str) -> List[str]:
    """References to a session or segment that has not happened yet."""
    problems = []
    for referenced in set(_SESSION_REFERENCE.findall(details)):
        if f"S-{referenced}" > session_id:
            problems.append(f"refers forward to session S-{referenced}, which has not happened yet")
    for referenced in set(_SEGMENT_REFERENCE.findall(details)):
        if f"SEG-{referenced}" > segment["segment_id"]:
            problems.append(f"refers forward to segment SEG-{referenced}, which has not happened yet")
    return problems


def _reply_in(response: Dict[str, Any]) -> Dict[str, Any]:
    """The JSON object a batch response carries, or an empty one if it carries none."""
    choices = response.get("response", {}).get("body", {}).get("choices") or []
    if not choices:
        return {}
    try:
        reply = json.loads(choices[0].get("message", {}).get("content") or "{}")
    except json.JSONDecodeError:
        return {}
    return reply if isinstance(reply, dict) else {}


def parse_and_merge(output_path: Path) -> Tuple[int, List[str]]:
    """Validate every response and write the accepted briefs onto their own segments.

    Args:
        output_path: The downloaded batch output JSONL.

    Returns:
        (briefs written, one (custom_id, reason) per rejected or unusable brief). Every id
        reported here is one the retry pass will resend.
    """
    cohorts = {"train": (load_session_seeds(), DATA_PATH), "eval": (load_session_seeds_eval(), EVAL_DATA_PATH)}
    errors: List[Tuple[str, str]] = []
    written = 0
    for response in read_jsonl(output_path):
        identifier = response.get("custom_id", "")
        try:
            cohort, mrn, session_id, segment_id = parse_custom_id(identifier)
        except ValueError as unknown:
            errors.append((identifier, str(unknown)))
            continue
        seeds, _path = cohorts.get(cohort, (None, None))
        segment = _find_segment(seeds, mrn, session_id, segment_id)
        if segment is None:
            errors.append((identifier, "no such segment in this cohort"))
            continue
        details, missing = brief_from_fields(_reply_in(response))
        if missing:
            errors.append((identifier, f"the response holds no {', '.join(missing)}"))
            continue
        problems = brief_problems(details, segment, session_id)
        if problems:
            errors.append((identifier, "; ".join(problems)))
            continue
        segment["details"] = details_with_addenda(details, segment.get("details", ""), segment)
        segment["details_source"] = GENERATED_DETAILS
        written += 1
    for _cohort, (seeds, path) in cohorts.items():
        write(path, seeds)
    return written, errors


def _find_segment(seeds: Optional[Dict[str, Any]], mrn: str, session_id: str,
                  segment_id: str) -> Optional[Dict[str, Any]]:
    record = (seeds or {}).get(mrn)
    if record is None:
        return None
    for session in record["sessions"]:
        if session["session_id"] != session_id:
            continue
        return next((segment for segment in session["segments"] if segment["segment_id"] == segment_id), None)
    return None
