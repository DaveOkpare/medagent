"""
Stage 3: the director's brief for every chat segment, one request per segment.

Each request carries the whole of one segment's world -- the patient, where the conversation
sits in their history, the segment that ran immediately before it in the same chat, every
decided field, the verbatim encounter behind any visit it is grounded in, the escalation
route and correct dispatch request, the photo the patient could share, and the axes that make
this person's version of the condition their own.

One segment per request rather than a run of sessions, because the brief has to be specific
enough that a downstream grader can write this segment's scoring rubrics from it alone, and
because the custom_id then names the segment the answer belongs to -- so merging the results
back is a lookup, not a reconciliation.

Segments already carrying a hand-written addendum from another pass are still rewritten here;
the addendum is re-attached when the results are merged, not sent to the model.
"""

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

from jobs.common.config import BatchJobConfig
from jobs.common.openai_batch_client import build_chat_request
from jobs.common.prompt_utils import split_system_user
from jobs.segment_details.context import (
    available_tools_block,
    booking_block,
    current_brief_block,
    earlier_sessions_block,
    encounter_block,
    escalation_block,
    guidance_block,
    media_block,
    past_sessions_block,
    patient_block,
    patient_state_block,
    preceding_segment_block,
    presentation_axes,
    segment_block,
    session_block,
    sibling_briefs_block,
    tools_block,
)
from prompts.prompts import SEGMENT_DETAILS_PROMPT

STAGE_DIR = Path(__file__).parent
_DATA_DIR = Path(__file__).resolve().parents[2] / "data"

COHORTS: Tuple[Tuple[str, str, str, str], ...] = (
    ("train", "patients.json", "emr.json", "session_seeds.json"),
    ("eval", "patient_eval.json", "emr_eval.json", "session_seeds_eval.json"),
)
CUSTOM_ID_PARTS = 5


def custom_id(cohort: str, mrn: str, session_id: str, segment_id: str) -> str:
    """The id that names exactly which segment an answer belongs to."""
    return f"segmentdetails::{cohort}::{mrn}::{session_id}::{segment_id}"


def parse_custom_id(value: str) -> Tuple[str, str, str, str]:
    """The cohort, patient, session and segment a custom id names.

    Args:
        value: A custom id written by `custom_id`.

    Returns:
        (cohort, mrn, session_id, segment_id).

    Raises:
        ValueError: When the id is not one this stage wrote.
    """
    parts = value.split("::")
    if len(parts) != CUSTOM_ID_PARTS or parts[0] != "segmentdetails":
        msg = f"not a segment-details custom id: {value}"
        raise ValueError(msg)
    return parts[1], parts[2], parts[3], parts[4]


def _load(name: str) -> Any:
    return json.loads((_DATA_DIR / name).read_text(encoding="utf-8"))


def segment_prompts(cohort: str, patients_file: str, emr_file: str, seeds_file: str,
                    user_template: str) -> Iterator[Tuple[str, str]]:
    """One (custom_id, user prompt) per segment in a cohort.

    Args:
        cohort: `train` or `eval`.
        patients_file: The cohort's patients file name.
        emr_file: The cohort's EMR file name.
        seeds_file: The cohort's session-seeds file name.
        user_template: The prompt's user half.

    Yields:
        The id and filled prompt for every segment.
    """
    patients = {patient["mrn_no"]: patient for patient in _load(patients_file)}
    emr = _load(emr_file)
    seeds = _load(seeds_file)
    media = _load("media_findings.json")
    for mrn, record in seeds.items():
        patient = patients.get(mrn)
        if patient is None:
            continue
        encounters = {event["metadata"]["event_index"]: event for event in emr.get(mrn, [])}
        plan_items = {item["event_index"]: item for item in (patient.get("expected_event_timeline") or [])}
        photos = media.get(mrn, [])
        who = patient_block(patient, record.get("linguistic_profile") or {})
        for position, session in enumerate(record["sessions"], start=1):
            earlier = earlier_sessions_block(record, session["session_id"])
            when = session_block(session, position, len(record["sessions"]))
            for segment in session["segments"]:
                prompt = user_template.format(
                    patient_block=who,
                    session_block=when,
                    earlier_sessions_block=earlier,
                    preceding_segment_block=preceding_segment_block(session, segment["segment_id"]),
                    segment_block=segment_block(segment),
                    tools_block=tools_block(segment),
                    available_tools_block=available_tools_block(segment, session),
                    patient_state_block=patient_state_block(),
                    guidance_block=guidance_block(segment),
                    sibling_briefs_block=sibling_briefs_block(session, segment["segment_id"]),
                    current_brief_block=current_brief_block(segment),
                    past_sessions_block=past_sessions_block(segment, record),
                    encounter_block=encounter_block(segment, encounters, plan_items),
                    escalation_block=escalation_block(segment),
                    booking_block=booking_block(segment),
                    media_block=media_block(segment, photos),
                    presentation_axes=presentation_axes(segment, patient, session["session_id"]),
                )
                yield custom_id(cohort, mrn, session["session_id"], segment["segment_id"]), prompt


def build_requests(config: BatchJobConfig) -> List[Dict[str, Any]]:
    """One Batch API request per segment, across both cohorts.

    Args:
        config: The batch job's model and endpoint settings.

    Returns:
        Request objects ready to write to the input JSONL.
    """
    system_prompt, user_template = split_system_user(SEGMENT_DETAILS_PROMPT)
    return [build_chat_request(identifier, system_prompt, prompt, config)
            for cohort, patients_file, emr_file, seeds_file in COHORTS
            for identifier, prompt in segment_prompts(cohort, patients_file, emr_file, seeds_file, user_template)]
