"""
Stage: SessionRubricSet generation (see schema/rubrics.py, prompts/rubric_generation_prompt.py).

Input: every session in data/session_seeds.json that doesn't yet have a
`rubrics` key. Output (after collect): that session's `rubrics` field filled
with {"user_agent": [...], "ai_agent": [...]}, each list of >=15
RubricCriterion objects.

One request per SESSION, not per patient -- a patient's 12-45 sessions cover
enough distinct conditions/segments/EMR grounding between them that batching
them into one call would either blow the output budget or dilute quality
across sessions; per-session keeps each call tightly scoped to one
persona+session's actual facts, which is what "concrete and specific, not
generic" (the prompt's whole point) needs.

custom_id is `rubrics::{mrn_no}::{session_id}` -- session_id is scoped PER
PATIENT (every patient's session list starts at "S-001"), so mrn_no must be
part of the id or results from different patients collide.
"""

import json
from pathlib import Path
from typing import Any, Dict, List

from data.patients_store import load_patients
from data.session_seeds_store import load_session_seeds
from jobs.common.config import BatchJobConfig
from jobs.common.date_offsets import parse_date_offset_days_ago
from jobs.common.openai_batch_client import build_chat_request
from jobs.common.prompt_utils import render_json_schema_for_prompt, split_system_user
from prompts.clinical_rubric import CLINICAL_WORKFLOW_AND_RUBRIC
from prompts.rubric_generation_prompt import RUBRIC_GENERATION_PROMPT
from schema.rubrics import SessionRubricSet

STAGE_DIR = Path(__file__).parent

# Static (SessionRubricSet's shape doesn't vary per session) -- computed once at
# import, not per request.
_SESSION_RUBRIC_SET_SCHEMA = render_json_schema_for_prompt(SessionRubricSet)


def _compact(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def _emr_timeline_summary_payload(patient: Dict[str, Any], session_date_offset: str) -> List[Dict[str, Any]]:
    """Deliberately NEVER the fully-authored EMR (data/emr.json -- SOAP notes, raw
    vitals, raw lab panels): always patient["expected_event_timeline"] (the
    planning-level EncounterPlanItem list -- present, possibly empty, for every
    patient regardless of whether their full clinical note has been generated yet),
    each entry already a compact encounter_summary sentence plus key_highlights
    (decisive diagnosis/vitals/lab/imaging/medication facts, not full narrative).
    That's the right level of detail for writing a checkable retrieval criterion
    and roughly an order of magnitude lighter than the full generated note this
    stage doesn't need -- see rubric_generation_prompt.py's EMR section for why.

    Hard-filtered here, in code, to events strictly earlier than this session's own
    date_offset -- an event exactly as old as the session (same day) is dropped too,
    since intraday ordering isn't known and a same-day encounter must never be
    assumed to have already happened. This is the mechanical enforcement of the
    "a session can't be grounded on its own future" rule; the prompt explains WHY
    to the model, but correctness doesn't depend on the model honoring that
    explanation, because the excluded events are never in its input to begin with.

    Returns [] (not an error) when the session's own date_offset doesn't parse, or
    when this patient genuinely has no earlier encounters (a legitimate
    first-contact session) -- both are real states, not failures."""
    session_days_ago = parse_date_offset_days_ago(session_date_offset)
    if session_days_ago is None:
        return []
    visible = []
    for event in patient.get("expected_event_timeline", []):
        event_days_ago = parse_date_offset_days_ago(event.get("planned_date_offset", ""))
        if event_days_ago is not None and event_days_ago > session_days_ago:
            visible.append(event)
    return visible


def sessions_needing_rubrics(session_seeds: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Flattens {mrn_no -> {assistant_identity, sessions}} into one row per
    session still missing a `rubrics` key -- resumable the same way eventplan's
    patients_needing_plan() is: a re-run only targets what's left to do.

    Keeps `session_index` (0-based position in this patient's own chronological
    `sessions` list -- confirmed empirically monotonic for all 500 patients,
    with the last entry always `is_current`, so list position IS chronological
    order; no date-string parsing needed) and `all_sessions` (that same full
    list) alongside the target session itself, so build_requests_from_targets
    can tell the model "this is session N of M" and hand it every sibling
    session's own structural metadata for cross-session context."""
    targets = []
    for mrn_no, record in session_seeds.items():
        sessions = record["sessions"]
        for i, session in enumerate(sessions):
            if "rubrics" not in session:
                targets.append({
                    "mrn_no": mrn_no,
                    "assistant_identity": record["assistant_identity"],
                    "session": session,
                    "session_index": i,
                    "all_sessions": sessions,
                })
    return targets


def _sibling_sessions_payload(all_sessions: List[Dict[str, Any]], target_index: int) -> List[Dict[str, Any]]:
    """Every OTHER session for this patient (both earlier and later than the
    target), each tagged with its own 1-based list_position, and with any
    already-generated `rubrics` field stripped -- a different session's rubric
    answer is noise for this call, not useful context. Deliberately not
    filtered down to "only the earlier ones": the model is told explicitly (see
    rubric_generation_prompt.py) that later-session content exists only for
    its own situational awareness and must never turn into a criterion
    requiring foreknowledge a real assistant couldn't have had yet."""
    siblings = []
    for i, s in enumerate(all_sessions):
        if i == target_index:
            continue
        entry = {k: v for k, v in s.items() if k != "rubrics"}
        entry["list_position"] = i + 1
        siblings.append(entry)
    return siblings


def build_requests_from_targets(targets: List[Dict[str, Any]], config: BatchJobConfig) -> List[Dict[str, Any]]:
    system_template, user_template = split_system_user(RUBRIC_GENERATION_PROMPT)
    patients_by_mrn = {p["mrn_no"]: p for p in load_patients()}

    requests = []
    for target in targets:
        mrn_no = target["mrn_no"]
        session = target["session"]
        patient = patients_by_mrn.get(mrn_no)
        if patient is None:
            continue  # session_seeds referencing a patient not (yet) in patients.json -- skip, not a batch-failing error

        fields = {
            "clinical_workflow_and_rubric": CLINICAL_WORKFLOW_AND_RUBRIC,
            "patient_json": _compact(patient),
            "emr_timeline_summary_json": _compact(_emr_timeline_summary_payload(patient, session["date_offset"])),
            "session_json": _compact(session),
            "assistant_identity_json": _compact(target["assistant_identity"]),
            "session_ordinal": target["session_index"] + 1,
            "total_sessions_for_patient": len(target["all_sessions"]),
            "sibling_sessions_json": _compact(_sibling_sessions_payload(target["all_sessions"], target["session_index"])),
            "session_rubric_set_schema": _SESSION_RUBRIC_SET_SCHEMA,
        }
        system_prompt = system_template.format(**fields)
        user_prompt = user_template.format(session_id=session["session_id"], mrn_no=mrn_no)

        requests.append(build_chat_request(
            custom_id=f"rubrics::{mrn_no}::{session['session_id']}",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            config=config,
        ))
    return requests


def build_requests(config: BatchJobConfig) -> List[Dict[str, Any]]:
    """Entry point submit_stage() calls: load current session_seeds.json, filter, build."""
    targets = sessions_needing_rubrics(load_session_seeds())
    return build_requests_from_targets(targets, config)
