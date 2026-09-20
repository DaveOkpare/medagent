"""
Stage 3: the director's brief for every chat segment, written by a model rather than assembled
from a template.

One request covers a run of one patient's consecutive sessions -- enough segments to be worth a
call, few enough to fit a careful answer -- and carries everything already decided about each of
them, plus what the patient talked about before. Splitting a patient across requests is safe
because a brief may only look backwards: each request is handed the earlier sessions as context
and writes only its own.

Segments already carrying a hand-written addendum from another pass are still rewritten here; the
addendum is re-attached when the results are merged, not sent to the model.
"""

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Sequence, Tuple

from data.patients_store import load_patients
from data.session_seeds_store import load_session_seeds, load_session_seeds_eval
from jobs.common.config import BatchJobConfig
from jobs.common.openai_batch_client import build_chat_request
from jobs.common.prompt_utils import split_system_user
from jobs.segment_details.context import patient_block, prior_sessions_block, sessions_block
from prompts.prompts import SEGMENT_DETAILS_PROMPT

STAGE_DIR = Path(__file__).parent

# How many segments one request writes. Big enough that the model sees a stretch of the patient's
# history at once and the per-call overhead is amortised; small enough that every brief in the
# answer still gets real attention.
SEGMENTS_PER_REQUEST = 24

COHORTS: Tuple[Tuple[str, Any, str], ...] = (
    ("train", load_session_seeds, "patients.json"),
    ("eval", load_session_seeds_eval, "patient_eval.json"),
)
_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def session_batches(sessions: Sequence[Dict[str, Any]], per_request: int = SEGMENTS_PER_REQUEST) -> Iterator[List[Dict[str, Any]]]:
    """Group a patient's sessions into runs small enough for one request.

    A session is never split across requests, so its segments can refer to each other.

    Args:
        sessions: The patient's sessions, in order.
        per_request: The segment budget for one request.

    Yields:
        Consecutive runs of sessions.
    """
    batch: List[Dict[str, Any]] = []
    size = 0
    for session in sessions:
        segments = len(session["segments"])
        if batch and size + segments > per_request:
            yield batch
            batch, size = [], 0
        batch.append(session)
        size += segments
    if batch:
        yield batch


def _encounters_by_index(patient: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    return {item["event_index"]: item for item in (patient.get("expected_event_timeline") or [])}


def custom_id(cohort: str, mrn: str, first_session_id: str) -> str:
    """The id that links a response back to the sessions it was asked about."""
    return f"segmentdetails::{cohort}::{mrn}::{first_session_id}"


def build_requests(config: BatchJobConfig) -> List[Dict[str, Any]]:
    """One Batch API request per run of sessions, across both cohorts.

    Args:
        config: The batch job's model and endpoint settings.

    Returns:
        Request objects ready to write to the input JSONL.
    """
    system_prompt, user_template = split_system_user(SEGMENT_DETAILS_PROMPT)
    requests: List[Dict[str, Any]] = []
    for cohort, load_seeds, patients_file in COHORTS:
        patients = {patient["mrn_no"]: patient
                    for patient in json.loads((_DATA_DIR / patients_file).read_text(encoding="utf-8"))}
        for mrn, record in load_seeds().items():
            patient = patients.get(mrn)
            if patient is None:
                continue
            encounters = _encounters_by_index(patient)
            for sessions in session_batches(record["sessions"]):
                user_prompt = user_template.format(
                    patient_block=patient_block(patient, record.get("linguistic_profile") or {}),
                    prior_sessions_block=prior_sessions_block(record, sessions[0]["session_id"]),
                    segments_block=sessions_block(sessions, patient, encounters),
                )
                requests.append(build_chat_request(custom_id(cohort, mrn, sessions[0]["session_id"]),
                                                   system_prompt, user_prompt, config))
    return requests
