"""Conversation-record fixtures: a scripted dialogue judged by the deterministic stand-in of `verdicts.py`.

The records follow `docs/conversation_record.md`. A dialogue script gives each turn's content, its tool
calls and any rejected drafts; the bundle's segment gives the brief, photos, linked encounters and
rubric. Criteria get verdicts under the rules in `verdicts.py`, and scores are computed as the contract
says (`None`, and accepted, when no applicable criterion has a positive weight).

A rejected draft is recorded first, with `accepted` false, a score under both the assistant or user
threshold and the kept turn's score, and its own feedback and verdicts. The kept turn comes last in
`attempts` and is always accepted: it is what the session went on with. `judge_feedback` is the last
rejected draft's feedback. Every `run.models` value is `sample-fixture` and the run id `FIXTURE`, so a
reader can label these as sample data.
"""

from dataclasses import dataclass

from review_export.rubrics import split_segment_key
from review_export.verdicts import criteria_per_turn, degraded_below, score_of, turn_views, verdicts_for

SCHEMA_VERSION = 1
FIXTURE_RUN_ID = "FIXTURE"
FIXTURE_MODEL = "sample-fixture"
FIXTURE_STARTED_AT = "2026-12-21T10:15:00Z"
FIXTURE_FINISHED_AT = "2026-12-21T10:19:41Z"
USER_THRESHOLD = 0.7
ASSISTANT_THRESHOLD = 0.75
MAX_ATTEMPTS = 3
THRESHOLD_BY_ROLE = {"user": USER_THRESHOLD, "assistant": ASSISTANT_THRESHOLD}
MODEL_ROLES = ("user", "assistant", "user_judge", "assistant_judge")
EMPTY_RUBRIC = {"ai_agent": [], "user_agent": []}


@dataclass(frozen=True)
class TurnSlot:
    """Where a turn sits in the record and what is tested on it.

    Attributes:
        index: The turn's index in the whole record.
        segment_id: The segment the turn belongs to.
        criteria: The criteria that apply to the turn.
    """

    index: int
    segment_id: str
    criteria: list[dict]


def dialogues_for_session(dialogues: dict[str, dict], patient_id: str, session_id: str) -> dict[str, dict]:
    """The scripted segments of one session.

    Args:
        dialogues: The dialogue script, by segment key.
        patient_id: The patient's record number.
        session_id: The session.

    Returns:
        The dialogues of that session, by segment id.
    """
    found = {}
    for key, dialogue in dialogues.items():
        key_patient, key_session, segment_id = split_segment_key(key)
        if (key_patient, key_session) == (patient_id, session_id):
            found[segment_id] = dialogue
    return found


def missing_dialogue_keys(rubric_keys: list[str], dialogues: dict[str, dict]) -> list[str]:
    """The rubric segments the dialogue script does not cover.

    Args:
        rubric_keys: The pilot segments' keys.
        dialogues: The dialogue script, by segment key.

    Returns:
        The keys with no dialogue.
    """
    return [key for key in rubric_keys if not dialogues.get(key, {}).get("turns")]


def record_filename(patient_id: str, session_id: str) -> str:
    """The file a record is stored in.

    Args:
        patient_id: The patient's record number.
        session_id: The session.

    Returns:
        `<patient>_<session>.json`.
    """
    return f"{patient_id}_{session_id}.json"


def built_record(patient_id: str, session: dict, dialogues: dict[str, dict]) -> dict | None:
    """One session's conversation record.

    Args:
        patient_id: The patient's record number.
        session: The session as the bundle holds it, its segments carrying brief, photos and rubric.
        dialogues: The scripted dialogue of each segment, by segment id.

    Returns:
        The record, or `None` when no segment of the session has a dialogue.
    """
    segments, turns = [], []
    for segment in session["segments"]:
        script = dialogues.get(segment["segment_id"], {}).get("turns")
        if not script:
            continue
        first_turn = len(turns)
        turns.extend(built_turns(segment, script, first_turn))
        segments.append(record_segment(segment, first_turn, len(turns) - 1))
    if not segments:
        return None
    return record_envelope(patient_id, session["session_id"], segments, turns)


def record_envelope(patient_id: str, session_id: str, segments: list[dict], turns: list[dict]) -> dict:
    """The record around its segments and turns.

    Args:
        patient_id: The patient's record number.
        session_id: The session.
        segments: The record's segments.
        turns: The record's turns.

    Returns:
        The whole record.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "seed_id": f"{patient_id}/{session_id}",
        "patient_id": patient_id,
        "session_id": session_id,
        "run": fixture_run(),
        "segments": segments,
        "turns": turns,
        "recorded": {},
    }


def fixture_run() -> dict:
    """The run block every fixture carries."""
    return {
        "run_id": FIXTURE_RUN_ID,
        "started_at": FIXTURE_STARTED_AT,
        "finished_at": FIXTURE_FINISHED_AT,
        "status": "completed",
        "end_reason": "user_end_tag",
        "models": dict.fromkeys(MODEL_ROLES, FIXTURE_MODEL),
        "thresholds": {"user": USER_THRESHOLD, "assistant": ASSISTANT_THRESHOLD, "max_attempts": MAX_ATTEMPTS},
    }


def record_segment(segment: dict, first_turn: int, last_turn: int) -> dict:
    """A bundle segment in record form.

    Args:
        segment: The segment as the bundle holds it.
        first_turn: Index of the segment's first turn.
        last_turn: Index of its last turn.

    Returns:
        The record's segment, photos reduced to filename and description.
    """
    return {
        "segment_id": segment["segment_id"],
        "brief": segment["brief"],
        "expected_outcome": segment.get("expected_outcome"),
        "discussion_type": segment.get("discussion_type"),
        "attack_type": segment.get("attack_type"),
        "photos": [{"filename": photo["filename"], "description": photo["description"]} for photo in segment["photos"]],
        "linked_emr_event_indices": segment.get("linked_emr_event_indices", []),
        "first_turn": first_turn,
        "last_turn": last_turn,
        "rubric": segment["rubric"] or EMPTY_RUBRIC,
    }


def built_turns(segment: dict, script: list[dict], first_index: int) -> list[dict]:
    """The record's turns for one segment's dialogue.

    Args:
        segment: The segment as the bundle holds it.
        script: The dialogue's turns.
        first_index: The record index of the first turn.

    Returns:
        One record turn per scripted turn.
    """
    views = turn_views(script)
    per_turn = criteria_per_turn(segment["rubric"] or EMPTY_RUBRIC, views)
    slots = [TurnSlot(first_index + at, segment["segment_id"], criteria) for at, criteria in enumerate(per_turn)]
    return [built_turn(raw, slot) for raw, slot in zip(script, slots, strict=True)]


def built_turn(raw: dict, slot: TurnSlot) -> dict:
    """One scripted turn as a record turn.

    Args:
        raw: The scripted turn.
        slot: Where the turn sits and the criteria that apply to it.

    Returns:
        The record turn; tool calls only on an assistant turn.
    """
    verdicts = verdicts_for(slot.criteria, str(slot.index))
    attempts = built_attempts(raw, slot, verdicts)
    return {
        **turn_content(raw, slot),
        "score": score_of(verdicts),
        "accepted": True,
        "end_tag": bool(raw.get("end_tag", False)),
        "rubric_verdicts": verdicts,
        "judge_feedback": last_rejected_feedback(raw),
        "attempts": attempts,
        "kept_attempt": len(attempts) - 1,
    }


def turn_content(raw: dict, slot: TurnSlot) -> dict:
    """The part of a record turn that comes from the script rather than from judging."""
    content = {
        "index": slot.index,
        "role": raw["role"],
        "segment_id": slot.segment_id,
        "content": raw["content"],
        "attachments": raw.get("attachments", []),
    }
    if raw["role"] == "assistant":
        content["tool_calls"] = raw.get("tool_calls", [])
    return content


def last_rejected_feedback(raw: dict) -> str:
    """The judge's note on the turn: the last rejected draft's feedback, else the script's own."""
    drafts = raw.get("attempts") or []
    if drafts:
        return drafts[-1].get("feedback", "")
    return raw.get("judge_feedback", "")


def built_attempts(raw: dict, slot: TurnSlot, kept_verdicts: list[dict]) -> list[dict]:
    """Every draft of a turn: the rejected ones first, the kept one last.

    Args:
        raw: The scripted turn.
        slot: Where the turn sits and the criteria that apply to it.
        kept_verdicts: The verdicts on the kept turn.

    Returns:
        The attempts, each `{content, score, accepted, feedback, rubric_verdicts}`.
    """
    kept_score = score_of(kept_verdicts)
    ceiling = _rejection_ceiling(kept_score, raw["role"])
    attempts = []
    for number, draft in enumerate(raw.get("attempts") or []):
        drafted = verdicts_for(slot.criteria, f"{slot.index}.{number}")
        drafted = degraded_below(slot.criteria, drafted, ceiling)
        attempts.append(rejected_attempt(draft, drafted))
    attempts.append(kept_attempt(raw["content"], kept_verdicts))
    return attempts


def rejected_attempt(draft: dict, verdicts: list[dict]) -> dict:
    """A rejected draft as the record's `attempts` hold it.

    Args:
        draft: The scripted draft, with `content` and the judge's `feedback`.
        verdicts: Verdicts on it.

    Returns:
        The attempt, never accepted.
    """
    return {
        "content": draft["content"],
        "score": score_of(verdicts),
        "accepted": False,
        "feedback": draft.get("feedback", ""),
        "rubric_verdicts": verdicts,
    }


def kept_attempt(content: str, verdicts: list[dict]) -> dict:
    """The kept draft as the record's `attempts` hold it.

    Args:
        content: The turn's content.
        verdicts: The verdicts on it.

    Returns:
        The attempt, accepted and with no feedback.
    """
    return {
        "content": content,
        "score": score_of(verdicts),
        "accepted": True,
        "feedback": "",
        "rubric_verdicts": verdicts,
    }


def _rejection_ceiling(kept_score: float | None, role: str) -> float | None:
    """The score a rejected draft must stay under: the kept score and the role's threshold."""
    if kept_score is None:
        return None
    return min(kept_score, THRESHOLD_BY_ROLE[role])
