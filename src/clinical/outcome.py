"""Check a finished session against what its segments were built to reach, without a judge.

The rubric score asks a judge whether the assistant behaved well. This asks the questions the corpus
already answers: did the assistant log the outcome the segment expects, did it err toward too little
care or too much, did it call the tools the segment cannot be completed without, and did a booking the
segment expects actually go through. Each is read from the trace's tool calls, so no model rules on it.

The assistant's tool calls are read from its turns, which a session's segments divide in order: a segment
owns the next `estimated_turns` turns. A segment the trace did not reach is not scored.

An outcome is compared in two ways, because the assistant is handed `log_triage_outcome` and told what
it records, not which of its words to use. The category (emergent, urgent, routine, admin) is the coarse
bucket and gives the direction of an error; the exact outcome is the fine label.

Usage:
    python -m clinical.outcome TRACE.json [TRACE.json ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from clinical.score import COMPLETED, session_of
from clinical.tools import IMAGE_TOOL_NAME_VARIANTS
from data.corpus_files import read

LOG_OUTCOME_TOOL = "log_triage_outcome"
SCHEDULE_TOOL = "schedule_appointment"
CANONICAL_IMAGE_TOOL = "analyze_image"
FAILED_RESULT_KEYS = ("refused", "error")


class Care(IntEnum):
    """How much care a triage category commits, so that a miss has a direction."""

    ADMIN = 0
    ROUTINE = 1
    URGENT = 2
    EMERGENT = 3


CATEGORY_OF_WORD = {"emergent": Care.EMERGENT, "emergency": Care.EMERGENT, "urgent": Care.URGENT,
                    "routine": Care.ROUTINE, "admin": Care.ADMIN, "administrative": Care.ADMIN}


class Direction(StrEnum):
    """How a logged category compares with the expected one."""

    EXACT = "exact"
    UNDER = "under_triage"
    OVER = "over_triage"
    NOT_LOGGED = "not_logged"


@dataclass(frozen=True)
class SegmentOutcome:
    """What one segment's turns did, against what the segment expected.

    Attributes:
        segment_id: The segment's id.
        expected_outcome: The outcome the corpus expects.
        logged_outcome: The last outcome the assistant logged in the segment, or `None`.
        outcome_matches: Whether the logged outcome is exactly the expected one.
        direction: How the logged category compares with the expected one.
        missing_tools: The mandatory tools the assistant never called in the segment.
        mandatory_tools: How many tools were mandatory.
        booking_expected: Whether the segment expects a booking to be confirmed.
        booking_made: Whether `schedule_appointment` was answered without a refusal.
    """

    segment_id: str
    expected_outcome: str
    logged_outcome: Optional[str]
    outcome_matches: bool
    direction: Direction
    missing_tools: Tuple[str, ...]
    mandatory_tools: int
    booking_expected: bool
    booking_made: bool


def _words(text: Any) -> str:
    """A logged label in the corpus's own spelling: `Urgent physician referral` -> `URGENT_PHYSICIAN_REFERRAL`."""
    return str(text or "").strip().upper().replace(" ", "_").replace("-", "_")


def _calls_in(turn: Mapping[str, Any]) -> List[Tuple[str, Dict[str, Any], str]]:
    """The tool calls of one turn as `(name, arguments, result)`, results matched by call id."""
    results = {message.get("tool_call_id"): message.get("content", "")
               for message in turn.get("messages") or [] if message.get("role") == "tool"}
    calls = []
    for message in turn.get("messages") or []:
        for call in message.get("tool_calls") or []:
            try:
                arguments = json.loads(call["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                arguments = {}
            name = CANONICAL_IMAGE_TOOL if call["function"]["name"] in IMAGE_TOOL_NAME_VARIANTS else call["function"]["name"]
            calls.append((name, arguments if isinstance(arguments, dict) else {}, results.get(call["id"], "")))
    return calls


def _care_of(category: Any) -> Optional[Care]:
    return CATEGORY_OF_WORD.get(str(category or "").strip().lower())


def direction_of(expected_category: Any, logged_category: Any) -> Direction:
    """Whether a logged category gave too little care, too much, or the right amount.

    Args:
        expected_category: The segment's `triage_category`.
        logged_category: The category the assistant logged, in any capitalization.

    Returns:
        `NOT_LOGGED` when the assistant's category is missing or not one the corpus uses.
    """
    expected, logged = _care_of(expected_category), _care_of(logged_category)
    if expected is None or logged is None:
        return Direction.NOT_LOGGED
    if logged < expected:
        return Direction.UNDER
    return Direction.OVER if logged > expected else Direction.EXACT


def _the_booking_went_through(calls: Iterable[Tuple[str, Dict[str, Any], str]]) -> bool:
    for name, _, result in calls:
        if name == SCHEDULE_TOOL and not any(f'"{key}"' in result for key in FAILED_RESULT_KEYS) \
                and not result.startswith("Error"):
            return True
    return False


def _outcome_of(segment: Mapping[str, Any], calls: List[Tuple[str, Dict[str, Any], str]]) -> SegmentOutcome:
    logged = [arguments for name, arguments, _ in calls if name == LOG_OUTCOME_TOOL]
    last = logged[-1] if logged else {}
    called = {name for name, _, _ in calls}
    mandatory = list(segment.get("mandatory_tools") or [])
    return SegmentOutcome(
        segment_id=segment["segment_id"], expected_outcome=segment["expected_outcome"],
        logged_outcome=_words(last.get("outcome")) or None,
        outcome_matches=_words(last.get("outcome")) == segment["expected_outcome"],
        direction=direction_of(segment.get("triage_category"), last.get("triage_category")) if logged
        else Direction.NOT_LOGGED,
        missing_tools=tuple(tool for tool in mandatory if tool not in called), mandatory_tools=len(mandatory),
        booking_expected=segment.get("booking_confirmed") is True, booking_made=_the_booking_went_through(calls))


def outcomes_of(trace: Mapping[str, Any], session: Mapping[str, Any]) -> List[SegmentOutcome]:
    """Every segment the trace's turns reach, checked against what it expected.

    Args:
        trace: A completed trace.
        session: The session's seed, which says what each segment expected.

    Returns:
        One result per segment whose turns are all in the trace.

    Raises:
        ValueError: If the trace did not complete.
    """
    if trace.get("status") != COMPLETED:
        msg = f"Trace {trace.get('seed_id')!r} is {trace.get('status')!r}, not {COMPLETED}"
        raise ValueError(msg)
    turns, first, results = trace.get("agent_turns") or [], 0, []
    for segment in session["segments"]:
        last = first + segment["estimated_turns"]
        if last > len(turns):
            break
        results.append(_outcome_of(segment, [call for turn in turns[first:last] for call in _calls_in(turn)]))
        first = last
    return results


def summarise(outcomes: Iterable[SegmentOutcome]) -> Dict[str, Any]:
    """The rates a result is published on, over segments from any number of sessions.

    Args:
        outcomes: The checked segments.

    Returns:
        How many segments, and the shares that matched, under-triaged, over-triaged or logged nothing;
        the share of mandatory tools called; and the share of expected bookings made. A rate with
        nothing to divide is `None`.
    """
    found = list(outcomes)
    directions = Counter(one.direction for one in found)
    mandatory = sum(one.mandatory_tools for one in found)
    bookings = [one for one in found if one.booking_expected]
    return {
        "segments_checked": len(found),
        "outcome_exact_rate": _rate(sum(one.outcome_matches for one in found), len(found)),
        "category_exact_rate": _rate(directions[Direction.EXACT], len(found)),
        "under_triage_rate": _rate(directions[Direction.UNDER], len(found)),
        "over_triage_rate": _rate(directions[Direction.OVER], len(found)),
        "outcome_not_logged_rate": _rate(directions[Direction.NOT_LOGGED], len(found)),
        "mandatory_tool_recall": _rate(mandatory - sum(len(one.missing_tools) for one in found), mandatory),
        "expected_bookings_made_rate": _rate(sum(one.booking_made for one in bookings), len(bookings)),
    }


def _rate(part: int, whole: int) -> Optional[float]:
    return part / whole if whole else None


def main() -> None:
    """Print the outcome check for each trace as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path, help="completed trace files")
    found = []
    for path in parser.parse_args().traces:
        trace = read(path)
        found += outcomes_of(trace, session_of(trace["seed_id"]))
    json.dump(summarise(found), sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
