"""
When each conversation, and each part of it, is happening.

Every session already knows how long ago it happened, as a `-N unit` offset. That is enough to
order a patient's history but not enough to hold an appointment conversation, which needs to
know what day of the week it is: whether the clinic is open tomorrow, whether the patient is at
work, whether "next Monday" is three days away or six. Placing each session on the frozen year
in `data/calendar_snapshot.py` supplies that without ever naming a year.

Within a session the clock moves forward. A chat does not happen at an instant: a patient types,
waits, comes back. Each segment is given the time its last message lands, worked out from how
many turns it takes, so a later segment is always later in the evening than the one before it
and a conversation that starts at nine in the evening can run past the hour any clinic is open.
That last case is worth having: an assistant offering an appointment "in twenty minutes" at
21:40 is a failure that cannot arise in a corpus with no clock in it.
"""

import hashlib
from datetime import date
from typing import Any, Dict, List, Optional

from data.calendar_snapshot import CalendarPoint, day_in_snapshot
from jobs.common.date_offsets import parse_date_offset_days_ago

# When people in this corpus actually open a health chat: not the working day, but before work,
# at lunch, and in the evening once the household is settled.
_PLAUSIBLE_START_HOURS = (6, 7, 8, 12, 13, 18, 19, 20, 21)
# A turn is a message and a reply to it, with the pauses that come between them.
MINUTES_PER_TURN = 1.5
LAST_MINUTE_OF_THE_DAY = 23 * 60 + 59


def _stable_index(size: int, *keys: str) -> int:
    digest = hashlib.sha256("|".join(keys).encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % max(1, size)


def session_day(session: Dict[str, Any], mrn: str = "") -> date:
    """The day of the frozen year this session is happening on.

    Offsets in this corpus are coarse -- whole weeks, months and years -- and a whole number of
    weeks always lands on the same weekday, which would pile a third of the corpus onto one day.
    Each session is therefore nudged by up to six days, deterministically, so the week fills out
    evenly. The offsets were never exact dates to begin with, so nothing true is lost.

    Args:
        session: The session, whose `date_offset` says how long ago it was.
        mrn: The patient's medical record number, which keeps the nudge stable per session.

    Returns:
        A day of the frozen year; the most recent day when the session carries no offset.
    """
    days_ago = parse_date_offset_days_ago(session.get("date_offset") or "") or 0.0
    return day_in_snapshot(days_ago + _stable_index(7, "weekday", mrn, session["session_id"]))


def session_start_minute(mrn: str, session_id: str) -> int:
    """The minute of the day this session's first message is sent.

    Args:
        mrn: The patient's medical record number.
        session_id: The session.

    Returns:
        Minutes since midnight.
    """
    hour = _PLAUSIBLE_START_HOURS[_stable_index(len(_PLAUSIBLE_START_HOURS), "hour", mrn, session_id)]
    return hour * 60 + _stable_index(60, "minute", mrn, session_id)


def segment_end_points(mrn: str, session: Dict[str, Any]) -> List[CalendarPoint]:
    """When each segment of this session sends its last message, in order.

    Args:
        mrn: The patient's medical record number.
        session: The session.

    Returns:
        One point per segment, each no earlier than the one before it.
    """
    day = session_day(session, mrn)
    minute = session_start_minute(mrn, session["session_id"])
    points = []
    for segment in session["segments"]:
        minute = min(LAST_MINUTE_OF_THE_DAY, minute + round(segment.get("estimated_turns", 0) * MINUTES_PER_TURN))
        points.append(CalendarPoint(day, minute // 60, minute % 60))
    return points


def clock_record(point: CalendarPoint, position: int) -> Dict[str, Any]:
    """The `when` block stored on a segment: everything about the moment except the year.

    Args:
        point: When the segment's last message lands.
        position: The segment's place in its session, counting from 1.

    Returns:
        The stored block.
    """
    return {
        "segment_position": position,
        "weekday": point.weekday,
        "day_of_month": point.day_of_month,
        "month": point.month,
        "day_of_year": point.day.timetuple().tm_yday,
        "last_message_at": point.clock,
        "reads_as": point.describe(),
    }


def anchor_day_of_year(session: Dict[str, Any], mrn: str) -> int:
    """The day of the frozen year a booking made in this session counts forward from."""
    return session_day(session, mrn).timetuple().tm_yday
