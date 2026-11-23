"""Where a chat sits in time, as the tools tell the sandbox and as the sandbox reads it.

The record is dated back from one fixed "now" (`sandbox.db.ANCHOR`), but a conversation takes place
at its own date, and nobody in it knows anything dated after that. The tools therefore send the
session's `days_ago` in `SESSION_DAYS_AGO_HEADER`, and the sandbox hides every record dated after
that day.

Up to the chat's own day, for the visits it follows: the conversation follows the visit of that day,
and the corpus links 1,000 segments to a visit dated the very day of their session, so hiding
same-day visits would hide from the assistant the visit its own chat is about. The corpus dates to
the day and cannot order two events of one day, but the chart's order can: of the visits dated the
chat's day, those up to the highest event index the session links are shown (`ChatClock`, sent as
`SESSION_MAX_LINKED_VISIT_HEADER`) and the others, which come after the visits the chat follows, are
not, and a session that links none shows no same-day visit. Sessions are ordered, since their ids are: a session on the chat's day was held first when
its id is lower. The ids alone do not give the order, though: 138 patients have a session dated
before one with a lower id, so the day decides and the id breaks a tie (`was_held_before`).

This module holds only the header names and pure date arithmetic, so the tool layer can import it
without importing the database.
"""

import re
from dataclasses import dataclass
from datetime import datetime, timedelta

SESSION_DAYS_AGO_HEADER = "X-Session-Days-Ago"
SESSION_ID_HEADER = "X-Session-Id"
SESSION_MAX_LINKED_VISIT_HEADER = "X-Session-Max-Linked-Visit"
NATURAL_ORDER_PARTS = re.compile(r"(\d+)")


def chat_day_cutoff(days_ago: float | None, anchor: datetime) -> datetime | None:
    """The day a chat is held, as the latest date a record may carry to be known to it, a visit's index permitting.

    Args:
        days_ago: How many days before the anchor the chat takes place; `None` for no cut.
        anchor: The dataset's "now".

    Returns:
        The chat's day, or `None` when there is no cut.
    """
    return None if days_ago is None else anchor - timedelta(days=days_ago)


def session_order(session_id: str) -> tuple:
    """A key that sorts session ids in the order they were held, so `S-2` precedes `S-10`.

    Args:
        session_id: A session id such as `S-001`.
    """
    return tuple((0, int(part)) if part.isdigit() else (1, part)
                 for part in NATURAL_ORDER_PARTS.split(session_id) if part)


def was_held_before(held_days_ago: float | None, held_id: str, asking_days_ago: float | None,
                    asking_id: str | None) -> bool:
    """Whether one session was held before another: on an earlier day, or on the same day with a lower id.

    Without a day on either side only the ids can say. Without an asking id a session of the asking
    session's own day is not known to be before it, since only the ids could say.

    Args:
        held_days_ago: Days before the anchor the session in question was held, or `None` if unknown.
        held_id: Its id.
        asking_days_ago: Days before the anchor the other session is held, or `None` if unknown.
        asking_id: The other session's id, or `None` if the asker is not a named session.
    """
    if None not in (held_days_ago, asking_days_ago) and held_days_ago != asking_days_ago:
        return held_days_ago > asking_days_ago
    return asking_id is not None and session_order(held_id) < session_order(asking_id)


@dataclass(frozen=True)
class ChatClock:
    """Which visits a chat knows: those of earlier days, and those of its own day that it follows.

    Args:
        day: The chat's day, from `chat_day_cutoff`.
        max_linked_visit: The highest event index among the visits the session is about; 0 if it is
            about none. The corpus dates visits to the day and cannot order two of one day, but the
            chart's own order can: of the visits dated the chat's day, the ones up to the highest the
            session links came first, and any beyond it are taken to follow the chat.
    """

    day: datetime
    max_linked_visit: int = 0

    def knows_visit(self, dated: datetime, event_index: int) -> bool:
        """Whether a visit is already behind the chat: dated before its day, or on it and followed by it."""
        return dated < self.day or (dated == self.day and event_index <= self.max_linked_visit)

    def knows_before_its_day(self, dated: datetime) -> bool:
        """Whether a record is dated before the chat's day, which needs no index to say it has happened."""
        return dated < self.day


def chat_clock_of(days_ago: float | None, max_linked_visit: int, anchor: datetime) -> ChatClock | None:
    """The clock of a chat held `days_ago` before the anchor, or `None` for no cut.

    Args:
        days_ago: How many days before the anchor the chat takes place; `None` for no cut.
        max_linked_visit: The highest event index among the visits the session is about, or 0.
        anchor: The dataset's "now".
    """
    day = chat_day_cutoff(days_ago, anchor)
    return None if day is None else ChatClock(day, max_linked_visit)


def is_known_by_chat(dated: datetime, event_index: int, clock: ChatClock | None) -> bool:
    """Whether a visit is known to a chat.

    Args:
        dated: When the visit is dated.
        event_index: The visit's place in its patient's chart.
        clock: The chat's clock, or `None` for no cut.
    """
    return clock is None or clock.knows_visit(dated, event_index)
