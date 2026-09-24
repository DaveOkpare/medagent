"""
One frozen year of calendar, so a conversation can name a weekday without naming a year.

The corpus dates everything relatively -- a session is "-6 months", an encounter "-2 years" --
which keeps it answerable forever but leaves an appointment conversation unable to say the
things appointment conversations are made of. A market trader's market day is Monday, not "day
offset 3". A clinic is shut on Sunday. A patient who asks to be seen next month is asking for
something a five-day window cannot express.

So one year is frozen and reused: 2026, chosen because it has no leap day, which means February
never needs a special case. Each conversation is placed on it and gets a weekday, a date, a
month and a time of day. The year itself is never written down anywhere a model can read, so
nothing here goes stale: a benchmark generated now reads exactly the same in ten years, and the
harness only has to state which day it is treating as today.

Conversations are placed in the first ten months and the last two are left empty, so a booking
horizon always has room ahead of it inside the same year. That matters more than it looks: 365
is not a multiple of 7, so wrapping past the end of the year would shift every weekday by one
and put two Thursdays in a row. Reserving the tail means no date arithmetic here ever wraps.

Two things this deliberately does not do. It does not date a patient's history -- encounters run
back ten years and would collide on the same date inside a single frozen year, so history stays
relative ("your visit 8 months ago"). And calendar order is not chronological order across
sessions: conversations older than the anchor window start again at the recent end, so a very
old session can land on a later date than a recent one. Within one conversation, which is all a
booking ever looks at, the calendar runs forward normally.
"""

from dataclasses import dataclass
from datetime import date, timedelta
from typing import List, Optional

from jobs.common.date_offsets import parse_date_offset_days_ago

# The frozen year. Not a leap year, so no February 29 ever has to be handled.
SNAPSHOT_YEAR = 2026
# The most recent conversation in the corpus sits here. Everything older walks backwards from
# it, and November and December are left free as room for appointments to be booked into.
LATEST_CONVERSATION_DAY = date(SNAPSHOT_YEAR, 10, 31)
FIRST_CONVERSATION_DAY = date(SNAPSHOT_YEAR, 1, 1)
ANCHOR_WINDOW_DAYS = (LATEST_CONVERSATION_DAY - FIRST_CONVERSATION_DAY).days + 1
# How far past the last conversation the year still runs, which bounds any booking horizon.
DAYS_OF_HEADROOM = (date(SNAPSHOT_YEAR, 12, 31) - LATEST_CONVERSATION_DAY).days

_SUNDAY = 6  # in date.weekday() terms
_SATURDAY = 5


@dataclass(frozen=True)
class CalendarPoint:
    """One day of the frozen year, and a time of day on it."""

    day: date
    hour: int
    minute: int

    @property
    def weekday(self) -> str:
        return self.day.strftime("%A")

    @property
    def month(self) -> str:
        return self.day.strftime("%B")

    @property
    def day_of_month(self) -> int:
        return self.day.day

    @property
    def clock(self) -> str:
        return f"{self.hour:02d}:{self.minute:02d}"

    def describe(self) -> str:
        """How the moment reads in a conversation, with no year in it.

        Returns:
            Something like `Tuesday 17 March, 20:40`.
        """
        return f"{self.describe_day()}, {self.clock}"

    def describe_day(self) -> str:
        """The day alone, as a patient or a clinic would say it: `Tuesday 17 March`."""
        return f"{self.weekday} {self.day_of_month} {self.month}"


def day_in_snapshot(days_ago: float) -> date:
    """Where a conversation this far in the past falls in the frozen year.

    Args:
        days_ago: How long before the most recent conversation it happened.

    Returns:
        A day between the first and last conversation days.
    """
    return LATEST_CONVERSATION_DAY - timedelta(days=int(round(days_ago)) % ANCHOR_WINDOW_DAYS)


def day_from_offset(date_offset: str) -> Optional[date]:
    """Where a `-N unit` offset falls in the frozen year, or `None` if it is not one.

    Args:
        date_offset: An offset in this repo's convention, such as `-6 months`.

    Returns:
        A day of the frozen year, or `None`.
    """
    days_ago = parse_date_offset_days_ago(date_offset)
    return None if days_ago is None else day_in_snapshot(days_ago)


def is_closed(day: date) -> bool:
    """Whether the clinic is shut all day -- Sunday, in the settings this corpus covers."""
    return day.weekday() == _SUNDAY


def is_half_day(day: date) -> bool:
    """Whether the clinic works a morning only, as these facilities do on Saturdays."""
    return day.weekday() == _SATURDAY


def days_forward(start: date, count: int) -> List[date]:
    """The days that follow a given one, earliest first and never leaving the frozen year.

    Args:
        start: The day to count from, which is not itself included.
        count: How many days to return, trimmed at the end of the year.

    Returns:
        The following days, in order.
    """
    last = date(SNAPSHOT_YEAR, 12, 31)
    return [day for day in (start + timedelta(days=step) for step in range(1, count + 1)) if day <= last]
