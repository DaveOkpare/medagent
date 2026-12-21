"""Date offsets as the corpus writes them ("-13 months", "-1.4 years", "today"), converted to days.

The unit lengths are the corpus's own (day 1, week 7, month 30, year 365), so timelines sort here
exactly as they do where the offsets were written.
"""

import re

UNIT_DAYS = {"day": 1.0, "week": 7.0, "month": 30.0, "year": 365.0}
TODAY_WORDS = frozenset({"0", "now", "today", "current", "present"})
DAYS_DECIMAL_PLACES = 2

OFFSET_PATTERN = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*(day|week|month|year)s?\s*$", re.IGNORECASE)


def offset_days(raw: object) -> float | None:
    """Convert a stored date offset into signed days.

    Args:
        raw: The offset, such as "-8 years" or "today".

    Returns:
        Days relative to today, or `None` when the offset is missing or unparseable.
    """
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if text in TODAY_WORDS:
        return 0.0
    match = OFFSET_PATTERN.match(text)
    if match is None:
        return None
    days = float(match.group(1)) * UNIT_DAYS[match.group(2).lower()]
    # `or` turns the negative zero of an offset such as "-0 days" into plain zero.
    return round(days, DAYS_DECIMAL_PLACES) or 0.0
