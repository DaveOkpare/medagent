"""Date offsets as the corpus writes them ("-8 months", "-1.4 years"), converted to days."""

from __future__ import annotations

import re

# The same month and year lengths the corpus itself sorts by (jobs/common/date_offsets.py).
# Using calendar-accurate ones here instead made "-1.4 years" and "-17 months" sort in the
# opposite order from the corpus, so ten correctly-ordered timelines were reported backwards.
UNIT_DAYS = {"day": 1.0, "week": 7.0, "month": 30.0, "year": 365.0}

_OFFSET_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*(day|week|month|year)s?\s*$", re.I)


def parse_offset(raw) -> float | None:
    """Convert a stored date offset into signed days.

    Args:
        raw: The offset, e.g. "-8 years" or "today".

    Returns:
        Days relative to today (e.g. -2920.0), or `None` when unparseable.
    """
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if text in {"0", "now", "today", "current", "present"}:
        return 0.0
    match = _OFFSET_RE.match(text)
    if not match:
        return None
    return round(float(match.group(1)) * UNIT_DAYS[match.group(2)], 2)
