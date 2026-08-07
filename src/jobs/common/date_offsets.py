"""Parses this repo's "-N unit" date-offset convention (e.g. '-2 years', '-6 months',
'-3 days') into a comparable "days ago" number for sorting/plausibility checks.
Approximate on purpose (30-day months, 365-day years) -- these offsets are relative
narrative timeline markers, not real calendar dates, so exactness beyond "which of
two offsets is further in the past" is neither available nor needed.

Originally private to jobs/eventplan/parse_batch_output.py's escalation-chain
plausibility checks; promoted here once sampling/select_benchmark_sessions.py needed
the identical parsing for a second, unrelated purpose (finding a session's
chronologically-earlier EMR encounters) -- one regex for this repo's date-offset
convention, not two copies drifting independently.
"""

import re
from typing import Optional

_DATE_OFFSET_RE = re.compile(r"^-?\s*(\d+(?:\.\d+)?)\s*(day|days|week|weeks|month|months|year|years)$", re.IGNORECASE)
_UNIT_DAYS = {"day": 1, "days": 1, "week": 7, "weeks": 7, "month": 30, "months": 30, "year": 365, "years": 365}


def parse_date_offset_days_ago(date_offset: str) -> Optional[float]:
    """Returns days-ago as a positive float (larger = further in the past), or
    None if date_offset doesn't match the "-N unit" convention."""
    match = _DATE_OFFSET_RE.match((date_offset or "").strip())
    if not match:
        return None
    value, unit = match.groups()
    return float(value) * _UNIT_DAYS[unit.lower()]
