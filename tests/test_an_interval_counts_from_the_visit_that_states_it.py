"""A note dating a prior encounter of its own chart names an interval a visit sits at.

The generator holds each visit's date as an offset from today, and a note written at one of those
visits can restate that offset as though it were a gap. A visit a year back then says "twelve months
ago" of the visit six months before it. Seventy-two notes did; this pins the class shut.

Two readings are outside the test. A record is a window, not a life: an interval reaching back past
the chart's own first visit names care from before the record opens, which the record cannot refute,
and thirty-nine notes do exactly that. And an interval is allowed to be round -- a visit 85 days
back may be called three months -- so the tolerance is proportional, never under three weeks.
"""

import json
import pathlib
import re
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

DATA_DIR = ROOT / "src" / "data"
CHART_FILES = {"main": "emr.json", "eval": "emr_eval.json"}
IN_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
            "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
# The same approximate month and year the repo's own offset parser uses, so that an interval and
# a date offset are compared on one calendar.
DAYS_IN = {"days": 1, "weeks": 7, "months": 30, "years": 365}
A_FIGURE = (r"(\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
            r"[   ]*(days?|weeks?|months?|years?)")
# An encounter of this chart, named as one. "last reviewed her eyesight" is not one of these:
# it dates a review somebody else did, which this chart has nothing to say about.
AN_ENCOUNTER = (r"(?:previous|last|prior|earlier)\s+(?:clinic\s+)?"
                r"(?:visit|review|admission|encounter|presentation|appointment|consultation)")
A_DATED_ENCOUNTER = re.compile(
    rf"{AN_ENCOUNTER}[^.;]{{0,30}}?{A_FIGURE}\s+(?:ago|earlier|previously)"
    rf"|{A_FIGURE}\s+(?:ago|earlier)[^.;]{{0,12}}?(?:at|for|when)?\s*(?:his|her|the|my)?\s*"
    rf"{AN_ENCOUNTER}", re.I)
# A third of the interval, and never less than three weeks: a gap may be named roundly.
HOW_FAR_AN_INTERVAL_MAY_BE = 1 / 3
AT_LEAST_DAYS = 22.0
# A visit has to be on an earlier day than this one to be a visit this note could be dating.
# A wider floor than that hides the visit a day-scale claim is counting from: one record names
# its periodontal visit four days back, and a six-day floor left the nearest candidate at
# eighty-nine.
AN_EARLIER_VISIT_IS_EARLIER_BY_DAYS = 1.0


@pytest.fixture(scope="module")
def charts():
    """Every cohort's charts, keyed by cohort."""
    return {cohort: json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
            for cohort, name in CHART_FILES.items()}


def as_days(said, unit):
    """One stated interval in days, whether its figure is in digits or in words."""
    return float(IN_WORDS.get(said.lower(), said)) * DAYS_IN[unit.lower().rstrip("s") + "s"]


def the_interval_in(found):
    """The figure and unit of whichever side of the pattern matched."""
    written = [one for one in found.groups() if one]
    return written[0], written[1]


def the_dates_of(visits):
    """Every visit's event index and days-ago, for those whose offset is written as one."""
    dated = ((visit["metadata"].get("event_index"),
              days_ago(str(visit["metadata"].get("date_offset") or ""))) for visit in visits)
    return [(at, when) for at, when in dated if when is not None]


def an_interval_no_visit_sits_at(charts):
    """Every note dating a prior encounter of its chart where no visit is that far back."""
    for cohort, patients in charts.items():
        for mrn, visits in patients.items():
            dated = the_dates_of(visits)
            if not dated:
                continue
            opens = max(when for _at, when in dated)
            for visit in visits:
                at = visit["metadata"].get("event_index")
                here = next((when for one, when in dated if one == at), None)
                if here is None:
                    continue
                gaps = sorted(when - here for _one, when in dated
                              if when > here + AN_EARLIER_VISIT_IS_EARLIER_BY_DAYS)
                if not gaps:
                    # The chart's earliest visit: it has nothing before it to date against.
                    continue
                for field, written in ((visit.get("note") or {}).get("note") or {}).items():
                    if not isinstance(written, str):
                        continue
                    for found in A_DATED_ENCOUNTER.finditer(written):
                        interval = as_days(*the_interval_in(found))
                        if here + interval > opens + AN_EARLIER_VISIT_IS_EARLIER_BY_DAYS:
                            continue
                        allowed = max(AT_LEAST_DAYS, interval * HOW_FAR_AN_INTERVAL_MAY_BE)
                        if any(abs(gap - interval) <= allowed for gap in gaps):
                            continue
                        yield (f"{mrn} visit {at} .{field} dates {found.group(0)!r}, "
                               f"where its chart's visits sit {[round(g) for g in gaps[:4]]} "
                               f"days back [{cohort}]")


def test_an_interval_naming_a_prior_encounter_is_one_a_visit_sits_at(charts):
    """A note counts back from its own date, not from today."""
    adrift = sorted(an_interval_no_visit_sits_at(charts))
    assert not adrift, "\n".join(adrift)
