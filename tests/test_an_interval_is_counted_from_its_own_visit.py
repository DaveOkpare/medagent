"""An interval is not the offset the visit's own metadata carries.

Covers `let_an_interval_be_counted_from_its_own_visit`: the residue of the interval class, found
by asking whether a stated figure equals the visit's own date offset rather than whether an
earlier visit sits at that distance.
"""

import pathlib
import re

import pytest

from data.corpus_files import read
from sampling.let_an_interval_be_counted_from_its_own_visit import AS_AN_INTERVAL_IS_COUNTED

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
IN_WORDS = {word: number for number, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}
DAYS_IN = {"day": 1.0, "week": 7.0, "month": 30.4375, "year": 365.25}
A_FIGURE = r"(\d+(?:\.\d+)?|" + "|".join(IN_WORDS) + r")[\s  ‑-]*" \
           r"(day|week|month|year)s?"
NAMES_AN_ENCOUNTER = re.compile(
    r"(?i)" + A_FIGURE + r"\s+(?:ago|after|since|before)?[^.;\n]{0,70}?"
    r"\b(?:previous|last|prior|earlier|first)\s+"
    r"(?:visit|review|encounter|presentation|appointment|consultation|episode|admission)"
    r"|\b(?:previous|last|prior|earlier|first)\s+"
    r"(?:visit|review|encounter|presentation|appointment|consultation|episode|admission)"
    r"[^.;\n]{0,70}?" + A_FIGURE + r"\s+ago"
    r"|\b(?:episode|illness|infection)\s+that\s+[^.;\n]{0,50}?" + A_FIGURE + r"\s+ago")
JUST_A_FIGURE = re.compile(r"(?i)" + A_FIGURE)
# Proportional, not absolute: twenty days is 4 per cent of six months and 57 per cent of five
# weeks, and a flat window read PT000029's "seven weeks ago" at a five-week visit as its own
# offset.
WHAT_A_ROUND_INTERVAL_ALLOWS = 0.09
# What is left for a decision this invariant cannot make, each named with why.
LEFT_FOR_A_DECISION = {
    # The visit it says it has been taking the drug since is where the drug was prescribed.
    "PT000353 e5",
    # Its ninth visit labels its last visit "(migraine without aura)", and the chart's only
    # migraine is the day after it.
    "EV000007 e8", "EV000007 e9",
    # Its nearest earlier visit is the same day.
    "EV000029 e3",
    # "previous visit for an upper respiratory infection" is the visit writing it.
    "EV000199 e3",
}


def the_charts(cohort: str) -> dict:
    """Read one cohort's records, keyed by MRN."""
    return read(DATA_DIR / CHART_FILES[cohort])


def in_days(offset: str) -> float:
    """A visit's date offset as a number of days before today."""
    found = re.match(r"\s*(-?\d+(?:\.\d+)?)\s*(day|week|month|year)", offset or "", re.I)
    return abs(float(found.group(1))) * DAYS_IN[found.group(2).lower()] if found else 0.0


def as_days(found: re.Match) -> float:
    """The interval a match states, in days."""
    count, unit = found.group(1), found.group(2)
    figure = (float(count) if count.replace(".", "", 1).isdigit()
              else float(IN_WORDS[count.lower()]))
    return figure * DAYS_IN[unit.lower()]


def every_interval_on_its_own_offset(cohort: str):
    """Yield each interval that equals its visit's own offset and no earlier visit's distance."""
    for mrn, series in the_charts(cohort).items():
        for event in series:
            own = in_days(event["metadata"]["date_offset"])
            if not own:
                continue
            gaps = [in_days(one["metadata"]["date_offset"]) - own for one in series
                    if in_days(one["metadata"]["date_offset"]) > own]
            # A chart is a window on a life. Where it holds no earlier visit, a recollection
            # of one is not checkable against it and stands, as PT000427's was left standing.
            if not gaps:
                continue
            for field, said in (((event.get("note") or {}).get("note")) or {}).items():
                if not isinstance(said, str):
                    continue
                for named in NAMES_AN_ENCOUNTER.finditer(said):
                    figure = JUST_A_FIGURE.search(named.group(0))
                    if not figure:
                        continue
                    stated = as_days(figure)
                    if abs(stated - own) > WHAT_A_ROUND_INTERVAL_ALLOWS * own:
                        continue
                    if any(abs(gap - stated) <= WHAT_A_ROUND_INTERVAL_ALLOWS * max(gap, stated)
                           for gap in gaps):
                        continue
                    yield f"{mrn} e{event['metadata']['event_index']}", field, named.group(0)


@pytest.mark.parametrize("cohort", sorted(CHART_FILES))
def test_no_interval_is_its_own_visits_offset(cohort):
    """Only the sentences named as left for a decision state their own visit's offset."""
    left = sorted({where for where, _field, _said in every_interval_on_its_own_offset(cohort)}
                  - LEFT_FOR_A_DECISION)
    assert left == [], "\n".join(left)


@pytest.mark.parametrize("cohort", sorted(CHART_FILES))
def test_the_guard_checks_a_population(cohort):
    """Notes do name an encounter with an interval, so the guard checks something."""
    found = [one for mrn, series in the_charts(cohort).items() for event in series
             for said in (((event.get("note") or {}).get("note")) or {}).values()
             if isinstance(said, str) for one in NAMES_AN_ENCOUNTER.finditer(said)]
    assert found


@pytest.mark.parametrize("row", [row for rows in AS_AN_INTERVAL_IS_COUNTED.values()
                                 for row in rows],
                         ids=lambda row: f"{row.mrn}-{row.at}-{row.field}")
def test_every_settled_interval_reads_as_the_record_counts_it(row):
    """The figure the record refutes is gone, and what replaces it is there."""
    cohort = "train" if row.mrn.startswith("PT") else "eval"
    event = next(one for one in the_charts(cohort)[row.mrn]
                 if one["metadata"]["event_index"] == row.at)
    said = event["note"]["note"][row.field]
    assert row.said not in said
    assert row.read_as in said
