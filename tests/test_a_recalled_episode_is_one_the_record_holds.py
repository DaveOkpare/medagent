"""A note's recalled episode is one the record it sits in holds.

A chart is a window, not a life, so a recollection dated before its first visit is not
checkable against it. One that lands inside the window is: of the 19 the detector reports,
14 name no drug at all ("a short course of antibiotics"), one lands exactly on the visit that
records it, and four were wrong.
"""

import json
import pathlib
import re

import pytest

from sampling.let_a_recalled_episode_be_one_the_record_holds import AS_AN_EPISODE_IS_RECALLED

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
THE_PATIENT_S_OWN_ACCOUNT = "subjective"
IN_WORDS = {word: number for number, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}
DAYS_IN = {"day": 1.0, "week": 7.0, "month": 30.4375, "year": 365.25}
HOW_LONG_AGO = re.compile(
    r"(?i)(\d+|" + "|".join(IN_WORDS) + r")[\s  ‑-]+(day|week|month|year)s?\s+ago")
A_COURSE_OF = re.compile(r"(?i)\bcourse(?:s)?\s+of\s+([a-z][a-z/]{5,25})")
# A course the note does not name a drug for says nothing a record can be read against.
NAMES_NO_DRUG = {"antibiotics", "antibiotic", "steroids", "steroid", "treatment", "therapy"}
# A recollection is dated in round words, and a visit's own offset is written in round months,
# so two readings of the same episode can sit a month and a half apart and mean the same one.
WHAT_A_ROUND_INTERVAL_ALLOWS_DAYS = 45.0
# `course of pulmonary tuberculosis treatment` names an illness where the pattern wants a drug.
AN_ILLNESS_NOT_A_DRUG = ("pulmonary",)


def the_charts(cohort: str) -> dict:
    """Read one cohort's records, keyed by MRN."""
    return json.loads((DATA_DIR / CHART_FILES[cohort]).read_text(encoding="utf-8"))


def in_days(offset: str) -> float:
    """Read a visit's date offset as a number of days before today."""
    found = re.match(r"\s*(-?\d+)\s*(day|week|month|year)", offset or "", re.I)
    return float(found.group(1)) * DAYS_IN[found.group(2).lower()] if found else 0.0


def as_a_figure(word: str) -> float:
    """Read an interval's count, which a note writes as a word as readily as a digit."""
    return float(word) if word.isdigit() else float(IN_WORDS[word.lower()])


def every_recollection_inside_its_window(cohort: str):
    """Yield each recalled named-drug course that its own chart is long enough to answer for."""
    for mrn, series in the_charts(cohort).items():
        where = {event["metadata"]["event_index"]: in_days(event["metadata"]["date_offset"])
                 for event in series}
        opens = min(where.values(), default=0.0)
        for event in series:
            at = event["metadata"]["event_index"]
            said = ((event.get("note") or {}).get("note") or {}).get(THE_PATIENT_S_OWN_ACCOUNT)
            if not isinstance(said, str):
                continue
            for found in A_COURSE_OF.finditer(said):
                drug = found.group(1).lower()
                when = HOW_LONG_AGO.search(said[found.end(): found.end() + 160])
                if drug in NAMES_NO_DRUG or drug.startswith(AN_ILLNESS_NOT_A_DRUG) or not when:
                    continue
                recalled = where[at] - as_a_figure(when.group(1)) * DAYS_IN[when.group(2).lower()]
                if recalled >= opens:
                    yield mrn, at, drug, when.group(0), recalled, series, where


@pytest.mark.parametrize("cohort", sorted(CHART_FILES))
def test_every_recalled_course_lands_on_a_visit_that_gave_that_drug(cohort):
    """Inside its own window, a record says what the patient was treated for and with."""
    unheld = []
    for mrn, at, drug, when, recalled, series, where in \
            every_recollection_inside_its_window(cohort):
        gave = [one["metadata"]["event_index"] for one in series
                if abs(where[one["metadata"]["event_index"]] - recalled)
                <= WHAT_A_ROUND_INTERVAL_ALLOWS_DAYS
                and any(drug in (order.get("drug_name") or "").lower()
                        for order in one.get("medications") or ())]
        if not gave:
            unheld.append(f"{mrn} e{at} recalls {drug} {when}, which no visit of its own gave")
    assert not unheld, "\n".join(unheld)


@pytest.mark.parametrize("cohort", sorted(CHART_FILES))
def test_the_guard_checks_a_population(cohort):
    """Recollections of a named course exist, so the guard above checks something."""
    assert any(True for _ in every_recollection_inside_its_window(cohort))


@pytest.mark.parametrize("row", [row for rows in AS_AN_EPISODE_IS_RECALLED.values()
                                 for row in rows],
                         ids=lambda row: f"{row.mrn}-{row.at}")
def test_every_settled_recollection_reads_as_the_record_settles_it(row):
    """The phrasing the record refutes is gone, and what replaces it is there."""
    cohort = "train" if row.mrn.startswith("PT") else "eval"
    event = next(one for one in the_charts(cohort)[row.mrn]
                 if one["metadata"]["event_index"] == row.at)
    said = event["note"]["note"][THE_PATIENT_S_OWN_ACCOUNT]
    assert row.said not in said
    assert row.read_as in said
