"""An encounter summary dates the illness its own note dates.

Covers `let_a_summary_date_the_illness_its_note_dates`: thirteen summaries that disagreed with
their visit's note about how long the presenting complaint had run, and the three readings that
have to be taken away before a disagreement means anything.
"""

import pathlib
import re

import pytest

from data.corpus_files import read
from sampling.let_a_summary_date_the_illness_its_note_dates import AS_AN_ILLNESS_IS_DATED

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": ("emr.json", "patients.json"), "eval": ("emr_eval.json", "patient_eval.json")}
IN_WORDS = {word: number for number, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}
HOURS_IN = {"hour": 1.0, "day": 24.0, "week": 168.0, "month": 730.5, "year": 8766.0}
HOW_LONG = re.compile(
    r"(?i)(?:for|over)\s+(?:the\s+)?(?:past\s+|last\s+)?(\d+(?:\.\d+)?|" + "|".join(IN_WORDS) +
    r")[\s  ‑-]*(hour|day|week|month|year)s?")
# A full stop between two digits is a decimal point, not the end of the opening sentence.
A_SENTENCE_ENDS = re.compile(r"(?<!\d)\.(?!\d)")
# A duration written in round words is not a measurement, so "2 days" and "48 hours" are one
# claim and the guard allows the looser of two roundings a third again.
WHAT_A_ROUND_DURATION_ALLOWS = 1.35
# How long one episode runs, or how much of each day the illness takes, is not how long it has
# run: "rituals for 2 hours a day", "periods lasting seven days".
AN_EPISODE_LENGTH = re.compile(r"(?i)\blasting\b|\blast(?:s|ed)\b|\beach (?:period|episode)")
NOT_HOW_LONG_THE_ILLNESS_HAS_RUN = re.compile(
    r"(?i)\b(?:a|each|per)\s+(?:day|night|cycle|week|month|period)|\bdaily\b|\beach time\b")
# A duration beside a change verb says how long the illness has been getting worse. The hyphen
# class carries U+2011 as well as the plain one, because the corpus writes "re\u2011appeared"
# and a pattern spelling it with an ASCII hyphen reads PT000194's note as an onset.
A_CHANGE_NOT_AN_ONSET = re.compile(
    r"(?i)\b(?:increas\w+|worsen\w+|become|becoming|grown|enlarg\w+|progress\w+|deteriorat\w+|"
    r"remains|persist\w+|re[-\u2011]?appear\w+|intensif\w+|again|further|more)\b")
WHERE_A_NOTE_OPENS = ("subjective", "hospital_course_narrative", "daily_notes")
A_SYMPTOM_WORD = re.compile(r"[a-z]{5,}")
SAYS_NOTHING_ABOUT_A_SYMPTOM = frozenset(
    "patient reports presented presents brought attended arrived denies history there these "
    "their which other about since after before during while being would could should clinic "
    "centre hospital emergency department today yesterday weeks days hours months years woman "
    "women child children father mother accompanied complaining complains".split())
HOW_MANY_SYMPTOM_WORDS_MAKE_IT_THE_SAME_COMPLAINT = 3


def the_cohort(cohort: str):
    """Read one cohort's charts and the profiles that summarise them."""
    charts, records = (read(DATA_DIR / name)
                       for name in COHORTS[cohort])
    return charts, records


def the_opening(said: str):
    """The opening sentence's onset duration in hours and its symptom words, or `None`.

    Returns:
        `None` where the sentence dates nothing, or dates something other than an onset.
    """
    closes = A_SENTENCE_ENDS.search(said)
    opening = said[: closes.start() if closes else len(said)]
    found = HOW_LONG.search(opening)
    if not found or AN_EPISODE_LENGTH.search(opening) or A_CHANGE_NOT_AN_ONSET.search(opening):
        return None
    if NOT_HOW_LONG_THE_ILLNESS_HAS_RUN.search(opening[found.end(): found.end() + 24]):
        return None
    count = found.group(1)
    figure = (float(count) if count.replace(".", "", 1).isdigit()
              else float(IN_WORDS[count.lower()]))
    said_of = {word for word in A_SYMPTOM_WORD.findall(opening.lower())
               if word not in SAYS_NOTHING_ABOUT_A_SYMPTOM}
    return figure * HOURS_IN[found.group(2).lower()], said_of


def every_pair_dating_one_complaint(cohort: str):
    """Yield each summary and note opening that date the same presenting complaint."""
    charts, records = the_cohort(cohort)
    for one in records:
        for planned in one.get("expected_event_timeline") or ():
            said = planned.get("encounter_summary")
            event = next((each for each in charts.get(one["mrn_no"]) or ()
                          if each["metadata"]["event_index"] == planned.get("event_index")), None)
            if not isinstance(said, str) or event is None:
                continue
            body = (event.get("note") or {}).get("note") or {}
            written = next((body[field] for field in WHERE_A_NOTE_OPENS
                            if isinstance(body.get(field), str)), "")
            summarised, noted = the_opening(said), the_opening(written)
            if summarised is None or noted is None:
                continue
            if len(summarised[1] & noted[1]) < HOW_MANY_SYMPTOM_WORDS_MAKE_IT_THE_SAME_COMPLAINT:
                continue
            yield one["mrn_no"], planned["event_index"], summarised[0], noted[0]


@pytest.mark.parametrize("cohort", sorted(COHORTS))
def test_no_summary_dates_its_complaint_differently_from_its_note(cohort):
    """Where both openings date the same complaint, they date it the same."""
    crossed = [f"{mrn} e{at}: summary {summarised:g} h, note {noted:g} h"
               for mrn, at, summarised, noted in every_pair_dating_one_complaint(cohort)
               if min(summarised, noted) * WHAT_A_ROUND_DURATION_ALLOWS < max(summarised, noted)]
    assert not crossed, "\n".join(crossed)


@pytest.mark.parametrize("cohort", sorted(COHORTS))
def test_the_guard_checks_a_population(cohort):
    """Summaries and notes do date the same complaints, so the guard checks something."""
    assert any(True for _ in every_pair_dating_one_complaint(cohort))


@pytest.mark.parametrize("row", [row for rows in AS_AN_ILLNESS_IS_DATED.values()
                                 for row in rows],
                         ids=lambda row: f"{row.mrn}-{row.at}")
def test_every_settled_summary_reads_as_its_note_dates_it(row):
    """The duration the note refutes is gone and the one it states is there."""
    cohort = "train" if row.mrn.startswith("PT") else "eval"
    _charts, records = the_cohort(cohort)
    planned = next(one for one in next(each for each in records
                                       if each["mrn_no"] == row.mrn)["expected_event_timeline"]
                   if one["event_index"] == row.at)
    assert row.said not in planned["encounter_summary"]
    assert row.read_as in planned["encounter_summary"]
