"""No phrase outlives the patient it is about.

Covers `let_a_phrase_not_outlive_the_patient_it_is_about`, and carries the three invariants: in
neither cohort does a note or plan summary claim a symptom lasted longer than its patient has
lived, look back further than the birth, or call a complaint recurrent in somebody who has been
alive a fortnight.

The sweeps are narrow on purpose, and what they let past is named rather than assumed. A span can
be stated without being claimed to have passed -- a plan's "until 1 year of age", a course written
"for 7 days", a narrative "completing a total of 7 days of antimicrobial coverage" -- and a
negation like "no prior chronic illnesses" says the opposite of what the word it uses would suggest.
A span can also name who a piece of advice is for rather than how long anything lasted: "honey for
cough in those over 1 year" is in every upper respiratory summary. And PT000100's note says a reflux
has run "for the last two months" in a child of fifty-seven days, which is two months to the
nearest month and is left alone.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from sampling.let_a_phrase_not_outlive_the_patient_it_is_about import (
    AS_THE_PHRASE_IS_DATED, CHART_FILES, RECORD_FILES, WHERE_THE_PLAN_SUMS_IT_UP, dated,
    the_passage_holding, the_plan_item_at, the_visit_at)

THE_CHARTS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
              for cohort, filename in CHART_FILES.items()}
THE_RECORDS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
               for cohort, filename in RECORD_FILES.items()}
A_FIGURE = re.compile(r"-?\d+(?:\.\d+)?")
DAYS_IN = {"day": 1.0, "week": 7.0, "month": 30.44, "year": 365.25}
A_WORDED_NUMBER = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
                   "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "a": 1, "an": 1}
A_NUMBER = r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|a|an)"
A_UNIT = r"(day|week|month|year)"
A_SPACE = r"[\s  ‑-]*"
A_DURATION = re.compile(rf"\b{A_NUMBER}{A_SPACE}{A_UNIT}s?\s+(?:of|history|duration)\b"
                        rf"|\b(?:for|over|since|past|last)\s+(?:the\s+)?(?:past\s+|last\s+)?"
                        rf"{A_NUMBER}{A_SPACE}{A_UNIT}s?\b", re.I)
A_LOOK_BACK = re.compile(rf"\b{A_NUMBER}{A_SPACE}{A_UNIT}s?\s+"
                         rf"(?:ago|earlier|previously|before)\b", re.I)
A_PRIOR_EPISODE = re.compile(r"\b(?:recurrent|recurrence|previous episode|last episode|"
                             r"longstanding|long[‑-]standing|chronic)\b", re.I)
# A span stated without being claimed to have passed, which is not a duration at all.
IT_IS_STILL_TO_COME = re.compile(r"of age|of life|of (?:treatment|therapy|antibiotic|iron|follow|"
                                 r"supplement|exclusive|breastfeed|antimicrobial)", re.I)
IT_IS_DENIED = re.compile(r"\bno\b[^.;]{0,30}$", re.I)
# A plan says what is to be done next, so every span in one is still to come.
WHERE_A_SPAN_IS_PROSPECTIVE = ("plan",)
# A span that names who a piece of advice is for is an age criterion, not a duration: "honey for
# cough in those over 1 year" is the same sentence in every upper respiratory summary.
IT_NAMES_WHO_IT_IS_FOR = re.compile(r"\b(?:in those|in children|in infants|in adults|aged)\s*$",
                                    re.I)
WHEN_CHILDHOOD_IS_YOUNG_ENOUGH_TO_CHECK = 6 * 365.25
WHEN_A_HISTORY_IS_IMPOSSIBLE = 14
# Two months to the nearest month in a child of fifty-seven days.
WITHIN_ROUNDING = 7
A_PASSAGE_WORTH_TRUSTING = 2000
EVERY_ROW = [(cohort, row) for cohort, rows in AS_THE_PHRASE_IS_DATED.items() for row in rows]


def the_days_in(number, unit):
    """How many days a written span comes to."""
    number = number.lower()
    counted = float(number) if number.isdigit() else A_WORDED_NUMBER[number]
    return counted * DAYS_IN[unit.lower()]


def the_young_passages_of(cohort):
    """Every note field and plan summary of a patient under six, with the age at that visit."""
    chart = THE_CHARTS[cohort]
    for record in THE_RECORDS[cohort]:
        stated = A_FIGURE.search(str(record.get("age")))
        if stated is None:
            continue
        age_now = float(stated.group(0)) * 365.25
        for event in chart.get(record["mrn_no"]) or []:
            at = (event.get("metadata") or {}).get("event_index")
            back = days_ago((event.get("metadata") or {}).get("date_offset")) or 0.0
            age = max(0.0, age_now - back)
            if age > WHEN_CHILDHOOD_IS_YOUNG_ENOUGH_TO_CHECK:
                continue
            for field, written in ((event.get("note") or {}).get("note") or {}).items():
                yield record["mrn_no"], at, age, field, str(written)
            item = the_plan_item_at(record, at)
            if item is not None:
                yield (record["mrn_no"], at, age, WHERE_THE_PLAN_SUMS_IT_UP,
                       str(item.get("encounter_summary") or ""))


def test_the_audit_reads_the_passages_rather_than_finding_none():
    counted = sum(1 for cohort in THE_CHARTS for _ in the_young_passages_of(cohort))
    assert counted >= A_PASSAGE_WORTH_TRUSTING


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_duration_is_longer_than_its_patient_has_lived(cohort):
    adrift = []
    for mrn, at, age, field, written in the_young_passages_of(cohort):
        if field in WHERE_A_SPAN_IS_PROSPECTIVE:
            continue
        for found in A_DURATION.finditer(written):
            if IT_IS_STILL_TO_COME.search(found.group(0) + written[found.end():found.end() + 14]):
                continue
            if IT_NAMES_WHO_IT_IS_FOR.search(written[max(0, found.start() - 24):found.start()]):
                continue
            number = found.group(1) or found.group(3)
            unit = found.group(2) or found.group(4)
            if the_days_in(number, unit) > age + WITHIN_ROUNDING:
                adrift.append((mrn, at, round(age), field, found.group(0)))
    assert adrift == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_look_back_reaches_further_than_the_birth(cohort):
    adrift = []
    for mrn, at, age, field, written in the_young_passages_of(cohort):
        for found in A_LOOK_BACK.finditer(written):
            if the_days_in(found.group(1), found.group(2)) > age + WITHIN_ROUNDING:
                adrift.append((mrn, at, round(age), field, found.group(0)))
    assert adrift == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_nothing_is_recurrent_in_a_patient_alive_a_fortnight(cohort):
    adrift = []
    for mrn, at, age, field, written in the_young_passages_of(cohort):
        if age > WHEN_A_HISTORY_IS_IMPOSSIBLE:
            continue
        for found in A_PRIOR_EPISODE.finditer(written):
            if IT_IS_DENIED.search(written[max(0, found.start() - 30):found.start()]):
                continue
            adrift.append((mrn, at, round(age), field, found.group(0)))
    assert adrift == []


@pytest.mark.parametrize("cohort, row", EVERY_ROW, ids=lambda row: getattr(row, "mrn", row))
def test_every_measured_passage_already_reads_the_new_way(cohort, row):
    event = the_visit_at(THE_CHARTS[cohort][row.mrn], row.at)
    record = next(one for one in THE_RECORDS[cohort] if one["mrn_no"] == row.mrn)
    assert dated(event, the_plan_item_at(record, row.at), row) is False


@pytest.mark.parametrize("cohort, row", EVERY_ROW, ids=lambda row: getattr(row, "mrn", row))
def test_no_rewritten_span_is_longer_than_the_one_it_replaced(cohort, row):
    """A phrase that outlived its patient is shortened, never lengthened."""
    before = [the_days_in(found.group(1) or found.group(3), found.group(2) or found.group(4))
              for found in A_DURATION.finditer(row.was)]
    after = [the_days_in(found.group(1) or found.group(3), found.group(2) or found.group(4))
             for found in A_DURATION.finditer(row.instead)]
    if before and after:
        assert max(after) <= max(before)



def test_a_course_is_not_longer_than_the_stay_it_ran_in():
    """PT000426's five-day admission recorded ten days of gentamicin completed on its day five."""
    event = the_visit_at(THE_CHARTS["train"]["PT000426"], 3)
    narrative = event["note"]["note"]["hospital_course_narrative"]
    for found in re.finditer(rf"Completed {A_NUMBER}{A_SPACE}days of", narrative, re.I):
        assert the_days_in(found.group(1), "day") <= event["length_of_stay_days"]


def test_a_passage_is_written_once_and_then_left_alone():
    row = AS_THE_PHRASE_IS_DATED["train"][0]
    event = {"note": {"note": {row.field: f"a rash {row.was} now."}}}
    assert dated(event, {}, row) is True
    assert event["note"]["note"][row.field] == f"a rash {row.instead} now."
    assert dated(event, {}, row) is False


def test_the_plan_summary_is_written_where_a_row_names_it():
    row = next(row for row in AS_THE_PHRASE_IS_DATED["train"]
               if row.field == WHERE_THE_PLAN_SUMS_IT_UP)
    item = {"encounter_summary": f"seen in clinic, {row.was}, and well."}
    assert dated({}, item, row) is True
    assert row.instead in item["encounter_summary"]
    holder, key = the_passage_holding({}, item, WHERE_THE_PLAN_SUMS_IT_UP)
    assert holder is item and key == "encounter_summary"


def test_a_passage_that_does_not_hold_the_old_span_is_refused():
    row = AS_THE_PHRASE_IS_DATED["train"][0]
    with pytest.raises(ValueError, match="times, not once"):
        dated({"note": {"note": {row.field: "nothing of the sort"}}}, {}, row)
