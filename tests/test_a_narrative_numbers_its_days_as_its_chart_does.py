"""No hospital course narrative numbers a day its own chart does not have.

Covers `let_a_narrative_number_its_days_as_its_chart_does`, and carries the audit itself: in
neither cohort does a narrative label a day nought, and no narrative names a day of the stay that
the observation chart beside it has no rows for.

A day after the last charted one is not a fault, because that is the discharge morning: PT001375
"completed 5 days of inpatient care and was discharged in a stable condition on Day 6", and
EV000065's "Day 7 (outpatient continuation not required)" is a plan for after discharge.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_narrative_number_its_days_as_its_chart_does import (
    AS_THE_DAY_IS_NUMBERED, CHART_FILES, WHERE_THE_NARRATIVE_IS, numbered, the_visit_at)

THE_CHARTS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
              for cohort, filename in CHART_FILES.items()}
A_DAY = re.compile(r"\bDay[\s  ]*(\d{1,2})\b")
A_NARRATIVE_WORTH_TRUSTING = {"train": 700, "eval": 100}
# A day named as part of a treatment course is not a day of the stay. EV000065 completed a
# seven-day ceftriaxone course after a five-day admission, as an outpatient.
A_DAY_OF_A_COURSE = re.compile(
    r"(?:complet\w+|course|total of|continu\w+|outpatient|discharg\w+|follow[- ]?up)"
    r"[^.]{0,60}?\bDay[\s\u202f\u00a0]*(\d{1,2})\b", re.I)
THE_FIRST_DAY_OF_A_STAY = 1


def the_narratives_of(cohort):
    """Every hospital course narrative of one chart, with the days it names and the days charted."""
    for mrn, events in THE_CHARTS[cohort].items():
        for event in events:
            written = (((event.get("note") or {}).get("note") or {})
                       .get(WHERE_THE_NARRATIVE_IS))
            if not isinstance(written, str) or not written:
                continue
            named = ({int(day) for day in A_DAY.findall(written)}
                     - {int(day) for day in A_DAY_OF_A_COURSE.findall(written)})
            charted = {row.get("day") for row in event.get("observation_chart") or []
                       if isinstance(row.get("day"), int)}
            yield mrn, (event.get("metadata") or {}).get("event_index"), named, charted


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_audit_reads_the_narratives_rather_than_finding_none(cohort):
    counted = [one for one in the_narratives_of(cohort) if one[2]]
    assert len(counted) >= A_NARRATIVE_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_narrative_numbers_a_day_nought(cohort):
    counting_from_nought = [(mrn, at) for mrn, at, named, _ in the_narratives_of(cohort)
                            if min(named, default=THE_FIRST_DAY_OF_A_STAY)
                            < THE_FIRST_DAY_OF_A_STAY]
    assert counting_from_nought == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_narrative_names_a_day_before_its_chart_begins(cohort):
    early = [(mrn, at, sorted(named - charted)) for mrn, at, named, charted
             in the_narratives_of(cohort)
             if charted and {day for day in named if day < min(charted)}]
    assert early == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_narrative_names_a_day_more_than_one_past_its_chart(cohort):
    """One day past the last charted is the discharge morning; two is a day nobody observed."""
    late = [(mrn, at, sorted(named), sorted(charted)) for mrn, at, named, charted
            in the_narratives_of(cohort)
            if charted and named and max(named) > max(charted) + 1]
    assert late == []


@pytest.mark.parametrize("cohort", sorted(AS_THE_DAY_IS_NUMBERED))
def test_every_measured_narrative_already_numbers_its_own_days(cohort):
    chart = THE_CHARTS[cohort]
    assert all(numbered(the_visit_at(chart.get(row.mrn) or [], row.at), row) is False
               for row in AS_THE_DAY_IS_NUMBERED[cohort])


def test_a_day_of_a_treatment_course_is_not_a_day_of_the_stay():
    assert A_DAY_OF_A_COURSE.search(
        "Ceftriaxone 2 g IV once daily \u2013 completed Day 7 (outpatient continuation not "
        "required).")
    assert A_DAY_OF_A_COURSE.search("Day 3: the fever settled.") is None


def test_a_discharge_morning_after_the_last_charted_day_is_not_a_fault():
    """PT001375 completed five days of inpatient care and went home on the sixth morning."""
    assert A_DAY_OF_A_COURSE.search(
        "completed 5 days of inpatient care and was discharged in a stable condition on Day 6.")
    _, _, named, charted = next(
        one for one in the_narratives_of("train") if one[0] == "PT001375" and one[1] == 2)
    assert max(named) <= max(charted)


def test_a_heading_is_renumbered_once_and_then_left_alone():
    row = AS_THE_DAY_IS_NUMBERED["train"][0]
    event = {"note": {"note": {WHERE_THE_NARRATIVE_IS: f"{row.was} She arrived. Day 1: labs."}}}
    assert numbered(event, row) is True
    written = event["note"]["note"][WHERE_THE_NARRATIVE_IS]
    assert written.startswith(row.instead)
    assert written.endswith("Day 1: labs.")
    assert numbered(event, row) is False


def test_a_narrative_without_the_heading_is_refused():
    row = AS_THE_DAY_IS_NUMBERED["train"][0]
    with pytest.raises(ValueError, match="0 times"):
        numbered({"note": {"note": {WHERE_THE_NARRATIVE_IS: "Day 1: She arrived."}}}, row)


def test_a_heading_the_narrative_writes_twice_is_refused():
    """Renumbering only the first of two identical headings would leave the second behind."""
    row = AS_THE_DAY_IS_NUMBERED["train"][0]
    event = {"note": {"note": {WHERE_THE_NARRATIVE_IS: f"{row.was} a. {row.was} b."}}}
    with pytest.raises(ValueError, match="2 times"):
        numbered(event, row)


def test_a_visit_with_no_narrative_is_refused():
    row = AS_THE_DAY_IS_NUMBERED["train"][0]
    with pytest.raises(ValueError, match="0 times"):
        numbered({}, row)
