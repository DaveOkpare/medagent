"""A stay names a day of itself, and the audit reads every form the corpus writes one in.

Covers `let_a_stay_name_a_day_its_chart_holds` and the widened day matchers in
`audit_emr_detail`: the three causes behind the thirty-one stays reported as naming no day, the two
notes that genuinely named none, and the escaped-newline class left whole for its own pass.
"""

import functools
import importlib.util
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import read
from sampling.let_a_stay_name_a_day_its_chart_holds import (
    ACROSS_RECORDS,
    AS_THE_STAY_NAMES_ITS_DAYS,
    CHART_FILES,
    LITERAL_NEWLINES_LEFT,
    LITERAL_NEWLINES_SINCE_REPAIRED,
    OF_THOSE_ALREADY_SETTLED_BY_A_CHART,
    OF_THOSE_NAMING_A_DAY_IN_WORDS,
    OF_THOSE_NAMING_NO_DAY_AT_ALL,
    OF_THOSE_NAMING_ONE_BEHIND_AN_ESCAPED_NEWLINE,
    STAYS_THE_AUDIT_REPORTED,
    the_days_named,
    the_days_the_chart_numbers,
)

AN_ESCAPED_NEWLINE = chr(92) + "n"
ADMITTED = ("Inpatient Ward", "ICU / Intensive Care", "Surgical Inpatient Ward / Operating Room")
A_WARD_NOTE = ("ICU", "Inpatient", "Surgical")
A_ROW = pytest.mark.parametrize("row", AS_THE_STAY_NAMES_ITS_DAYS,
                                ids=[f"{row.mrn}-v{row.at}" for row in AS_THE_STAY_NAMES_ITS_DAYS])


@functools.lru_cache(maxsize=1)
def the_audit():
    """`audit_emr_detail` runs its sweep at import, so it is loaded once and read for its rules."""
    spec = importlib.util.spec_from_file_location(
        "the_emr_detail_audit", ROOT / "src" / "sampling" / "audit_emr_detail.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@functools.lru_cache(maxsize=2)
def the_charts(cohort):
    return read(ROOT / "src" / "data" / CHART_FILES[cohort])


def the_visit(row):
    return next(one for one in the_charts(row.cohort)[row.mrn]
                if (one.get("metadata") or {}).get("event_index") == row.at)


def every_admission():
    """Each admitted note of either cohort, with its prose."""
    for cohort in CHART_FILES:
        for mrn, events in the_charts(cohort).items():
            for event in events:
                kind = event["note"]["note_type"]
                if event["metadata"]["setting"] in ADMITTED or kind.startswith(A_WARD_NOTE):
                    filled = {key: str(value or "")
                              for key, value in (event["note"]["note"]).items()}
                    yield cohort, mrn, event, (filled.get("daily_notes", "")
                                               + filled.get("hospital_course_narrative", ""))


# ==========================================================================
# THE TWO THAT NAMED NO DAY
# ==========================================================================

@A_ROW
def test_each_note_now_names_the_days_its_row_writes(row):
    body = (the_visit(row).get("note") or {}).get("note") or {}
    assert str(body.get(row.field) or "").count(row.instead) == 1


@A_ROW
def test_each_day_named_is_a_day_the_chart_numbers(row):
    charted = the_days_the_chart_numbers(the_visit(row))
    named = {int(found.group(1)) for found in re.finditer(r"\bday\s*(\d{1,2})\b", row.instead,
                                                          re.I)}
    assert named
    assert named <= set(charted)


@A_ROW
def test_each_figure_named_is_one_the_chart_holds(row):
    """Only the saturations and the day numbers are quoted, and the chart holds both."""
    charted = {str(round_.get("vitals", {}).get("oxygen_saturation_pct"))
               for round_ in the_visit(row).get("observation_chart") or []}
    quoted = re.findall(r"saturation (?:was |of )?(\d{2}) %", row.instead)
    assert all(figure in charted for figure in quoted)


@A_ROW
def test_a_settled_note_is_not_written_twice(row):
    assert the_days_named(row, the_visit(row)) is False


def test_a_note_that_does_not_hold_the_clause_is_refused():
    row = AS_THE_STAY_NAMES_ITS_DAYS[0]
    with pytest.raises(ValueError, match="not once"):
        the_days_named(row, {"note": {"note": {row.field: "Something else entirely."}}})


def test_naming_a_day_the_chart_does_not_number_is_refused():
    row = AS_THE_STAY_NAMES_ITS_DAYS[0]
    event = {"note": {"note": {row.field: row.was}},
             "observation_chart": [{"day": 1}]}
    with pytest.raises(ValueError, match="does not number"):
        the_days_named(row, event)


# ==========================================================================
# THE CLASS, AND THE THREE READINGS BEHIND IT
# ==========================================================================

def test_no_admission_in_either_cohort_names_no_day():
    """What the audit reports, read back off the corpus through the audit's own matcher."""
    marker = the_audit().DAY_MARKER
    silent = [(cohort, mrn, event["metadata"]["event_index"])
              for cohort, mrn, event, prose in every_admission()
              if not marker.search(prose)]
    assert silent == []


def test_the_audit_reads_a_day_written_in_words():
    marker = the_audit().DAY_MARKER
    assert marker.search("On day one the patient arrived in severe pain")
    assert marker.search("attended the ward on the fourth postoperative day")
    assert marker.search("improvement by the second day")


def test_the_audit_still_reads_a_day_glued_to_an_escaped_newline():
    """The tolerance stays as a guard, though the corpus no longer holds the form.

    PT001343 walked day 2 to day 5 behind four of them; its days are now read off real breaks.
    """
    marker = the_audit().DAY_MARKER
    assert marker.search("responding to voice." + AN_ESCAPED_NEWLINE + "Day 2 (02:00)")
    event = next(one for one in the_charts("train")["PT001343"]
                 if one["metadata"]["event_index"] == 1)
    prose = event["note"]["note"]["daily_notes"]
    assert AN_ESCAPED_NEWLINE not in prose
    assert prose.count("\n") == 6
    assert the_audit().the_days_named_in(prose) == {2, 3, 4, 5}


def test_the_audit_still_reads_a_day_written_in_digits():
    assert the_audit().DAY_MARKER.search("Day 1: the patient was admitted")
    assert the_audit().the_days_named_in("Day 1 ... Day 3 ... day 5") == {1, 3, 5}


def test_a_duration_in_days_is_not_a_day_of_the_stay():
    """"two days of watery diarrhoea" is how long it had gone on, not a day of the admission."""
    assert the_audit().the_days_named_in("admitted with two days of watery diarrhoea") == set()


def test_the_three_causes_add_up_to_what_the_audit_reported():
    assert (OF_THOSE_NAMING_A_DAY_IN_WORDS
            + OF_THOSE_NAMING_ONE_BEHIND_AN_ESCAPED_NEWLINE
            + OF_THOSE_ALREADY_SETTLED_BY_A_CHART
            + OF_THOSE_NAMING_NO_DAY_AT_ALL == STAYS_THE_AUDIT_REPORTED)
    assert len(AS_THE_STAY_NAMES_ITS_DAYS) == OF_THOSE_NAMING_NO_DAY_AT_ALL


def test_no_note_prints_the_escape_for_a_newline_any_more():
    """The class this pass declined to half-repair, taken whole by the pass after it."""
    standing = 0
    records = set()
    for cohort in CHART_FILES:
        for mrn, events in the_charts(cohort).items():
            for event in events:
                for text in ((event.get("note") or {}).get("note") or {}).values():
                    if isinstance(text, str) and AN_ESCAPED_NEWLINE in text:
                        standing += text.count(AN_ESCAPED_NEWLINE)
                        records.add((cohort, mrn))
    assert standing == LITERAL_NEWLINES_LEFT
    assert records == set()
    assert LITERAL_NEWLINES_SINCE_REPAIRED == 1743 and ACROSS_RECORDS == 213


# ==========================================================================
# THE ARRIVAL A DISCHARGE SUMMARY STATES
# ==========================================================================

A_SUMMARY_STATING_ITS_ARRIVAL = (
    "Day 1 - Admission to the medical ward. Arrival observations: BP 117/76 mmHg, PR 75 bpm.",
    "Day 1 - Rania was admitted for review. Initial observations at 06:00 were BP 136/85 mmHg.",
    "Day 1 - Admitted with BP 117/76 mmHg.",
    "On arrival her blood pressure was 117/76 mmHg.",
)


@pytest.mark.parametrize("prose", A_SUMMARY_STATING_ITS_ARRIVAL)
def test_a_summary_stating_its_arrival_observations_is_read_as_stating_them(prose):
    """The two phrasings sit in the sentence after the one naming the day, which a pattern
    that cannot cross a full stop reads as naming nothing."""
    assert the_audit().ON_ARRIVAL.search(prose)


@pytest.mark.parametrize("prose", (
    "Day 1 - Admission to the medical ward. The patient was comfortable throughout.",
    "She improved steadily and went home well.",
))
def test_a_summary_that_states_no_arrival_figure_is_still_reported(prose):
    assert the_audit().ON_ARRIVAL.search(prose) is None


def test_every_discharge_summary_in_the_corpus_states_its_arrival():
    silent = [(cohort, mrn, event["metadata"]["event_index"])
              for cohort, mrn, event, prose in every_admission()
              if str(event["note"]["note_type"]).startswith("Hospital Discharge")
              and not the_audit().ON_ARRIVAL.search(prose)]
    assert silent == []
