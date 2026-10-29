"""A note recalls only the visits its own chart holds.

Covers `let_a_note_recall_only_the_visits_its_chart_holds`: seventeen notes recalling a previous
admission with none earlier in the chart, sixteen of them settled, and the one record whose prose
cannot be settled without renumbering two visits.
"""

import json
import pathlib
import re

import pytest

from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.let_a_note_recall_only_the_visits_its_chart_holds import (
    AS_THE_CHART_HOLDS_IT,
    NOTES_RECALLING_AN_ADMISSION_THE_CHART_HAS_NOT,
    OF_THOSE_RECALLING_AN_EPISODE_THE_CHART_HAS_NOWHERE,
    OF_THOSE_RECALLING_AN_OUTPATIENT_VISIT_AS_AN_ADMISSION,
    OF_THOSE_RECALLING_THE_VISIT_THEY_ARE_WRITTEN_IN,
    PASSAGES_SETTLED,
    RECORDS_LEFT_FOR_A_PASS_OF_THEIR_OWN,
    THE_RECORD_LEFT_FOR_A_PASS_OF_ITS_OWN,
    the_note_of,
    the_passage_of,
    the_visit_at,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
CHART_FILES = ("emr.json", "emr_eval.json")
RECALLS_AN_ADMISSION = re.compile(
    r"previous admission|previous admissions|a prior admission|last admission|earlier admission",
    re.I)
A_BED = re.compile(r"inpatient|ward|intensive|icu|surgical", re.I)
A_CHART_WORTH_TRUSTING = 1900


def the_charts():
    """Every chart in either cohort, keyed by patient."""
    for chart_file in CHART_FILES:
        yield json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))


def days_ago(visit):
    """When one visit happened, in days before today."""
    return parse_date_offset_days_ago(
        str((visit.get("metadata") or {}).get("date_offset") or "")) or 0.0


def the_notes_recalling_an_admission_the_chart_has_not():
    """Each note recalling an admission with none earlier in its own chart."""
    for charts in the_charts():
        for mrn, events in charts.items():
            beds = [days_ago(visit) for visit in events
                    if A_BED.search(str((visit.get("metadata") or {}).get("setting") or ""))]
            for visit in events:
                when = days_ago(visit)
                if any(bed > when for bed in beds):
                    continue
                for field, written in the_note_of(visit).items():
                    if RECALLS_AN_ADMISSION.search(str(written)):
                        yield mrn, visit["metadata"]["event_index"], field


def test_the_audit_reads_the_charts_rather_than_finding_none():
    assert sum(len(charts) for charts in the_charts()) >= A_CHART_WORTH_TRUSTING


def test_no_note_recalls_an_admission_its_chart_does_not_hold():
    """The one this pass left is settled by `let_a_follow_up_come_after_the_admission_it_follows`."""
    left = sorted({mrn for mrn, _, _ in the_notes_recalling_an_admission_the_chart_has_not()})
    assert left == []


def test_every_row_has_been_applied_and_its_old_reading_is_gone():
    charts = {chart_file: json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
              for chart_file in CHART_FILES}
    for row in AS_THE_CHART_HOLDS_IT:
        events = next((holder[row.mrn] for holder in charts.values() if row.mrn in holder), None)
        assert events is not None, row.mrn
        visit = the_visit_at(events, row.index)
        assert visit is not None, (row.mrn, row.index)
        written = str(the_note_of(visit).get(row.field) or "")
        assert written, (row.mrn, row.index, row.field)
        assert row.was not in written, (row.mrn, row.index, row.field)
        if row.instead:
            assert row.instead in written, (row.mrn, row.index, row.field)
        assert row.reason


def test_the_concern_in_a_proxy_record_stays_with_the_person_who_brought_them():
    """His consultation is by an adult child, and his note gives the concern to the son."""
    charts = next(holder for holder in the_charts() if "PT000384" in holder)
    written = json.dumps(charts["PT000384"], ensure_ascii=False)
    assert "The son is concerned" in written
    assert "previous admission" not in written


def test_the_census_is_what_it_was_measured_to_be():
    assert PASSAGES_SETTLED == len(AS_THE_CHART_HOLDS_IT)
    assert NOTES_RECALLING_AN_ADMISSION_THE_CHART_HAS_NOT == (
        PASSAGES_SETTLED + RECORDS_LEFT_FOR_A_PASS_OF_THEIR_OWN)
    assert (OF_THOSE_RECALLING_AN_OUTPATIENT_VISIT_AS_AN_ADMISSION
            + OF_THOSE_RECALLING_AN_EPISODE_THE_CHART_HAS_NOWHERE
            + OF_THOSE_RECALLING_THE_VISIT_THEY_ARE_WRITTEN_IN) == 17
    assert RECORDS_LEFT_FOR_A_PASS_OF_THEIR_OWN == 1
    assert THE_RECORD_LEFT_FOR_A_PASS_OF_ITS_OWN == "PT000426"


def _row(**fields):
    class Row:
        """Just the fields the settler reads."""

    row = Row()
    for name, value in fields.items():
        setattr(row, name, value)
    return row


_A_VISIT = {"metadata": {"event_index": 1},
            "note": {"note": {"subjective": "She is unwell, much as at the last admission. Then "
                                            "she improved."}}}


def test_an_empty_replacement_takes_the_passage_out():
    visit = json.loads(json.dumps(_A_VISIT))
    assert the_passage_of(visit, _row(field="subjective",
                                      was=", much as at the last admission", instead=""))
    assert the_note_of(visit)["subjective"] == "She is unwell. Then she improved."


def test_a_passage_already_settled_is_left_alone():
    visit = json.loads(json.dumps(_A_VISIT))
    assert not the_passage_of(visit, _row(field="subjective", was="at a prior admission",
                                          instead="much as at the last admission"))


def test_a_field_the_note_does_not_hold_is_refused():
    visit = json.loads(json.dumps(_A_VISIT))
    assert not the_passage_of(visit, _row(field="plan", was="a", instead="b"))


@pytest.mark.parametrize("index", [2, 99])
def test_a_visit_the_chart_does_not_hold_is_not_found(index):
    assert the_visit_at([{"metadata": {"event_index": 1}}], index) is None
