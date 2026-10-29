"""Every number in a note holds an item.

Covers `let_every_number_in_a_note_hold_an_item`: the forty-six note fields that stopped on a bare
ordinal, the eighty-three numbers in the middle of a field whose whole content was the next
number, and the one item the record recovers.
"""

import json
import pathlib

import pytest

from sampling.let_every_number_in_a_note_hold_an_item import (
    AN_ITEMS_NUMBER,
    AS_THE_ITEM_SHOULD_READ,
    FIELDS_THEY_SIT_IN,
    FIELDS_THE_CLOSING_WOULD_LEAVE_BLANK,
    FIELDS_OPENING_ON_AN_UNMARKED_ORDINAL,
    ITEMS_THE_RECORD_RECOVERS,
    NUMBERS_DROPPED,
    NUMBERS_HOLDING_NO_ITEM,
    NUMBERS_THE_RECORD_RECOVERS,
    OF_THE_FIELDS_AN_ASSESSMENT,
    OF_THE_FIELDS_A_HOSPITAL_COURSE_NARRATIVE,
    OF_THE_FIELDS_A_PLAN,
    OF_THE_FIELDS_A_POST_DISCHARGE_PLAN,
    OF_THOSE_AT_THE_END_OF_A_FIELD,
    OF_THOSE_IN_THE_MIDDLE,
    RECORDS_THEY_SIT_IN,
    holds_a_number_with_no_item,
    the_note_of,
    the_numbering_settled,
    the_visit_at,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
CHART_FILES = ("emr.json", "emr_eval.json")
A_CHART_WORTH_TRUSTING = 1900


def the_charts():
    """Every chart in either cohort, keyed by patient."""
    for chart_file in CHART_FILES:
        yield json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))


def the_fields_holding_a_number_with_no_item():
    """Each note field that still numbers an item it does not hold."""
    for charts in the_charts():
        for mrn, events in charts.items():
            for visit in events:
                for field, written in the_note_of(visit).items():
                    if isinstance(written, str) and holds_a_number_with_no_item(written):
                        yield mrn, visit["metadata"]["event_index"], field


def test_the_audit_reads_the_charts_rather_than_finding_none():
    assert sum(len(charts) for charts in the_charts()) >= A_CHART_WORTH_TRUSTING


def test_no_note_field_numbers_an_item_it_does_not_hold():
    assert sorted(the_fields_holding_a_number_with_no_item()) == []


def test_the_census_the_docstring_states_adds_up():
    assert OF_THOSE_AT_THE_END_OF_A_FIELD + OF_THOSE_IN_THE_MIDDLE == NUMBERS_HOLDING_NO_ITEM
    assert (OF_THE_FIELDS_AN_ASSESSMENT + OF_THE_FIELDS_A_PLAN
            + OF_THE_FIELDS_A_POST_DISCHARGE_PLAN
            + OF_THE_FIELDS_A_HOSPITAL_COURSE_NARRATIVE == FIELDS_THEY_SIT_IN)
    assert NUMBERS_THE_RECORD_RECOVERS + NUMBERS_DROPPED == NUMBERS_HOLDING_NO_ITEM
    assert RECORDS_THEY_SIT_IN < FIELDS_THEY_SIT_IN < NUMBERS_HOLDING_NO_ITEM
    assert FIELDS_THE_CLOSING_WOULD_LEAVE_BLANK == 1
    assert FIELDS_OPENING_ON_AN_UNMARKED_ORDINAL >= 1


def test_every_item_the_record_recovers_is_written():
    assert len(AS_THE_ITEM_SHOULD_READ) == ITEMS_THE_RECORD_RECOVERS
    charts = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    for row in AS_THE_ITEM_SHOULD_READ:
        visit = the_visit_at(charts.get(row.mrn), row.index)
        assert row.instead in str(the_note_of(visit).get(row.field) or "")


def test_every_recovered_item_names_a_diagnosis_its_own_visit_codes():
    """Each written item is the visit's own coded diagnosis, not an invention."""
    charts = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    for row in AS_THE_ITEM_SHOULD_READ:
        visit = the_visit_at(charts.get(row.mrn), row.index)
        coded = " ".join(str(one.get("name") or "")
                         for one in (visit.get("metadata") or {}).get("diagnoses") or []).lower()
        written = str(the_note_of(visit).get(row.field) or "").lower()
        assert any(word in coded and word in written
                   for word in ("diabetes", "meningitis"))


def test_the_field_the_closing_would_have_left_blank_is_not_blank():
    charts = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    blank = [row for row in AS_THE_ITEM_SHOULD_READ
             if not row.was.replace(".", "").replace(" ", "").isalpha()
             and row.was.strip().replace(".", "").replace(" ", "").isdigit()]
    assert len(blank) == FIELDS_THE_CLOSING_WOULD_LEAVE_BLANK
    for row in blank:
        visit = the_visit_at(charts.get(row.mrn), row.index)
        assert str(the_note_of(visit).get(row.field) or "").strip()
        assert the_numbering_settled(row.was).strip() == ""


@pytest.mark.parametrize("written,settled", [
    ("1. Airway secured. 2.", "1. Airway secured."),
    ("1. Airway secured.\n2.", "1. Airway secured."),
    ("1. One thing. 2. Another. 3.", "1. One thing. 2. Another."),
    ("1. Two left behind. 2.\n3.", "1. Two left behind."),
    ("1. 2. Recovery uncomplicated. 3. 4. Bacteraemia.",
     "1. Recovery uncomplicated. 2. Bacteraemia."),
    ("1. Airway secured. 2. 3. Antibiotics given. 4.",
     "1. Airway secured. 2. Antibiotics given."),
    ("Investigations:\n1. 2. Lipid profile. 3. ECG.", "Investigations:\n1. Lipid profile. 2. ECG."),
])
def test_an_empty_numbered_item_is_dropped_and_the_numbering_closes_over_it(written, settled):
    assert the_numbering_settled(written) == settled


@pytest.mark.parametrize("written", [
    "Potassium 5.1.",
    "1. Airway secured.",
    "1. Airway secured. 2. Antibiotics given.",
    "Review in 4 weeks.",
    "",
])
def test_a_field_whose_numbers_all_hold_an_item_is_left_alone(written):
    assert the_numbering_settled(written) == written
    assert not holds_a_number_with_no_item(written)


def test_a_decimal_in_the_prose_is_not_an_items_number():
    assert [found.group(1) for found in AN_ITEMS_NUMBER.finditer("Potassium 5.1 mmol/L.")] == []
