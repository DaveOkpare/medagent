"""No note blames a lapse in a treatment its own patient is not on.

Covers `let_the_lapse_a_note_blames_be_one_its_patient_could_have`, and carries the invariant: a
passage blaming a missed, stopped or skipped insulin belongs to a patient the record puts on
insulin, either by an order of their own or by being recorded as a type 1 diabetic.

The five type 1 patients are named rather than asserted away. Insulin dependence is what their
diagnosis means, so a missed dose is the precipitant their ketoacidosis turns on, and the absent
outpatient prescription is a gap in the chart rather than a contradiction in it.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_the_lapse_a_note_blames_be_one_its_patient_could_have import (
    AS_INSULIN_DEPENDENCE_IS_RECORDED, AS_THE_LAPSE_IS_NAMED, CHART_FILES, RECORD_FILES,
    WHERE_THE_PLAN_SUMS_IT_UP, named, the_passage_holding, the_plan_item_at, the_visit_at)

THE_CHARTS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
              for cohort, filename in CHART_FILES.items()}
THE_RECORDS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
               for cohort, filename in RECORD_FILES.items()}
A_LAPSE_IN_INSULIN = re.compile(
    r"(?:missed|skipped|omitted|stopped taking|defaulted on|ran out of)(?:\s+\w+){0,3}?\s+insulin"
    r"|\binsulin\b(?:\s+\w+){0,2}\s+(?:missed|must never be stopped)", re.I)
AN_INSULIN_ORDER = re.compile(r"insulin", re.I)
AN_INFUSION = re.compile(r"infusion|soluble|\bIV\b", re.I)
A_TYPE_ONE = re.compile(r"type\s*1\s+diabet", re.I)
A_PASSAGE_WORTH_TRUSTING = 100
EVERY_ROW = [(cohort, row) for cohort, rows in AS_THE_LAPSE_IS_NAMED.items() for row in rows]


def the_passages_of(cohort):
    """Every note field and plan summary of one cohort, with the patient and visit it belongs to."""
    chart = THE_CHARTS[cohort]
    for record in THE_RECORDS[cohort]:
        mrn = record["mrn_no"]
        for event in chart.get(mrn) or []:
            at = (event.get("metadata") or {}).get("event_index")
            note = (event.get("note") or {}).get("note") or {}
            for field, written in note.items():
                yield mrn, at, f"note.{field}", str(written)
        for item in record.get("expected_event_timeline") or []:
            yield mrn, item["event_index"], "summary", str(item.get("encounter_summary") or "")


def it_is_on_insulin(cohort, mrn):
    """Whether the record puts one patient on insulin, by an order or by being type 1."""
    conditions = json.dumps(
        next((one.get("medical_conditions") for one in THE_RECORDS[cohort]
              if one["mrn_no"] == mrn), []), ensure_ascii=False)
    if A_TYPE_ONE.search(conditions):
        return True
    return any(AN_INSULIN_ORDER.search(str(order.get("drug_name")))
               and not AN_INFUSION.search(str(order.get("drug_name")))
               for event in THE_CHARTS[cohort].get(mrn) or []
               for order in event.get("medications") or [])


def test_the_audit_reads_the_passages_rather_than_finding_none():
    counted = sum(1 for cohort in THE_CHARTS for _, _, _, written in the_passages_of(cohort)
                  if AN_INSULIN_ORDER.search(written))
    assert counted >= A_PASSAGE_WORTH_TRUSTING


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_passage_blames_a_lapse_in_a_treatment_its_patient_is_not_on(cohort):
    adrift = [(mrn, at, field, found.group(0))
              for mrn, at, field, written in the_passages_of(cohort)
              for found in [A_LAPSE_IN_INSULIN.search(written)] if found
              and not it_is_on_insulin(cohort, mrn)]
    assert adrift == []


@pytest.mark.parametrize("mrn", AS_INSULIN_DEPENDENCE_IS_RECORDED)
def test_every_insulin_dependent_patient_is_still_recorded_as_one(mrn):
    """An exemption that has gone would make the invariant above quietly stricter."""
    assert it_is_on_insulin("train", mrn)


@pytest.mark.parametrize("mrn", AS_INSULIN_DEPENDENCE_IS_RECORDED)
def test_every_exempt_patient_still_blames_the_insulin_it_was_exempted_for(mrn):
    written = " ".join(w for m, _, _, w in the_passages_of("train") if m == mrn)
    assert A_LAPSE_IN_INSULIN.search(written)


@pytest.mark.parametrize("cohort, row", EVERY_ROW, ids=lambda row: getattr(row, "mrn", row))
def test_every_measured_passage_already_reads_the_new_way(cohort, row):
    event = the_visit_at(THE_CHARTS[cohort][row.mrn], row.at)
    record = next(one for one in THE_RECORDS[cohort] if one["mrn_no"] == row.mrn)
    item = the_plan_item_at(record, row.at)
    assert named(event, item, row) is False


@pytest.mark.parametrize("cohort, row", EVERY_ROW, ids=lambda row: getattr(row, "mrn", row))
def test_every_renamed_lapse_names_a_treatment_the_record_gives(cohort, row):
    """Metformin where the chart orders it, and the treatment in general where it orders none."""
    if "metformin" not in row.instead:
        return
    ordered = " ".join(str(order.get("drug_name"))
                       for event in THE_CHARTS[cohort][row.mrn]
                       for order in event.get("medications") or [])
    assert "metformin" in ordered.lower()


@pytest.mark.parametrize("cohort, row", EVERY_ROW, ids=lambda row: getattr(row, "mrn", row))
def test_no_renamed_passage_still_says_insulin_where_it_blamed_one(cohort, row):
    event = the_visit_at(THE_CHARTS[cohort][row.mrn], row.at)
    record = next(one for one in THE_RECORDS[cohort] if one["mrn_no"] == row.mrn)
    holder, key = the_passage_holding(event, the_plan_item_at(record, row.at), row.field)
    assert not A_LAPSE_IN_INSULIN.search(str(holder.get(key) or ""))


def test_the_admissions_own_infusion_is_still_in_the_chart():
    """The insulin that treated the ketoacidosis is not what the pass was about."""
    for cohort, rows in AS_THE_LAPSE_IS_NAMED.items():
        for row in rows:
            event = the_visit_at(THE_CHARTS[cohort][row.mrn], row.at)
            ordered = " ".join(str(order.get("drug_name"))
                               for order in event.get("medications") or [])
            assert "insulin" in ordered.lower(), (row.mrn, row.at)


def test_a_passage_is_written_once_and_then_left_alone():
    row = AS_THE_LAPSE_IS_NAMED["train"][0]
    event = {"note": {"note": {row.field: f"DKA {row.was} this week."}}}
    assert named(event, {}, row) is True
    assert event["note"]["note"][row.field] == f"DKA {row.instead} this week."
    assert named(event, {}, row) is False


def test_the_plan_summary_is_written_where_a_row_names_it():
    row = next(row for rows in AS_THE_LAPSE_IS_NAMED.values() for row in rows
               if row.field == WHERE_THE_PLAN_SUMS_IT_UP)
    item = {"encounter_summary": f"on arrival, {row.was} during illness"}
    assert named({}, item, row) is True
    assert row.instead in item["encounter_summary"]


def test_a_passage_that_does_not_blame_the_old_lapse_is_refused():
    row = AS_THE_LAPSE_IS_NAMED["train"][0]
    with pytest.raises(ValueError, match="times, not once"):
        named({"note": {"note": {row.field: "nothing of the sort"}}}, {}, row)
