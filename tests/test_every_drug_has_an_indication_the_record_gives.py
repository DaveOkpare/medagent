"""Every long-term drug has an indication its own record gives it.

Covers `let_every_drug_have_an_indication_the_record_gives`, and carries the invariant for the two
orders it withdrew: no visit of PT000463 gives levetiracetam, whose indication her notes deny twice
over, and no visit of PT001006 gives warfarin, whose indication neither of her visits names.

The five orders the same sweep flagged and left are named here with their reasons, because an
exemption that is not written down is a finding somebody will raise again.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_every_drug_have_an_indication_the_record_gives import (
    AS_THE_HIGHLIGHT_IS_DROPPED, AS_THE_ORDER_IS_WITHDRAWN, AS_THE_PASSAGE_FOLLOWS, CHART_FILES,
    NOTHING_AT_ALL, RECORD_FILES, dropped, followed, the_passage_holding, the_plan_item_at,
    the_visit_at, withdrawn)

THE_CHARTS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
              for cohort, filename in CHART_FILES.items()}
THE_RECORDS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
               for cohort, filename in RECORD_FILES.items()}
# What each drug this sweep reads is for, and the words the record writes that condition with.
WHAT_A_DRUG_IS_FOR = {
    "levetiracetam": r"epilep|seizure|convuls|haematoma|hematoma|head injury|eclamps",
    "warfarin": r"fibrillation|valve|thromb|embol|stroke|clot",
}
# The orders the same sweep flagged and left, and why each one is sound.
AS_AN_INDICATION_IS_IMPLIED = {
    ("EV000403", "levetiracetam"): "seizure prophylaxis after a traumatic extradural haematoma",
    ("PT000556", "levetiracetam"): "seizure prophylaxis after a traumatic extradural haematoma",
    ("PT001232", "metformin"): "antipsychotic-induced weight gain in schizophrenia",
    ("PT001258", "salbutamol"): "airflow obstruction in post-tuberculosis lung disease",
    ("EV000127", "insulin glargine"): "basal insulin for the type 2 diabetes his record now names,"
                                      " the only hypoglycaemic a filtration rate of 13 allows",
}
AN_ORDER_WORTH_TRUSTING = 10000
EVERY_ORDER = [(cohort, row) for cohort, rows in AS_THE_ORDER_IS_WITHDRAWN.items()
               for row in rows]
EVERY_PASSAGE = [(cohort, row) for cohort, rows in AS_THE_PASSAGE_FOLLOWS.items() for row in rows]
EVERY_HIGHLIGHT = [(cohort, row) for cohort, rows in AS_THE_HIGHLIGHT_IS_DROPPED.items()
                   for row in rows]


def everything_the_record_says(cohort, mrn):
    """Every word one patient's record holds: their conditions, diagnoses and notes."""
    written = [json.dumps(next((one.get("medical_conditions") for one in THE_RECORDS[cohort]
                                if one["mrn_no"] == mrn), []), ensure_ascii=False)]
    for event in THE_CHARTS[cohort].get(mrn) or []:
        written += [dx["name"] for dx in event["metadata"].get("diagnoses") or []]
        written += [str(one) for one in
                    (((event.get("note") or {}).get("note") or {}).values())]
    return " ".join(written)


def test_the_audit_reads_the_orders_rather_than_finding_none():
    counted = sum(1 for cohort in THE_CHARTS for events in THE_CHARTS[cohort].values()
                  for event in events for _ in event.get("medications") or [])
    assert counted >= AN_ORDER_WORTH_TRUSTING


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
@pytest.mark.parametrize("drug", sorted(WHAT_A_DRUG_IS_FOR))
def test_no_order_names_a_drug_nothing_in_the_record_explains(cohort, drug):
    adrift = []
    for mrn, events in THE_CHARTS[cohort].items():
        ordering = [event["metadata"]["event_index"] for event in events
                    for order in event.get("medications") or []
                    if str(order.get("drug_name")).lower().startswith(drug)]
        if not ordering or (mrn, drug) in AS_AN_INDICATION_IS_IMPLIED:
            continue
        if not re.search(WHAT_A_DRUG_IS_FOR[drug], everything_the_record_says(cohort, mrn), re.I):
            adrift.append((mrn, drug, ordering))
    assert adrift == []


@pytest.mark.parametrize("mrn, drug", sorted(AS_AN_INDICATION_IS_IMPLIED))
def test_every_order_left_alone_is_still_in_the_record(mrn, drug):
    """An exemption that has gone would make the invariant above quietly stricter."""
    for cohort in THE_CHARTS:
        if mrn not in THE_CHARTS[cohort]:
            continue
        ordered = [str(order.get("drug_name")).lower()
                   for event in THE_CHARTS[cohort][mrn]
                   for order in event.get("medications") or []]
        assert any(one.startswith(drug) for one in ordered), (mrn, drug)
        return
    raise AssertionError(f"{mrn} is in neither cohort")


@pytest.mark.parametrize("cohort, row", EVERY_ORDER, ids=lambda row: getattr(row, "mrn", row))
def test_every_measured_order_is_already_withdrawn(cohort, row):
    assert withdrawn(the_visit_at(THE_CHARTS[cohort][row.mrn], row.at), row) is False


def test_the_bipolar_record_denies_the_indication_its_levetiracetam_claimed():
    """The reading the withdrawal rests on: her own notes say she has never had a seizure."""
    written = everything_the_record_says("train", "PT000463")
    assert "No history of seizures" in written
    assert "denies vomiting of blood, visual disturbances, seizures" in written
    assert "seizure prophylaxis" not in written


def test_the_bipolar_record_still_treats_the_illness_it_is_about():
    """Quetiapine carries the maintenance, which is what quetiapine monotherapy is licensed for."""
    for at in sorted({row.at for row in AS_THE_ORDER_IS_WITHDRAWN["train"]
                      if row.mrn == "PT000463"}):
        event = the_visit_at(THE_CHARTS["train"]["PT000463"], at)
        ordered = " ".join(str(order.get("drug_name"))
                           for order in event.get("medications") or [])
        assert "quetiapine" in ordered.lower(), at


@pytest.mark.parametrize("cohort, row", EVERY_PASSAGE, ids=lambda row: getattr(row, "mrn", row))
def test_every_measured_passage_already_reads_the_new_way(cohort, row):
    event = the_visit_at(THE_CHARTS[cohort][row.mrn], row.at)
    record = next(one for one in THE_RECORDS[cohort] if one["mrn_no"] == row.mrn)
    assert followed(event, the_plan_item_at(record, row.at) or {}, row) is False


@pytest.mark.parametrize("cohort, row", EVERY_PASSAGE, ids=lambda row: getattr(row, "mrn", row))
def test_no_passage_of_a_changed_visit_still_names_the_withdrawn_order(cohort, row):
    event = the_visit_at(THE_CHARTS[cohort][row.mrn], row.at)
    record = next(one for one in THE_RECORDS[cohort] if one["mrn_no"] == row.mrn)
    holder, key = the_passage_holding(event, the_plan_item_at(record, row.at) or {}, row.where)
    written = str(holder.get(key) or "").lower()
    assert "levetiracetam" not in written
    assert "warfarin" not in written


@pytest.mark.parametrize("cohort, row", EVERY_HIGHLIGHT, ids=lambda row: row[0])
def test_every_measured_highlight_is_already_dropped(cohort, row):
    mrn, at, highlight = row
    record = next(one for one in THE_RECORDS[cohort] if one["mrn_no"] == mrn)
    item = the_plan_item_at(record, at)
    assert dropped(item, highlight) is False
    assert highlight not in ((item.get("key_highlights") or {})
                             .get("medication_highlights") or [])


def test_an_order_is_withdrawn_once_and_then_left_alone():
    row = AS_THE_ORDER_IS_WITHDRAWN["train"][0]
    event = {"medications": [{"drug_name": "quetiapine"}, {"drug_name": row.drug}]}
    assert withdrawn(event, row) is True
    assert event["medications"] == [{"drug_name": "quetiapine"}]
    assert withdrawn(event, row) is False


def test_an_order_given_twice_is_refused():
    row = AS_THE_ORDER_IS_WITHDRAWN["train"][0]
    event = {"medications": [{"drug_name": row.drug}, {"drug_name": row.drug}]}
    with pytest.raises(ValueError, match="times, not once"):
        withdrawn(event, row)


def test_a_numbered_plan_item_keeps_its_place():
    """Removing a numbered item would leave the list counting 1, 2, 4, so the item is replaced."""
    row = next(row for row in AS_THE_PASSAGE_FOLLOWS["train"]
               if row.where == "note.plan" and row.instead != NOTHING_AT_ALL
               and row.was.startswith("Continue levetiracetam"))
    event = {"note": {"note": {"plan": f"2. Continue quetiapine.\n3. {row.was}\n4. Review."}}}
    assert followed(event, {}, row) is True
    assert event["note"]["note"]["plan"] == (
        f"2. Continue quetiapine.\n3. {row.instead}\n4. Review.")


def test_a_passage_that_does_not_hold_the_old_words_is_refused():
    row = AS_THE_PASSAGE_FOLLOWS["train"][0]
    with pytest.raises(ValueError, match="times, not once"):
        followed({"note": {"note": {"plan": "nothing of the sort"}}}, {}, row)
