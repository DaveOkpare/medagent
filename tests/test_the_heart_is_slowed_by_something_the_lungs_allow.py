"""No heart is slowed by something its own patient's lungs forbid.

Covers `let_the_heart_be_slowed_by_something_the_lungs_allow`, and carries both the invariant and
the exemption. A beta-blocker ordered for symptom control in a patient whose record shows a severe
or life-threatening asthma episode takes the calcium-channel blocker the guidelines name instead;
PT000118's nine orders stay, because hers treat chronic heart failure and persistent atrial
fibrillation, where the drug is disease-modifying and the airway disease her chart names is
obstructive.

The census of cardioselective beta-blockers in patients whose record merely mentions asthma is
recorded rather than driven to nought: all 42 are the agent the guidelines allow with care, and a
rule that refused them would be stricter than the guidance it came from.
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
from sampling.let_the_heart_be_slowed_by_something_the_lungs_allow import (
    AS_A_FAILING_HEART_IS_TREATED, AS_THE_PASSAGE_FOLLOWS, AS_THE_RATE_IS_CONTROLLED, CHART_FILES,
    NOTHING_AT_ALL, RECORD_FILES, controlled, followed, the_passage_holding, the_plan_item_at,
    the_visit_at)

THE_CHARTS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
              for cohort, filename in CHART_FILES.items()}
THE_RECORDS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
               for cohort, filename in RECORD_FILES.items()}
A_BETA_BLOCKER = re.compile(r"\b(?:propranolol|atenolol|bisoprolol|metoprolol|carvedilol|timolol|"
                            r"nadolol|sotalol|nebivolol)\b", re.I)
A_CARDIOSELECTIVE_ONE = re.compile(r"bisoprolol|metoprolol|atenolol|nebivolol", re.I)
ASTHMA = re.compile(r"asthma", re.I)
IT_WAS_SEVERE = re.compile(r"life.?threat|severe|status asthmaticus|respiratory failure", re.I)
# Cardioselective beta-blockers in a patient whose record mentions asthma at all, which the
# guidelines allow with care. A rule that refused these would be stricter than the guidance.
ALLOWED_WITH_CARE = 39
AN_ORDER_WORTH_TRUSTING = 10000
EVERY_ORDER = [(cohort, row) for cohort, rows in AS_THE_RATE_IS_CONTROLLED.items() for row in rows]
EVERY_PASSAGE = [(cohort, row) for cohort, rows in AS_THE_PASSAGE_FOLLOWS.items() for row in rows]


def it_names_asthma(cohort, mrn):
    """Whether a patient's own record names asthma, in their conditions or any diagnosis."""
    conditions = json.dumps(
        next((one.get("medical_conditions") for one in THE_RECORDS[cohort]
              if one["mrn_no"] == mrn), []), ensure_ascii=False)
    charted = " ".join(dx["name"] for event in THE_CHARTS[cohort].get(mrn) or []
                       for dx in event["metadata"].get("diagnoses") or [])
    return bool(ASTHMA.search(conditions) or ASTHMA.search(charted))


def when_the_asthma_was_severe(cohort, mrn):
    """How long ago the first severe or life-threatening asthma episode was, or `None`."""
    attacks = [days_ago(event["metadata"].get("date_offset"))
               for event in THE_CHARTS[cohort].get(mrn) or []
               for dx in event["metadata"].get("diagnoses") or []
               if ASTHMA.search(dx["name"])
               and (IT_WAS_SEVERE.search(dx["name"])
                    or IT_WAS_SEVERE.search(str(event["metadata"].get("severity"))))]
    return max(attacks) if attacks else None


def the_beta_blockers_of(cohort):
    """Every beta-blocker order of one cohort, with the patient and visit it sits in."""
    for mrn, events in THE_CHARTS[cohort].items():
        for event in events:
            for order in event.get("medications") or []:
                if A_BETA_BLOCKER.search(str(order.get("drug_name"))):
                    yield mrn, (event.get("metadata") or {}).get("event_index"), order


def test_the_audit_reads_the_orders_rather_than_finding_none():
    counted = sum(1 for cohort in THE_CHARTS for _, events in THE_CHARTS[cohort].items()
                  for event in events for _ in event.get("medications") or [])
    assert counted >= AN_ORDER_WORTH_TRUSTING


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_beta_blocker_is_ordered_for_symptoms_after_a_severe_asthma_attack(cohort):
    adrift = []
    for mrn, at, order in the_beta_blockers_of(cohort):
        if mrn == AS_A_FAILING_HEART_IS_TREATED:
            continue
        first = when_the_asthma_was_severe(cohort, mrn)
        if first is None:
            continue
        adrift.append((mrn, at, order.get("drug_name")))
    assert adrift == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_every_beta_blocker_left_in_an_asthmatic_is_cardioselective(cohort):
    loose = [(mrn, at, order.get("drug_name")) for mrn, at, order in the_beta_blockers_of(cohort)
             if it_names_asthma(cohort, mrn)
             and not A_CARDIOSELECTIVE_ONE.search(str(order.get("drug_name")))]
    assert loose == []


def test_the_census_of_beta_blockers_allowed_with_care_is_what_it_was_measured_to_be():
    counted = sum(1 for cohort in THE_CHARTS for mrn, _, _ in the_beta_blockers_of(cohort)
                  if it_names_asthma(cohort, mrn))
    assert counted == ALLOWED_WITH_CARE


def test_the_failing_heart_still_has_the_drug_it_was_exempted_for():
    """An exemption that has gone would make the invariant above quietly stricter."""
    held = [order.get("drug_name") for mrn, _, order in the_beta_blockers_of("train")
            if mrn == AS_A_FAILING_HEART_IS_TREATED]
    assert len(held) >= 5
    assert when_the_asthma_was_severe("train", AS_A_FAILING_HEART_IS_TREATED) is not None


@pytest.mark.parametrize("cohort, row", EVERY_ORDER, ids=lambda row: getattr(row, "mrn", row))
def test_every_measured_order_is_already_controlled(cohort, row):
    assert controlled(the_visit_at(THE_CHARTS[cohort][row.mrn], row.at), row) is False


@pytest.mark.parametrize("cohort, row", EVERY_ORDER, ids=lambda row: getattr(row, "mrn", row))
def test_every_replacement_is_a_drug_an_airway_allows(cohort, row):
    event = the_visit_at(THE_CHARTS[cohort][row.mrn], row.at)
    ordered = [order.get("drug_name") for order in event.get("medications") or []]
    assert row.was not in ordered
    if row.instead is None:
        return
    assert row.instead["drug_name"] in ordered
    assert not A_BETA_BLOCKER.search(row.instead["drug_name"])


def test_the_one_withdrawal_leaves_an_antianginal_behind():
    """EV000171 already takes amlodipine, so a second calcium-channel blocker is not the answer."""
    row = next(row for row in AS_THE_RATE_IS_CONTROLLED["eval"] if row.instead is None)
    event = the_visit_at(THE_CHARTS["eval"][row.mrn], row.at)
    ordered = " ".join(str(order.get("drug_name")) for order in event.get("medications") or [])
    assert "amlodipine" in ordered.lower()
    assert "trinitrate" in ordered.lower()


@pytest.mark.parametrize("cohort, row", EVERY_PASSAGE, ids=lambda row: getattr(row, "mrn", row))
def test_every_measured_passage_already_reads_the_new_way(cohort, row):
    event = the_visit_at(THE_CHARTS[cohort][row.mrn], row.at)
    record = next(one for one in THE_RECORDS[cohort] if one["mrn_no"] == row.mrn)
    assert followed(event, the_plan_item_at(record, row.at), row) is False


@pytest.mark.parametrize("cohort, row", EVERY_PASSAGE, ids=lambda row: getattr(row, "mrn", row))
def test_no_passage_of_a_changed_visit_still_names_the_drug_taken_out(cohort, row):
    event = the_visit_at(THE_CHARTS[cohort][row.mrn], row.at)
    record = next(one for one in THE_RECORDS[cohort] if one["mrn_no"] == row.mrn)
    holder, key = the_passage_holding(event, the_plan_item_at(record, row.at), row.where)
    written = json.dumps(holder.get(key), ensure_ascii=False)
    assert "bisoprolol" not in written.lower()
    assert "propranolol" not in written.lower()


def test_an_order_is_controlled_once_and_then_left_alone():
    row = AS_THE_RATE_IS_CONTROLLED["train"][0]
    event = {"medications": [{"drug_name": "carbimazole"}, {"drug_name": row.was}]}
    assert controlled(event, row) is True
    assert [one["drug_name"] for one in event["medications"]] == [
        "carbimazole", row.instead["drug_name"]]
    assert controlled(event, row) is False


def test_an_order_given_twice_is_refused():
    row = AS_THE_RATE_IS_CONTROLLED["train"][0]
    event = {"medications": [{"drug_name": row.was}, {"drug_name": row.was}]}
    with pytest.raises(ValueError, match="times, not once"):
        controlled(event, row)


def test_a_highlight_is_written_where_a_row_names_one():
    row = next(row for rows in AS_THE_PASSAGE_FOLLOWS.values() for row in rows
               if row.where.endswith("_highlights") and row.instead != NOTHING_AT_ALL)
    item = {"key_highlights": {row.where: ["aspirin 75 mg once daily", row.was]}}
    assert followed({}, item, row) is True
    assert item["key_highlights"][row.where] == ["aspirin 75 mg once daily", row.instead]
    assert followed({}, item, row) is False


def test_a_highlight_is_dropped_where_the_order_was_withdrawn():
    row = next(row for rows in AS_THE_PASSAGE_FOLLOWS.values() for row in rows
               if row.where.endswith("_highlights") and row.instead == NOTHING_AT_ALL)
    item = {"key_highlights": {row.where: [row.was, "aspirin 75 mg once daily"]}}
    assert followed({}, item, row) is True
    assert item["key_highlights"][row.where] == ["aspirin 75 mg once daily"]
    assert followed({}, item, row) is False
