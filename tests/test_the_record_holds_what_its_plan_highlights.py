"""Every record holds the results, orders and studies its own plan highlights.

Covers `let_the_record_hold_what_its_plan_highlights`, and carries the invariant it established:
in neither cohort does a plan item highlight a result, an order, a study or a diagnosis its own
visit cannot account for. The audit that found them reads only the train cohort, so the invariant
here is asserted over both.

The seventeen routine counts are the only figures in the pass chosen rather than read off a note,
so each is checked twice over: against the range it is written against, and against the span its
own patient's other panels hold.

The two chest films highlighted as repeated through a stay are not in the pass: both stays record
them as lab panels, which `let_a_radiology_report_be_filed_as_a_study` relocates.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.audit_emr_content import check_key_highlights
from sampling.let_the_record_hold_what_its_plan_highlights import (
    AN_ORDER_IS_RECORDED, AS_A_COUNT_IS_RECORDED, AS_A_FIGURE_IS_RECOMPUTED,
    AS_A_HIGHLIGHT_IS_REWRITTEN, AS_A_PANEL_IS_RECORDED, AS_A_PASSAGE_IS_SETTLED,
    AS_AN_INDICATION_IS_SETTLED, CHART_FILES, NOTHING_AT_ALL, RECORD_FILES, indication_settled,
    it_is_outside, order_recorded, panel_recorded, recomputed, rewritten, settled, the_count_of,
    the_panel_at, the_plan_item_at, the_visit_at)

THE_CHARTS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
              for cohort, filename in CHART_FILES.items()}
THE_RECORDS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
               for cohort, filename in RECORD_FILES.items()}
A_FIGURE = re.compile(r"-?\d+(?:\.\d+)?")
A_RANGE = re.compile(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)")
A_HAEMOGLOBIN = re.compile(r"^(?!.*a1c).*h(?:ae|e)moglobin$", re.I)
A_PLAN_WORTH_TRUSTING = 5000
EVERY_COUNT = [(cohort, row) for cohort, rows in AS_A_COUNT_IS_RECORDED.items() for row in rows]


def the_figure_in(written):
    """The number in a recorded reading, or `None` where it holds none."""
    found = A_FIGURE.search(str(written if written is not None else ""))
    return float(found.group(0)) if found else None


def the_plans_of(cohort):
    """Every planned visit of one cohort, with the visit it was expanded into."""
    chart = THE_CHARTS[cohort]
    for record in THE_RECORDS[cohort]:
        events = chart.get(record["mrn_no"]) or []
        diagnoses = " ".join(dx["name"] for event in events
                             for dx in event["metadata"]["diagnoses"])
        for item in record.get("expected_event_timeline") or []:
            event = the_visit_at(events, item.get("event_index"))
            if event is not None:
                yield record["mrn_no"], item, event, diagnoses


def the_counts_her_own_record_holds(cohort, mrn, at):
    """Every haemoglobin a patient's other visits record, in grams per decilitre."""
    return [the_figure_in(metric["observed_value"])
            for event in THE_CHARTS[cohort][mrn]
            if event["metadata"]["event_index"] != at
            for panel in event.get("lab_results") or []
            for metric in panel.get("metrics") or []
            if A_HAEMOGLOBIN.match(str(metric.get("name") or ""))
            and "g/dL" in str(metric.get("observed_value"))]


def test_the_audit_reads_the_plans_rather_than_finding_none():
    counted = sum(1 for cohort in THE_CHARTS for _ in the_plans_of(cohort))
    assert counted >= A_PLAN_WORTH_TRUSTING


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_plan_highlights_what_its_own_visit_cannot_account_for(cohort):
    adrift = [(mrn, issue) for mrn, item, event, diagnoses in the_plans_of(cohort)
              for issue in check_key_highlights(item.get("key_highlights") or {}, event,
                                                diagnoses)]
    assert adrift == []


@pytest.mark.parametrize("cohort, row", EVERY_COUNT, ids=lambda row: getattr(row, "mrn", row))
def test_every_routine_count_is_flagged_by_the_range_it_is_read_against(cohort, row):
    """Two of the seventeen women are chronically anaemic, so the flag is read, not assumed."""
    low, high = (float(part) for part in A_RANGE.search(row.span).groups())
    inside = low <= the_figure_in(row.value) <= high
    assert the_count_of(row)["metrics"][0]["is_abnormal"] is not inside


@pytest.mark.parametrize("cohort, row", EVERY_COUNT, ids=lambda row: getattr(row, "mrn", row))
def test_every_routine_count_is_normal_for_its_range_or_normal_for_its_patient(cohort, row):
    """A figure chosen rather than read off a note is a reading of this woman or of any woman.

    Fifteen of the seventeen are a haemoglobin anybody could hold, inside the range the panel is
    written against. The two that are not are the chronically anaemic pair, and theirs sit inside
    the span their own other visits record.
    """
    figure = the_figure_in(row.value)
    hers = the_counts_her_own_record_holds(cohort, row.mrn, row.at)
    assert not it_is_outside(row.value, row.span) or min(hers) <= figure <= max(hers)


@pytest.mark.parametrize("cohort, row", EVERY_COUNT, ids=lambda row: getattr(row, "mrn", row))
def test_every_routine_count_is_the_only_one_its_own_review_runs(cohort, row):
    event = the_visit_at(THE_CHARTS[cohort][row.mrn], row.at)
    counts = [metric for panel in event.get("lab_results") or []
              for metric in panel.get("metrics") or []
              if A_HAEMOGLOBIN.match(str(metric.get("name") or ""))]
    assert [metric["observed_value"] for metric in counts] == [row.value]


@pytest.mark.parametrize("cohort, row", EVERY_COUNT, ids=lambda row: getattr(row, "mrn", row))
def test_an_anaemic_womans_highlight_does_not_call_her_count_normal(cohort, row):
    """A chronically anaemic patient cannot be highlighted as having a normal haemoglobin."""
    item = the_plan_item_at(
        next(one for one in THE_RECORDS[cohort] if one["mrn_no"] == row.mrn), row.at)
    highlights = " ".join((item.get("key_highlights") or {}).get("lab_highlights") or [])
    if the_count_of(row)["metrics"][0]["is_abnormal"]:
        assert "within normal limits" not in highlights


@pytest.mark.parametrize("cohort", sorted(AS_A_COUNT_IS_RECORDED))
def test_every_measured_count_is_already_recorded(cohort):
    chart = THE_CHARTS[cohort]
    assert all(panel_recorded(the_visit_at(chart[row.mrn], row.at), the_count_of(row)) is False
               for row in AS_A_COUNT_IS_RECORDED[cohort])


@pytest.mark.parametrize("cohort", sorted(AS_A_PANEL_IS_RECORDED))
def test_every_measured_panel_is_already_recorded(cohort):
    chart = THE_CHARTS[cohort]
    assert all(panel_recorded(the_visit_at(chart[row.mrn], row.at), row.panel) is False
               for row in AS_A_PANEL_IS_RECORDED[cohort])


@pytest.mark.parametrize("cohort", sorted(AN_ORDER_IS_RECORDED))
def test_every_measured_order_is_already_recorded(cohort):
    chart = THE_CHARTS[cohort]
    assert all(order_recorded(the_visit_at(chart[row.mrn], row.at), row.order) is False
               for row in AN_ORDER_IS_RECORDED[cohort])


@pytest.mark.parametrize("cohort", sorted(AS_A_PASSAGE_IS_SETTLED))
def test_every_measured_passage_already_reads_the_new_way(cohort):
    chart = THE_CHARTS[cohort]
    assert all(settled(the_visit_at(chart[row.mrn], row.at), row) is False
               for row in AS_A_PASSAGE_IS_SETTLED[cohort])


@pytest.mark.parametrize("cohort", sorted(AS_AN_INDICATION_IS_SETTLED))
def test_every_measured_indication_already_reads_the_new_way(cohort):
    chart = THE_CHARTS[cohort]
    assert all(indication_settled(the_visit_at(chart[row.mrn], row.at), row) is False
               for row in AS_AN_INDICATION_IS_SETTLED[cohort])


@pytest.mark.parametrize("cohort", sorted(AS_A_FIGURE_IS_RECOMPUTED))
def test_every_measured_figure_already_reads_the_new_one(cohort):
    chart = THE_CHARTS[cohort]
    assert all(recomputed(the_visit_at(chart[row.mrn], row.at), row) is False
               for row in AS_A_FIGURE_IS_RECOMPUTED[cohort])


@pytest.mark.parametrize("cohort", sorted(AS_A_HIGHLIGHT_IS_REWRITTEN))
def test_every_measured_highlight_already_reads_the_new_way(cohort):
    by_record = {record["mrn_no"]: record for record in THE_RECORDS[cohort]}
    for row in AS_A_HIGHLIGHT_IS_REWRITTEN[cohort]:
        item = the_plan_item_at(by_record[row.mrn], row.at)
        assert rewritten(item, row) is False
        written = (item.get("key_highlights") or {}).get(row.kind) or []
        assert row.was not in written
        if row.instead != NOTHING_AT_ALL:
            assert row.instead in written


@pytest.mark.parametrize("row", [row for row in AS_A_HIGHLIGHT_IS_REWRITTEN["train"]
                                 if "hydralazine" in row.instead], ids=lambda row: row.mrn)
def test_every_hypertensive_emergency_highlights_the_drug_it_was_given(row):
    """The order and the note's own plan both say hydralazine, which is why the highlight does."""
    event = the_visit_at(THE_CHARTS["train"][row.mrn], row.at)
    ordered = " ".join(order["drug_name"] for order in event.get("medications") or [])
    assert "hydralazine" in ordered.lower()
    assert "hydralazine" in str(((event.get("note") or {}).get("note") or {}).get("plan")).lower()
    assert "labetalol" not in ordered.lower()


def test_the_iodine_is_ordered_and_written_into_the_plan_it_follows():
    """Iodine blocks hormone release only after the thionamide, so the order needs its own line."""
    event = the_visit_at(THE_CHARTS["train"]["PT000815"], 1)
    plan = event["note"]["note"]["plan"]
    assert plan.index("propylthiouracil") < plan.index("Lugol")
    assert plan.index("Lugol") < plan.index("propranolol")
    assert any("Lugol" in order["drug_name"] for order in event["medications"])


def test_the_envenomation_now_reads_the_coagulopathy_its_own_note_describes():
    event = the_visit_at(THE_CHARTS["train"]["PT001162"], 1)
    screen = the_panel_at(event, 1)
    assert "markedly prolonged" in event["note"]["note"]["objective"]
    assert the_figure_in(screen["metrics"][1]["observed_value"]) > 3
    assert screen["metrics"][1]["is_abnormal"] is True


def test_a_dysmenorrhoea_with_chronic_kidney_disease_is_not_argued_from_an_nsaid():
    event = the_visit_at(THE_CHARTS["train"]["PT000185"], 15)
    assert "NSAID" not in event["note"]["note"]["plan"]
    assert "NSAID" not in the_panel_at(event, 0)["indication"]
    assert "paracetamol" in event["note"]["note"]["plan"]


def test_a_reading_is_read_against_the_range_beside_it():
    assert it_is_outside("9.0 g/dL", "11.5-16.5 g/dL") is True
    assert it_is_outside("11.5 g/dL", "11.5-16.5 g/dL") is False
    assert it_is_outside("16.5 g/dL", "11.5-16.5 g/dL") is False
    with pytest.raises(ValueError, match="Cannot read"):
        it_is_outside("9.0 g/dL", "Not stated")


def test_a_panel_is_recorded_once_and_then_left_alone():
    event = {}
    panel = {"panel_name": "Serum Ammonia", "metrics": []}
    assert panel_recorded(event, panel) is True
    assert event["lab_results"] == [panel]
    assert panel_recorded(event, panel) is False
    assert len(event["lab_results"]) == 1


def test_an_order_for_a_drug_already_given_is_refused():
    event = {"medications": [{"drug_name": "normal saline"}]}
    assert order_recorded(event, {"drug_name": "normal saline", "dosage": 500.0}) is False
    assert event["medications"] == [{"drug_name": "normal saline"}]


def test_a_highlight_is_dropped_and_then_left_alone():
    row = next(row for row in AS_A_HIGHLIGHT_IS_REWRITTEN["train"]
               if row.instead == NOTHING_AT_ALL)
    item = {"key_highlights": {row.kind: ["something else", row.was]}}
    assert rewritten(item, row) is True
    assert item["key_highlights"][row.kind] == ["something else"]
    assert rewritten(item, row) is False


def test_a_highlight_written_twice_is_refused():
    row = AS_A_HIGHLIGHT_IS_REWRITTEN["train"][0]
    item = {"key_highlights": {row.kind: [row.was, row.was]}}
    with pytest.raises(ValueError, match="times, not once"):
        rewritten(item, row)


def test_a_passage_that_does_not_read_the_old_way_is_refused():
    row = AS_A_PASSAGE_IS_SETTLED["train"][0]
    with pytest.raises(ValueError, match="times, not once"):
        settled({"note": {"note": {row.field: "nothing of the sort"}}}, row)


def test_a_panel_that_is_gone_is_refused():
    row = AS_A_FIGURE_IS_RECOMPUTED["train"][0]
    with pytest.raises(ValueError, match="no panel"):
        recomputed({"lab_results": []}, row)
