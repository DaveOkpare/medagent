"""The kidney's own rate governs the stage and the schedule written beside it.

Covers `let_the_kidneys_rate_govern_what_is_written_beside_it`. Two invariants: outside an acute injury, no passage names a
chronic kidney disease stage the filtration rate beside it puts the kidney outside, and no record's
stage labels improve over time, because a kidney does not recover a stage. An acute injury drops the
rate below the chronic band on purpose, and PT000173's figures belong to a pass of their own.

The morphine census is recorded rather than driven to nought. Thirty-two orders sit at a rate under
fifteen and twenty-two carry the renally reduced two to two and a half milligrams, which is what a
district hospital gives where the fentanyl the guidelines prefer is stocked twice in the whole
corpus. The three that were written at five milligrams six-hourly are the ones this pass changed.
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
from sampling.let_the_kidneys_rate_govern_what_is_written_beside_it import (
    AS_THE_PASSAGE_FOLLOWS, AS_THE_SCHEDULE_IS_READ, AS_THE_STAGE_IS_READ, CHART_FILES,
    WHEN_A_FAILING_KIDNEY_ALLOWS_AN_OPIOID, read_as_the_schedule, read_as_the_stage, the_stage_of,
    the_visit_at)

THE_CHARTS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
              for cohort, filename in CHART_FILES.items()}
A_FIGURE = re.compile(r"-?\d+(?:\.\d+)?")
A_FILTRATION_RATE = re.compile(r"glomerular|egfr", re.I)
# A chronic kidney disease stage named in prose. The qualifier matters: "stage 2 hypertension"
# stages a blood pressure, and "stage 1 AKI" an acute injury on its own three-point scale.
A_KIDNEY_STAGE = re.compile(
    r"(?:chronic kidney disease|\bCKD\b)[^.;]{0,30}?stage[\s  ]*([1-5])"
    r"|stage[\s  ]*([1-5])[\s  ]*(?:chronic kidney disease|\bCKD\b)", re.I)
A_MORPHINE = re.compile(r"\bmorphine\b", re.I)
# An acute injury drops the rate below the chronic band it is superimposed on, so a visit that
# names one is allowed to report a rate its stage label does not cover.
AN_ACUTE_INJURY = re.compile(r"acute kidney injury|\bAKI\b", re.I)
# PT000173's figures are owned by `let_the_kidney_stage_and_its_figures_agree`, which decided the
# labels are the record and wrote the creatinines to follow them.
AS_ANOTHER_PASS_OWNS_THE_FIGURES = "PT000173"
WHEN_A_KIDNEY_IS_FAILING = 15
# Orders at a failing rate that already carry the reduced schedule, which is what the record does
# instead of the fentanyl this corpus barely stocks.
ALREADY_REDUCED = 22
THE_MOST_A_FAILING_KIDNEY_IS_GIVEN = 2.5
A_RATE_WORTH_TRUSTING = 3000
EVERY_STAGE = [(cohort, row) for cohort, rows in AS_THE_STAGE_IS_READ.items() for row in rows]
EVERY_SCHEDULE = [(cohort, row) for cohort, rows in AS_THE_SCHEDULE_IS_READ.items()
                  for row in rows]


def the_rates_of(event):
    """Every filtration rate one visit reports."""
    return [float(A_FIGURE.search(str(metric.get("observed_value"))).group(0))
            for panel in event.get("lab_results") or []
            for metric in panel.get("metrics") or []
            if A_FILTRATION_RATE.search(str(metric.get("name")))
            and A_FIGURE.search(str(metric.get("observed_value")))]


def the_staged_visits_of(cohort):
    """Every visit naming a kidney stage, with the rates it reports and the stage it names."""
    for mrn, events in THE_CHARTS[cohort].items():
        for event in events:
            at = (event.get("metadata") or {}).get("event_index")
            written = " ".join(str(one) for one in
                               (((event.get("note") or {}).get("note") or {}).values()))
            written += " " + " ".join(dx["name"] for dx in
                                      event["metadata"].get("diagnoses") or [])
            named = {int(found.group(1) or found.group(2))
                     for found in A_KIDNEY_STAGE.finditer(written)}
            if named:
                yield mrn, at, named, the_rates_of(event), bool(AN_ACUTE_INJURY.search(written))


def test_the_audit_reads_the_rates_rather_than_finding_none():
    counted = sum(len(the_rates_of(event)) for cohort in THE_CHARTS
                  for events in THE_CHARTS[cohort].values() for event in events)
    assert counted >= A_RATE_WORTH_TRUSTING


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_passage_names_a_stage_the_rate_beside_it_denies(cohort):
    adrift = [(mrn, at, sorted(named), rates)
              for mrn, at, named, rates, injured in the_staged_visits_of(cohort)
              if rates and not injured and mrn != AS_ANOTHER_PASS_OWNS_THE_FIGURES
              and not named & {the_stage_of(rate) for rate in rates}]
    assert adrift == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_record_lets_its_kidney_recover_a_stage(cohort):
    """A stage is permanent, so the labels down a record can only hold or worsen."""
    staged = {}
    for mrn, at, named, _, _ in the_staged_visits_of(cohort):
        event = the_visit_at(THE_CHARTS[cohort][mrn], at)
        staged.setdefault(mrn, []).append(
            (days_ago(event["metadata"].get("date_offset")) or 0.0, max(named)))
    adrift = []
    for mrn, dated in staged.items():
        ordered = sorted(dated, reverse=True)
        for (older, worse), (newer, later) in zip(ordered, ordered[1:]):
            if later < worse:
                adrift.append((mrn, older, worse, newer, later))
    assert adrift == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_every_morphine_order_at_a_failing_rate_is_reduced_or_as_needed(cohort):
    adrift = []
    for mrn, events in THE_CHARTS[cohort].items():
        for event in events:
            rates = the_rates_of(event)
            if not rates or min(rates) >= WHEN_A_KIDNEY_IS_FAILING:
                continue
            for order in event.get("medications") or []:
                if not A_MORPHINE.search(str(order.get("drug_name"))):
                    continue
                reduced = (order.get("dosage") or 0) <= THE_MOST_A_FAILING_KIDNEY_IS_GIVEN
                as_needed = order.get("frequency") == WHEN_A_FAILING_KIDNEY_ALLOWS_AN_OPIOID
                if not reduced and not as_needed:
                    adrift.append((mrn, event["metadata"]["event_index"], order.get("dosage"),
                                   order.get("frequency"), min(rates)))
    assert adrift == []


def test_the_census_of_reduced_morphine_at_a_failing_rate_is_what_it_was_measured_to_be():
    counted = 0
    for cohort in THE_CHARTS:
        for events in THE_CHARTS[cohort].values():
            for event in events:
                rates = the_rates_of(event)
                if not rates or min(rates) >= WHEN_A_KIDNEY_IS_FAILING:
                    continue
                counted += sum(1 for order in event.get("medications") or []
                               if A_MORPHINE.search(str(order.get("drug_name")))
                               and (order.get("dosage") or 0)
                               <= THE_MOST_A_FAILING_KIDNEY_IS_GIVEN)
    assert counted == ALREADY_REDUCED


@pytest.mark.parametrize("cohort, row", EVERY_STAGE, ids=lambda row: getattr(row, "mrn", row))
def test_every_measured_stage_already_reads_the_band_its_rate_gives(cohort, row):
    assert read_as_the_stage(the_visit_at(THE_CHARTS[cohort][row.mrn], row.at), row) is False


@pytest.mark.parametrize("cohort, row", EVERY_SCHEDULE, ids=lambda row: getattr(row, "mrn", row))
def test_every_measured_order_already_reads_the_new_schedule(cohort, row):
    assert read_as_the_schedule(the_visit_at(THE_CHARTS[cohort][row.mrn], row.at), row) is False


@pytest.mark.parametrize("cohort, row", EVERY_SCHEDULE, ids=lambda row: getattr(row, "mrn", row))
def test_the_schedule_each_order_now_carries_is_the_one_its_own_note_describes(cohort, row):
    event = the_visit_at(THE_CHARTS[cohort][row.mrn], row.at)
    note = (event.get("note") or {}).get("note") or {}
    assert any("PRN" in str(written) or "as needed" in str(written) for written in note.values())
    assert all(order.get("frequency") == row.instead
               for order in event.get("medications") or [] if order.get("drug_name") == row.drug)


def test_no_passage_of_a_rescheduled_visit_still_calls_the_morphine_scheduled():
    for cohort, rows in AS_THE_PASSAGE_FOLLOWS.items():
        for row in rows:
            event = the_visit_at(THE_CHARTS[cohort][row.mrn], row.at)
            assert "scheduled morphine" not in str(event["note"]["note"][row.field])


def test_a_rate_falls_in_the_band_the_guideline_gives_it():
    assert the_stage_of(120) == 1
    assert the_stage_of(90) == 1
    assert the_stage_of(89) == 2
    assert the_stage_of(45) == 3
    assert the_stage_of(17) == 4
    assert the_stage_of(15) == 4
    assert the_stage_of(8) == 5


def test_a_blood_pressure_stage_is_not_read_as_a_kidney_stage():
    """PT000209's "stage 2 essential hypertension" beside 180/110 stages the pressure."""
    event = the_visit_at(THE_CHARTS["train"]["PT000209"], 1)
    written = event["note"]["note"]["assessment"]
    assert "stage\u202f2 essential hypertension" in written
    assert not A_KIDNEY_STAGE.search(written)


def test_a_stage_is_written_once_and_then_left_alone():
    row = AS_THE_STAGE_IS_READ["eval"][0]
    event = {"note": {"note": {row.field: f"4. {row.was} - stable."}}}
    assert read_as_the_stage(event, row) is True
    assert event["note"]["note"][row.field] == f"4. {row.instead} - stable."
    assert read_as_the_stage(event, row) is False


def test_an_order_for_a_drug_the_visit_does_not_give_is_refused():
    row = AS_THE_SCHEDULE_IS_READ["eval"][0]
    with pytest.raises(ValueError, match="does not order"):
        read_as_the_schedule({"medications": [{"drug_name": "paracetamol"}]}, row)
