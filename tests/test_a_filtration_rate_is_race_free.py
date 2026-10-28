"""No filtration rate this pass measured still carries the coefficient CKD-EPI 2021 removed.

Covers `let_a_filtration_rate_be_race_free`, and carries the reading it rests on: the corpus
computes its adult filtration rates with CKD-EPI 2021, so a rate that is the race-free answer
multiplied by 1.159 is the retired coefficient and not a rounding difference.

The 128 rates left for a corpus-level decision are counted here rather than asserted away, so the
figure in the report stays answerable to the corpus.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from data.derived_results import MICROMOLES_PER_MG_PER_DL, filtration_rate
from sampling.let_a_filtration_rate_be_race_free import (
    AS_THE_QUOTE_FOLLOWS, AS_THE_RATE_IS_RECOMPUTED, AS_THE_READING_FOLLOWS, CHART_FILES,
    THE_COEFFICIENT_THAT_WAS_REMOVED, WHERE_THE_VALUE_IS, recomputed, the_metric_at,
    the_quotes_followed, the_reading_followed, the_visit_at)

THE_CHARTS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
              for cohort, filename in CHART_FILES.items()}
THE_RECORDS = {"train": json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8")),
               "eval": json.loads((DATA_DIR / "patient_eval.json").read_text(encoding="utf-8"))}
A_FIGURE = re.compile(r"-?\d+(?:\.\d+)?")
A_CREATININE = re.compile(r"\bcreatinine\b", re.I)
A_FILTRATION_RATE = re.compile(r"\begfr\b|glomerular filtration", re.I)
DAYS_PER_YEAR = 365.25
WHEN_AN_ADULT_EQUATION_APPLIES = 18
# How close a recorded rate has to be to count as computed, and to count as race-adjusted.
WITHIN = 0.10
WITHIN_OF_THE_COEFFICIENT = 0.08
A_PAIR_WORTH_TRUSTING = 3000
# Nothing is left: every adult pair now reads what its own creatinine gives.
LEFT_FOR_A_DECISION = 0


def the_figure_in(written):
    """The number in a recorded reading, or `None` where it holds none."""
    found = A_FIGURE.search(str(written if written is not None else ""))
    return float(found.group(0)) if found else None


def the_age_at(event, age_now):
    """The patient's age on the day of one visit."""
    offset = str((event.get("metadata") or {}).get("date_offset") or "")
    counted = the_figure_in(offset) or 0.0
    if "month" in offset:
        counted *= 30.44
    elif "year" in offset:
        counted *= DAYS_PER_YEAR
    elif "week" in offset:
        counted *= 7
    return max(0.0, age_now + counted / DAYS_PER_YEAR)


def the_milligrams_in(metric):
    """A creatinine in milligrams per decilitre, read from wherever the unit is written."""
    figure = the_figure_in(metric.get(WHERE_THE_VALUE_IS))
    if figure is None:
        return None
    written = f"{metric.get(WHERE_THE_VALUE_IS)} {metric.get('name')}".lower()
    if "mg/d" in written:
        return figure
    return figure / MICROMOLES_PER_MG_PER_DL if "mol" in written else None


def the_pairs_of(cohort):
    """Every adult panel that states a creatinine and the rate computed from it."""
    by_record = {one["mrn_no"]: one for one in THE_RECORDS[cohort]}
    for mrn, events in THE_CHARTS[cohort].items():
        patient = by_record.get(mrn)
        if patient is None:
            continue
        for event in events:
            age = the_age_at(event, the_figure_in(patient.get("age")) or 0.0)
            if age < WHEN_AN_ADULT_EQUATION_APPLIES:
                continue
            for panel in event.get("lab_results") or []:
                metrics = panel.get("metrics") or []
                creatinines = [one for one in metrics
                               if A_CREATININE.search(str(one.get("name") or ""))
                               and "ratio" not in str(one.get("name")).lower()]
                rates = [one for one in metrics
                         if A_FILTRATION_RATE.search(str(one.get("name") or ""))]
                if not creatinines or len(creatinines) != len(rates):
                    continue
                for creatinine, rate in zip(creatinines, rates):
                    written = str(rate.get(WHERE_THE_VALUE_IS) or "")
                    milligrams = the_milligrams_in(creatinine)
                    recorded = the_figure_in(written)
                    if written.strip()[:1] in "<>" or milligrams is None or recorded is None:
                        continue
                    computed = filtration_rate(milligrams * MICROMOLES_PER_MG_PER_DL,
                                               age, patient.get("sex"))
                    if computed is None or (recorded >= 90 and computed >= 90):
                        continue
                    yield mrn, (event.get("metadata") or {}).get("event_index"), recorded, computed


def test_the_audit_reads_the_pairs_rather_than_finding_none():
    counted = sum(1 for cohort in THE_CHARTS for _ in the_pairs_of(cohort))
    assert counted >= A_PAIR_WORTH_TRUSTING


def test_every_adult_rate_is_the_one_its_own_creatinine_gives():
    adrift = [(mrn, at, recorded, round(computed))
              for cohort in THE_CHARTS for mrn, at, recorded, computed in the_pairs_of(cohort)
              if abs(computed - recorded) > max(3.0, WITHIN * computed)]
    assert adrift == []


def test_no_rate_still_carries_the_retired_coefficient():
    carried = []
    for cohort in THE_CHARTS:
        for mrn, at, recorded, computed in the_pairs_of(cohort):
            if abs(computed - recorded) <= max(3.0, WITHIN * computed):
                continue
            adjusted = computed * THE_COEFFICIENT_THAT_WAS_REMOVED
            if abs(adjusted - recorded) <= max(3.0, WITHIN_OF_THE_COEFFICIENT * adjusted):
                carried.append((mrn, at, recorded, round(computed)))
    assert len(carried) == LEFT_FOR_A_DECISION


@pytest.mark.parametrize("cohort", sorted(AS_THE_RATE_IS_RECOMPUTED))
def test_every_measured_rate_already_reads_the_race_free_one(cohort):
    chart = THE_CHARTS[cohort]
    assert all(recomputed(the_visit_at(chart.get(row.mrn) or [], row.at), row) is False
               for row in AS_THE_RATE_IS_RECOMPUTED[cohort])


@pytest.mark.parametrize("cohort", sorted(AS_THE_QUOTE_FOLLOWS))
def test_every_measured_quotation_already_cites_the_new_rate(cohort):
    chart = THE_CHARTS[cohort]
    grouped = {}
    for quote in AS_THE_QUOTE_FOLLOWS[cohort]:
        grouped.setdefault((quote.mrn, quote.at, quote.field), []).append(quote)
    for (mrn, at, _), rows in grouped.items():
        assert the_quotes_followed(the_visit_at(chart[mrn], at), tuple(rows)) == 0


@pytest.mark.parametrize("cohort", sorted(AS_THE_READING_FOLLOWS))
def test_every_clinical_reading_already_answers_to_the_new_rate(cohort):
    chart = THE_CHARTS[cohort]
    assert all(the_reading_followed(the_visit_at(chart[row.mrn], row.at), row) is False
               for row in AS_THE_READING_FOLLOWS[cohort])


def test_the_staged_patient_is_staged_where_her_own_first_visit_staged_her():
    """A rate of 82 is stage 2, and PT000054's visit 1 already read her that way."""
    assessment = (the_visit_at(THE_CHARTS["train"]["PT000054"], 2)["note"]["note"]["assessment"])
    assert "Chronic kidney disease, stage\u202f2" in assessment
    assert "stage\u202f1" not in assessment


def test_the_metformin_threshold_is_a_guideline_and_not_an_echo():
    plan = the_visit_at(THE_CHARTS["train"]["PT000200"], 11)["note"]["note"]["plan"]
    assert "eGFR >45" in plan
    assert "eGFR >38" not in plan


@pytest.mark.parametrize("cohort", sorted(AS_THE_RATE_IS_RECOMPUTED))
def test_every_measured_rate_now_agrees_with_its_own_creatinine(cohort):
    chart = THE_CHARTS[cohort]
    by_record = {one["mrn_no"]: one for one in THE_RECORDS[cohort]}
    for row in AS_THE_RATE_IS_RECOMPUTED[cohort]:
        event = the_visit_at(chart[row.mrn], row.at)
        metrics = (event.get("lab_results") or [])[row.panel].get("metrics") or []
        creatinines = [one for one in metrics
                       if A_CREATININE.search(str(one.get("name") or ""))
                       and "ratio" not in str(one.get("name")).lower()]
        rates = [one for one in metrics
                 if A_FILTRATION_RATE.search(str(one.get("name") or ""))]
        position = rates.index(the_metric_at(event, row.panel, row.metric))
        computed = filtration_rate(
            the_milligrams_in(creatinines[position]) * MICROMOLES_PER_MG_PER_DL,
            the_age_at(event, the_figure_in(by_record[row.mrn].get("age")) or 0.0),
            by_record[row.mrn].get("sex"))
        assert abs(computed - the_figure_in(row.instead)) <= 1


def test_every_measured_row_keeps_the_unit_the_record_spells():
    for rows in AS_THE_RATE_IS_RECOMPUTED.values():
        for row in rows:
            assert (row.was.replace(str(int(the_figure_in(row.was))), "", 1)
                    == row.instead.replace(str(int(the_figure_in(row.instead))), "", 1))


def test_a_rate_is_written_once_and_then_left_alone():
    row = AS_THE_RATE_IS_RECOMPUTED["train"][0]
    event = {"lab_results": [{} for _ in range(row.panel + 1)]}
    event["lab_results"][row.panel] = {
        "metrics": [{"name": "filler"} for _ in range(row.metric)]
        + [{"name": "eGFR", WHERE_THE_VALUE_IS: row.was}]}
    assert recomputed(event, row) is True
    assert the_metric_at(event, row.panel, row.metric)[WHERE_THE_VALUE_IS] == row.instead
    assert recomputed(event, row) is False


def test_a_metric_that_is_gone_is_refused():
    row = AS_THE_RATE_IS_RECOMPUTED["train"][0]
    with pytest.raises(ValueError, match="no metric"):
        recomputed({"lab_results": []}, row)


def test_a_rate_reading_neither_value_is_refused():
    row = AS_THE_RATE_IS_RECOMPUTED["train"][0]
    event = {"lab_results": [{} for _ in range(row.panel + 1)]}
    event["lab_results"][row.panel] = {
        "metrics": [{"name": "filler"} for _ in range(row.metric)]
        + [{"name": "eGFR", WHERE_THE_VALUE_IS: "7 mL/min/1.73m2"}]}
    with pytest.raises(ValueError, match="not"):
        recomputed(event, row)


def test_a_creatinine_states_its_unit_in_the_value_or_in_the_name():
    assert the_milligrams_in({"name": "Creatinine", WHERE_THE_VALUE_IS: "1.2 mg/dL"}) == 1.2
    assert the_milligrams_in({"name": "Creatinine (mg/dL)", WHERE_THE_VALUE_IS: "1.2"}) == 1.2
    assert the_milligrams_in(
        {"name": "Creatinine", WHERE_THE_VALUE_IS: "106 umol/L"}) == pytest.approx(1.199, abs=0.01)
    assert the_milligrams_in({"name": "Creatinine", WHERE_THE_VALUE_IS: "1.2"}) is None
