"""No sample is dated past the stay it was drawn in.

Covers `let_a_sample_be_drawn_on_a_day_of_the_stay`, and carries the audit itself: in neither
cohort is a panel or an imaging study dated later than the last day of the stay its visit says it
ran for, which is one day past the nights -- a stay of N nights discharges on the morning of day
N+1, and eighteen pre-discharge samples are drawn then.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_sample_be_drawn_on_a_day_of_the_stay import (
    AS_THE_SAMPLE_IS_DATED, COHORT_FILES, dated, the_last_day_charted, the_visit_at)

THE_CHARTS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
              for cohort, filename in COHORT_FILES.items()}
A_DATED_SAMPLE_WORTH_TRUSTING = {"train": 400, "eval": 100}
# A sample may be drawn on the morning after the last night, which is the stay's own last day.
A_DAY_AFTER_THE_LAST_NIGHT = 1


def the_dated_samples_of(cohort):
    """Every panel and study carrying a day, with the visit it was drawn in."""
    for mrn, events in THE_CHARTS[cohort].items():
        for event in events:
            at = (event.get("metadata") or {}).get("event_index")
            for drawn in (event.get("lab_results") or []) + (event.get("imaging_results") or []):
                if drawn.get("day") is not None:
                    yield mrn, at, event, drawn


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_audit_reads_the_dated_samples_rather_than_finding_none(cohort):
    assert len(list(the_dated_samples_of(cohort))) >= A_DATED_SAMPLE_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_sample_is_dated_past_the_stay_it_was_drawn_in(cohort):
    late = [(mrn, at, drawn.get("panel_name") or drawn.get("modality"), drawn["day"],
             event.get("length_of_stay_days"))
            for mrn, at, event, drawn in the_dated_samples_of(cohort)
            if event.get("length_of_stay_days")
            and drawn["day"] > event["length_of_stay_days"] + A_DAY_AFTER_THE_LAST_NIGHT]
    assert late == []


@pytest.mark.parametrize("cohort", sorted(AS_THE_SAMPLE_IS_DATED))
def test_every_measured_sample_already_reads_its_own_day(cohort):
    chart = THE_CHARTS[cohort]
    assert all(dated(the_visit_at(chart.get(row.mrn) or [], row.at), row) is False
               for row in AS_THE_SAMPLE_IS_DATED[cohort])


def test_the_last_day_charted_is_the_last_round_of_the_stay():
    event = {"observation_chart": [{"day": 1}, {"day": 2}, {"day": 2}]}
    assert the_last_day_charted(event) == 2


def test_a_visit_with_no_chart_records_no_last_day():
    assert the_last_day_charted({}) is None
    assert the_last_day_charted({"observation_chart": [{"clock_time": "06:00"}]}) is None


def test_a_panel_dated_neither_day_is_refused():
    row = AS_THE_SAMPLE_IS_DATED["train"][0]
    event = {"lab_results": [{"day": 1}] * (row.panel + 1)}
    with pytest.raises(ValueError, match="is dated day 1"):
        dated(event, row)


def test_a_panel_the_visit_does_not_hold_is_refused():
    row = AS_THE_SAMPLE_IS_DATED["train"][0]
    with pytest.raises(ValueError, match="No panel"):
        dated({"lab_results": []}, row)


def test_a_panel_is_dated_the_day_the_row_gives_it():
    row = AS_THE_SAMPLE_IS_DATED["train"][0]
    event = {"lab_results": [{"day": row.was}] * (row.panel + 1)}
    assert dated(event, row) is True
    assert event["lab_results"][row.panel]["day"] == row.instead
