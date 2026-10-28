"""No warning score rises as its patient wakes, and none reaches nought before they do.

Covers `let_a_warning_score_fall_as_its_patient_wakes`, and carries both audits: in neither cohort
does an observation chart score nought in a row that says the patient is not conscious, nor rise
above the round before it while the Glasgow score rises and not one of the five vitals worsens.

It also pins the reading the pass is built on -- that `early_warning_score` is a severity index of
the chart's own and not a NEWS2 score -- so that nobody re-derives twenty thousand numbers from
NEWS2's table. A derived field does not lose its derivation as the figure grows, and this one does.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR
from sampling.let_a_warning_score_fall_as_its_patient_wakes import (
    AS_THE_SCORE_IS_HELD, A_GLASGOW_SCORE, COHORT_FILES, WHERE_THE_SCORE_IS, held, the_figure_in,
    the_round_at, the_vitals_score, the_visit_at, they_are_conscious)

THE_CHARTS = {cohort: json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
              for cohort, filename in COHORT_FILES.items()}
A_CHART_WORTH_TRUSTING = {"train": 15000, "eval": 4000}
# Where the five vitals score this high, NEWS2 and the corpus agree on fewer than one row in ten.
A_FLOOR_NEWS2_WOULD_CALL_URGENT = 5
AGREEMENT_NEWS2_WOULD_HOLD_EVERYWHERE = 0.5


def the_rounds_of(cohort):
    """Every scored round of every chart, with the patient and visit it was taken at."""
    for mrn, events in THE_CHARTS[cohort].items():
        for event in events:
            at = (event.get("metadata") or {}).get("event_index")
            for row in event.get("observation_chart") or []:
                if isinstance(row.get(WHERE_THE_SCORE_IS), int):
                    yield mrn, at, row


def the_glasgow_score_in(row):
    """The Glasgow score a round states, or `None` where it states none."""
    found = A_GLASGOW_SCORE.search(str(row.get("consciousness") or ""))
    return int(found.group(1)) if found else None


def the_successive_rounds_of(cohort):
    """Every pair of rounds a chart takes one after the other."""
    for mrn, events in THE_CHARTS[cohort].items():
        for event in events:
            at = (event.get("metadata") or {}).get("event_index")
            rounds = event.get("observation_chart") or []
            for before, after in zip(rounds, rounds[1:]):
                yield mrn, at, before, after


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_the_audits_read_the_charts_rather_than_finding_none(cohort):
    assert len(list(the_rounds_of(cohort))) >= A_CHART_WORTH_TRUSTING[cohort]


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_score_reaches_nought_before_its_patient_is_conscious(cohort):
    early = [(mrn, at, row.get("day"), row.get("clock_time"), row.get("consciousness"))
             for mrn, at, row in the_rounds_of(cohort)
             if row[WHERE_THE_SCORE_IS] == 0 and not they_are_conscious(row.get("consciousness"))]
    assert early == []


@pytest.mark.parametrize("cohort", sorted(THE_CHARTS))
def test_no_score_rises_as_its_patient_wakes(cohort):
    rising = []
    for mrn, at, before, after in the_successive_rounds_of(cohort):
        was, now = before.get(WHERE_THE_SCORE_IS), after.get(WHERE_THE_SCORE_IS)
        glasgow = (the_glasgow_score_in(before), the_glasgow_score_in(after))
        floor = (the_vitals_score(before.get("vitals") or {}),
                 the_vitals_score(after.get("vitals") or {}))
        if not isinstance(was, int) or not isinstance(now, int) or now <= was:
            continue
        if None in glasgow or None in floor or glasgow[1] <= glasgow[0] or floor[1] > floor[0]:
            continue
        rising.append((mrn, at, after.get("day"), after.get("clock_time"), was, now))
    assert rising == []


@pytest.mark.parametrize("cohort", sorted(AS_THE_SCORE_IS_HELD))
def test_every_measured_round_already_holds_its_own_score(cohort):
    chart = THE_CHARTS[cohort]
    assert all(held(the_visit_at(chart.get(row.mrn) or [], row.at), row) is False
               for row in AS_THE_SCORE_IS_HELD[cohort])


def test_the_field_is_not_a_news2_score():
    """NEWS2 cannot be the derivation, because the agreement collapses as the figure grows."""
    agreed = {True: [0, 0], False: [0, 0]}
    for cohort in THE_CHARTS:
        for _, _, row in the_rounds_of(cohort):
            floor = the_vitals_score(row.get("vitals") or {})
            if floor is None:
                continue
            urgent = agreed[floor >= A_FLOOR_NEWS2_WOULD_CALL_URGENT]
            urgent[0] += row[WHERE_THE_SCORE_IS] == floor
            urgent[1] += 1
    quiet_rows, urgent_rows = agreed[False], agreed[True]
    assert quiet_rows[1] and urgent_rows[1]
    assert urgent_rows[0] / urgent_rows[1] < AGREEMENT_NEWS2_WOULD_HOLD_EVERYWHERE
    assert quiet_rows[0] / quiet_rows[1] > urgent_rows[0] / urgent_rows[1] * 2


def test_a_round_is_found_by_the_day_and_time_it_was_taken_at():
    event = {"observation_chart": [{"day": 1, "clock_time": "06:00", "early_warning_score": 3},
                                   {"day": 2, "clock_time": "06:00", "early_warning_score": 1}]}
    assert the_round_at(event, 2, "06:00")[WHERE_THE_SCORE_IS] == 1
    assert the_round_at(event, 2, "18:00") is None
    assert the_round_at({}, 1, "06:00") is None


def test_a_round_the_chart_does_not_hold_is_refused():
    row = AS_THE_SCORE_IS_HELD["train"][0]
    with pytest.raises(ValueError, match="no round"):
        held({"observation_chart": []}, row)


def test_a_round_carrying_neither_score_is_refused():
    row = AS_THE_SCORE_IS_HELD["train"][0]
    event = {"observation_chart": [{"day": row.day, "clock_time": row.clock,
                                    WHERE_THE_SCORE_IS: row.was + row.instead + 1}]}
    with pytest.raises(ValueError, match="scores"):
        held(event, row)


def test_a_score_is_held_once_and_then_left_alone():
    row = AS_THE_SCORE_IS_HELD["train"][0]
    event = {"observation_chart": [{"day": row.day, "clock_time": row.clock,
                                    WHERE_THE_SCORE_IS: row.was}]}
    assert held(event, row) is True
    assert event["observation_chart"][0][WHERE_THE_SCORE_IS] == row.instead
    assert held(event, row) is False


@pytest.mark.parametrize("said, conscious", [
    ("Alert", True),
    ("GCS 15", True),
    ("GCS 9", True),
    ("GCS 8", False),
    ("GCS 6 (E2 V1 M3)", False),
    ("Unresponsive", False),
    ("Drowsy but rousable", True),
    ("", True),
])
def test_a_row_says_whether_its_patient_is_conscious(said, conscious):
    assert they_are_conscious(said) is conscious


def test_the_five_vitals_score_the_way_news2_prints_them():
    """A patient breathing 26, saturating 90, at 85/50, 135 and 35.0 scores three on each ladder."""
    assert the_vitals_score({"RR": 26, "oxygen_saturation_pct": 90, "BP": "85/50", "PR": 135,
                             "Temp_celsius": 35.0}) == 15
    assert the_vitals_score({"RR": 16, "oxygen_saturation_pct": 98, "BP": "120/80", "PR": 70,
                             "Temp_celsius": 36.8}) == 0


def test_a_round_missing_a_vital_scores_nothing_at_all():
    assert the_vitals_score({"RR": 16, "oxygen_saturation_pct": 98, "PR": 70,
                             "Temp_celsius": 36.8}) is None
    assert the_vitals_score({}) is None


def test_a_reading_is_read_through_the_words_around_it():
    assert the_figure_in("36.8 °C") == 36.8
    assert the_figure_in("98%") == 98
    assert the_figure_in("not recorded") is None
    assert the_figure_in(None) is None
