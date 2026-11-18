"""A chart is kept in the order it happened.

Covers `let_a_chart_be_kept_in_the_order_it_happened`: every record lists its visits with ascending event
indices, and a record put in order takes each visit's lab panels with it.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.corpus_files import DATA_DIR, read
from sampling.let_a_chart_be_kept_in_the_order_it_happened import (
    CHART_FILES, event_index_of, is_out_of_order)

THE_CHARTS = {cohort: read(DATA_DIR / name) for cohort, name in CHART_FILES.items()}
A_RECORD_ONCE_OUT_OF_ORDER = ("train", "PT000279")
ITS_PANELS_BY_EVENT = {1: 5, 2: 4}


def _event(index, panels=0):
    return {"metadata": {"event_index": index}, "lab_results": [{}] * panels}


@pytest.mark.parametrize("cohort", sorted(CHART_FILES))
def test_every_record_lists_its_visits_in_ascending_order(cohort):
    assert [mrn for mrn, events in THE_CHARTS[cohort].items() if is_out_of_order(events)] == []


def test_the_record_that_was_out_of_order_keeps_each_visits_own_panels():
    cohort, mrn = A_RECORD_ONCE_OUT_OF_ORDER
    held = {event_index_of(event): len(event["lab_results"]) for event in THE_CHARTS[cohort][mrn]}
    assert held == ITS_PANELS_BY_EVENT


def test_that_record_reads_event_one_then_event_two():
    cohort, mrn = A_RECORD_ONCE_OUT_OF_ORDER
    assert [event_index_of(event) for event in THE_CHARTS[cohort][mrn]] == [1, 2]


def test_the_last_visit_in_the_list_is_the_latest_in_time():
    cohort, mrn = A_RECORD_ONCE_OUT_OF_ORDER
    assert THE_CHARTS[cohort][mrn][-1]["metadata"]["date_offset"] == "-21 days"


def test_ascending_indices_are_in_order():
    assert is_out_of_order([_event(1), _event(2), _event(5)]) is False


def test_a_higher_index_before_a_lower_is_out_of_order():
    assert is_out_of_order([_event(2), _event(1)]) is True


def test_an_empty_or_single_visit_record_is_in_order():
    assert is_out_of_order([]) is False
    assert is_out_of_order([_event(3)]) is False


def test_a_gap_in_the_indices_is_not_disorder():
    assert is_out_of_order([_event(1), _event(4), _event(9)]) is False
