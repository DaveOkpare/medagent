"""A segment cites its visits oldest first, so the brief's "later visits" are later.

Covers `let_a_segment_cite_its_visits_oldest_first`: dates are read from the chart by the visit's own event
index, a stable sort keeps the cited order of visits dated alike, a link the chart cannot date leaves the
segment alone, and no multi-visit segment in either cohort is out of date order.
"""

from functools import lru_cache
from pathlib import Path

import pytest

from data.corpus_files import read
from sampling.let_a_segment_cite_its_visits_oldest_first import (
    COHORT_FILES,
    days_ago_by_index,
    oldest_first,
    record_settled,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"


def _visit(index, offset):
    return {"metadata": {"event_index": index, "date_offset": offset}}


def test_days_are_read_by_the_visits_own_index_and_not_by_its_place_in_the_chart():
    days = days_ago_by_index([_visit(15, "-510 days"), _visit(17, "-420 days")])
    assert days == {15: 510.0, 17: 420.0}


def test_links_are_sorted_oldest_first():
    assert oldest_first([17, 15], {15: 510.0, 17: 420.0}) == [15, 17]
    assert oldest_first([5, 13, 11], {5: 1440.0, 13: 630.0, 11: 676.0}) == [5, 11, 13]


def test_visits_dated_alike_keep_the_order_they_were_cited_in():
    assert oldest_first([9, 4], {4: 30.0, 9: 30.0}) == [9, 4]


def test_the_first_link_stays_about_the_topic_where_any_is():
    days = {1: 900.0, 2: 500.0, 3: 100.0}
    assert oldest_first([2, 1, 3], days, {1: False, 2: True, 3: False}) == [2, 1, 3]
    assert oldest_first([3, 1], days, {1: False, 3: False}) == [1, 3]


def test_a_link_the_chart_cannot_date_leaves_the_segment_alone():
    assert oldest_first([1, 99], {1: 10.0}) is None


def test_a_record_is_settled_once():
    topic = "specific_condition_name"
    record = {"sessions": [{"segments": [{"linked_emr_event_indices": [17, 15], topic: "X"},
                                         {"linked_emr_event_indices": [15], topic: "X"},
                                         {"linked_emr_event_indices": [], topic: "X"}]}]}
    visits = [_visit(15, "-510 days"), _visit(17, "-420 days")]
    assert record_settled(record, visits) == 1
    assert [one["linked_emr_event_indices"] for one in record["sessions"][0]["segments"]] == [[15, 17], [15], []]
    assert record_settled(record, visits) == 0


@lru_cache(maxsize=None)
def _cohort(name):
    seeds_file, charts_file = COHORT_FILES[name]
    return read(DATA_DIR / seeds_file), read(DATA_DIR / charts_file)


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_no_multi_visit_segment_cites_out_of_date_order(cohort):
    seeds, charts = _cohort(cohort)
    assert [mrn for mrn, record in seeds.items() if record_settled(
        {"sessions": [{"segments": [{"linked_emr_event_indices": list(segment["linked_emr_event_indices"]),
                                     "specific_condition_name": segment["specific_condition_name"]}
                                    for sitting in record["sessions"] for segment in sitting["segments"]]}]},
        charts.get(mrn) or [])] == []
