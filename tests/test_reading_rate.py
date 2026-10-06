"""Holding a series of one measurement to a rate the body can change it at."""

from typing import Any, Dict, List, Tuple

from sampling.hold_a_reading_to_its_rate import (
    MOVES_PER_READING_AT_MOST,
    Series,
    brought_within,
    disagrees_by,
    settled,
)


def readings(*pairs: Tuple[float, float]) -> List[Tuple[float, Dict[str, Any]]]:
    """Readings as (days ago, figure), oldest first."""
    return [(days, {"observed_value": f"{figure:g}"}) for days, figure in pairs]


def series_of(*pairs: Tuple[float, float], allowance: float = 1.0,
              explained: Tuple[int, ...] = ()) -> Series:
    return Series(readings(*pairs), lambda gap: allowance, (0.0, 100.0),
                  lambda metric: float(metric["observed_value"]),
                  lambda at: at in explained)


def rewrite(metric: Dict[str, Any], figure: float) -> None:
    metric["observed_value"] = f"{figure:g}"


def figures(series: Series) -> List[float]:
    return [float(metric["observed_value"]) for _, metric in series.readings]


def test_a_reading_within_reach_of_its_neighbours_disagrees_by_nothing() -> None:
    assert disagrees_by(series_of((60.0, 5.0), (30.0, 5.5)), 1) == 0


def test_a_reading_beyond_reach_disagrees_by_the_excess() -> None:
    assert disagrees_by(series_of((60.0, 5.0), (30.0, 9.0)), 1) == 3.0


def test_disagreement_is_summed_over_both_neighbours() -> None:
    assert disagrees_by(series_of((90.0, 5.0), (60.0, 9.0), (30.0, 5.0)), 1) == 6.0


def test_a_single_reading_has_nothing_to_disagree_with() -> None:
    assert disagrees_by(series_of((30.0, 99.0)), 0) == 0


def test_a_stray_reading_is_brought_to_the_edge_of_what_is_allowed() -> None:
    assert brought_within(series_of((60.0, 5.0), (30.0, 9.0)), 1) == 6.0


def test_a_reading_is_not_moved_further_than_it_must_be() -> None:
    assert brought_within(series_of((60.0, 5.0), (30.0, 5.4)), 1) == 5.4


def test_a_reading_the_record_explains_constrains_nothing() -> None:
    """A transfusion explains the jump, so the reading beside it is left where it is."""
    series = series_of((60.0, 5.0), (30.0, 14.0), explained=(1,))
    assert disagrees_by(series, 0) == 0
    assert settled(series, rewrite) == []


def test_an_explained_reading_is_itself_left_alone() -> None:
    series = series_of((60.0, 5.0), (30.0, 14.0), explained=(1,))
    settled(series, rewrite)
    assert figures(series) == [5.0, 14.0]


def test_a_series_is_settled_until_every_reading_is_in_reach() -> None:
    series = series_of((90.0, 5.0), (60.0, 20.0), (30.0, 5.0))
    assert settled(series, rewrite)
    assert max(figures(series)) <= 6.0


def test_a_series_already_settled_is_left_alone() -> None:
    series = series_of((90.0, 5.0), (60.0, 5.5), (30.0, 6.0))
    assert settled(series, rewrite) == []


def test_an_empty_series_settles_nothing() -> None:
    assert settled(series_of(), rewrite) == []


def test_two_readings_pulling_at_each_other_do_not_settle_for_ever() -> None:
    """Each can be brought towards the other indefinitely, so the work is bounded."""
    series = series_of((60.0, 0.0), (30.0, 100.0))
    moved = settled(series, rewrite)
    assert len(moved) <= len(series.readings) * MOVES_PER_READING_AT_MOST


def test_a_reading_is_settled_at_the_precision_it_is_written_to() -> None:
    series = Series(readings((60.0, 5.0), (30.0, 9.0)), lambda gap: 1.0, (0.0, 100.0),
                    lambda metric: float(metric["observed_value"]), decimals=0)
    assert brought_within(series, 1) == 6.0
