"""
Holds a series of one measurement to a rate the body can actually change it at.

A glycated haemoglobin reports the last three months and cannot move a point a week. A haemoglobin
is made by a marrow that replaces a gram per week at its best. Both go wrong the same way: one
reading in a series is a figure no interval between two visits could have produced, and the record
contradicts itself without any single number looking odd.

So the shape of the repair is one thing, written once. What differs between measurements is how far
the figure may move over a given gap, what range it can be reported in at all, and whether anything
in the record explains a move that would otherwise be impossible -- a transfusion does, and nothing
explains a glycated haemoglobin.

Usage:
    This module is used by the passes for each measurement, and is not run on its own.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Tuple

Reading = Tuple[float, Dict[str, Any]]

# How many times one reading may be moved before the series is taken to be as settled as it gets.
MOVES_PER_READING_AT_MOST = 4


@dataclass(frozen=True)
class Series:
    """One measurement's readings in one record, and what a believable series of them looks like.

    Attributes:
        readings: (days ago, the metric holding the figure), oldest first.
        allowance: How far the figure may move across a gap of so many days.
        reportable: The lowest and highest figures a laboratory reports this measurement as.
        figure_of: The number a reading holds.
        explained: Whether the record accounts for this reading moving further than it may, by
            index into `readings`. Nothing is explained unless a measurement says otherwise.
        decimals: How many decimal places a report writes this measurement to. A figure is settled
            at the precision it is written at, or two readings are brought towards each other for
            ever by amounts too small to appear on the page.
    """

    readings: List[Reading]
    allowance: Callable[[float], float]
    reportable: Tuple[float, float]
    figure_of: Callable[[Dict[str, Any]], float]
    explained: Callable[[int], bool] = field(default=lambda at: False)
    decimals: int = 1


def disagrees_by(series: Series, at: int) -> float:
    """How far one reading is beyond what its neighbours allow, summed over both sides.

    Args:
        series: The readings and what a believable series looks like.
        at: Which reading to judge.

    Returns:
        The distance beyond the allowance, which is zero where the reading is believable.
    """
    beyond = 0.0
    here, value = series.readings[at][0], series.figure_of(series.readings[at][1])
    for other in (at - 1, at + 1):
        if not 0 <= other < len(series.readings):
            continue
        if series.explained(at) or series.explained(other):
            continue
        moved = abs(value - series.figure_of(series.readings[other][1]))
        beyond += max(0.0, moved - series.allowance(abs(here - series.readings[other][0])))
    return beyond


def brought_within(series: Series, at: int) -> float:
    """Where a stray reading has to sit to be within reach of both its neighbours.

    Args:
        series: The readings and what a believable series looks like.
        at: Which reading to move.

    Returns:
        The figure it should hold, which is as near where it was as the neighbours permit.
    """
    value = series.figure_of(series.readings[at][1])
    low, high = series.reportable
    for other in (at - 1, at + 1):
        if not 0 <= other < len(series.readings) or series.explained(other):
            continue
        allowed = series.allowance(abs(series.readings[at][0] - series.readings[other][0]))
        beside = series.figure_of(series.readings[other][1])
        low, high = max(low, beside - allowed), min(high, beside + allowed)
    if low > high:
        low = high = (low + high) / 2
    return round(min(max(value, low), high), series.decimals)


def settled(series: Series, rewrite: Callable[[Dict[str, Any], float], None]) -> List[Tuple[float, float]]:
    """Bring every reading in one series inside its range and within reach of its neighbours.

    Args:
        series: The readings and what a believable series looks like.
        rewrite: How to put a new figure into a metric.

    Returns:
        One (was, now) for each reading moved.
    """
    moved: List[Tuple[float, float]] = _inside_the_range(series, rewrite)
    # Two readings can each be brought towards the other for ever, so the work is bounded. A series
    # that has not settled after this many moves is one no further move will settle.
    for _ in range(len(series.readings) * MOVES_PER_READING_AT_MOST):
        if len(series.readings) < 2:
            break
        # Worst first, but a reading its neighbours leave nowhere to go is not the end of the work:
        # the next one along may still be movable, and stopping there leaves the record as it was.
        beyond = sorted(range(len(series.readings)), key=lambda at: -disagrees_by(series, at))
        if not _one_settled(series, beyond, rewrite, moved):
            break
    return moved


def _inside_the_range(series: Series,
                      rewrite: Callable[[Dict[str, Any], float], None]) -> List[Tuple[float, float]]:
    """Bring any reading outside the range a laboratory reports into it.

    This runs before the neighbours are consulted, because a reading can sit outside the range and
    still be within reach of the one beside it -- a haemoglobin of 19.9 beside one of 13.4 a month
    earlier -- and then nothing would ever question it.
    """
    low, high = series.reportable
    moved = []
    for _, metric in series.readings:
        was = series.figure_of(metric)
        now = round(min(max(was, low), high), series.decimals)
        if now != was:
            rewrite(metric, now)
            moved.append((was, now))
    return moved


def _one_settled(series: Series, beyond: List[int],
                 rewrite: Callable[[Dict[str, Any], float], None],
                 moved: List[Tuple[float, float]]) -> bool:
    """Move the worst reading that can move, reporting whether any did."""
    for at in beyond:
        if disagrees_by(series, at) <= 0:
            return False
        metric = series.readings[at][1]
        was, now = series.figure_of(metric), brought_within(series, at)
        if now == was:
            continue
        rewrite(metric, now)
        moved.append((was, now))
        return True
    return False
