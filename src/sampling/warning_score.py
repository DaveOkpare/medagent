"""The part of a NEWS2 aggregate that one vital sign contributes.

The corpus's charted `early_warning_score` is broadly NEWS2 but not strictly: of 22,734
scored rounds, half match the standard exactly and three quarters sit within a point of it,
so the stored figure carries each record's own offset from the standard.

That is why a pass that moves a vital sign adjusts the score by the difference between the
sign's old and new band rather than recomputing the whole aggregate. Recomputing would
discard the offset and, worse, flatten series the corpus writes by hand: PT000576's stay runs
7, 6, 5, 4, 3, 2 and then back to 4 overnight, with its pressure, pulse and breathing all
moving together. Adjusting by the band keeps that shape and still answers to the new figure.
"""

from typing import List, Tuple

# The NEWS2 pulse bands, as upper bounds with the points they score.
WHAT_A_PULSE_SCORES: List[Tuple[int, int]] = [(40, 3), (50, 1), (90, 0), (110, 1), (130, 2)]
WHAT_A_PULSE_SCORES_ABOVE_THAT = 3
# The NEWS2 breathing bands.
WHAT_A_BREATHING_RATE_SCORES: List[Tuple[int, int]] = [(8, 3), (11, 1), (20, 0), (24, 2)]
WHAT_A_BREATHING_RATE_SCORES_ABOVE_THAT = 3
# A score cannot fall below nothing, however far a sign improves.
THE_LOWEST_A_SCORE_READS = 0


def _banded(figure: int, bands: List[Tuple[int, int]], above: int) -> int:
    """The points a figure scores against a set of upper bounds."""
    for upto, points in bands:
        if figure <= upto:
            return points
    return above


def what_a_pulse_scores(pulse: int) -> int:
    """The NEWS2 points a pulse contributes.

    Args:
        pulse: Beats per minute.

    Returns:
        The points, from 0 to 3.
    """
    return _banded(pulse, WHAT_A_PULSE_SCORES, WHAT_A_PULSE_SCORES_ABOVE_THAT)


def what_a_breathing_rate_scores(rate: int) -> int:
    """The NEWS2 points a breathing rate contributes.

    Args:
        rate: Breaths per minute.

    Returns:
        The points, from 0 to 3.
    """
    return _banded(rate, WHAT_A_BREATHING_RATE_SCORES,
                   WHAT_A_BREATHING_RATE_SCORES_ABOVE_THAT)


def moved_by(stored: int, was_worth: int, is_worth: int) -> int:
    """A stored score adjusted for one sign changing band.

    Args:
        stored: The score the chart holds.
        was_worth: What the sign scored before.
        is_worth: What it scores now.

    Returns:
        The adjusted score, never below zero.
    """
    return max(THE_LOWEST_A_SCORE_READS, stored + is_worth - was_worth)
