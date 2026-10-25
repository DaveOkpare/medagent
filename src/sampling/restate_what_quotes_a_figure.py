"""
Brings the passages that quote a figure to the figure its report now holds.

A pass that corrects a result has only done half the work. The visit's note states the same figure
in its own words, the planned timeline states it again in a summary and a highlight, and a reader
comparing them with the report finds the record contradicting itself where it used to agree.

A quotation is recognised by the measurement named in front of it, and never by the unit after it.
Twelve measurements in this corpus are written in grams per decilitre and a dozen more in kilograms
or per cent, so a figure is one particular reading only where the passage says which reading it is.
It is recognised by what it measures rather than by how it is written, because a note states a
haemoglobin of `12.0` where its own report holds `12`, and is rewritten to read exactly as the
report now does.

What the name alone cannot settle, the words in front of it can: a mean cell haemoglobin and a
glycated one both carry the word haemoglobin and neither is the concentration in the blood, so each
measurement brings its own list of what disqualifies a mention.

Usage:
    from sampling.restate_what_quotes_a_figure import Restated, the_passages_restated
"""

import json
import re
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

# What a note may put between the name and the figure: a colon, "of", "rose to", a bracket.
BEFORE_THE_FIGURE = r"[^\d\n]{0,14}?"
A_STATED_FIGURE = r"(\d+(?:\.\d+)?)"
# How close a quoted figure has to sit to the reported one to be the same reading. A passage and
# the report it quotes spell one reading two ways, `12` and `12.0`, so they are compared as numbers.
A_FIGURE_ROUNDS_WITHIN = 0.05
# A passage that calls its reading normal in the same breath -- "Hb 16.0 g/dL (normal)" -- has to
# stop calling it that once the reading is one the illness leaves. The word has to sit immediately
# after the figure and its unit, so that a reading beside "WBC normal" does not take that word.
A_READING_CALLED_NORMAL = re.compile(r"^\s*(?:g/dL|kg|%)?\s*[(\[,;-]?\s*(normal)\b", re.I)


class Restated(NamedTuple):
    """One measurement's figure, as a report wrote it and as it now reads.

    Attributes:
        names: How a passage names this measurement.
        was: The figure the report used to hold.
        now: The figure it holds now, as the report writes it.
        not_this_measurement: What standing in front of the name says it is another measurement.
        normal_from: The figure this measurement is normal from, where a passage may call it that.
    """

    names: str
    was: float
    now: str
    not_this_measurement: Optional[Any] = None
    normal_from: Optional[float] = None


def _the_normality_settled(prose: str, closes: int, restated: Restated) -> str:
    """One passage that stops calling its reading normal where the reading no longer is.

    Args:
        prose: The passage.
        closes: Where the reading's figure ends.
        restated: The figure, and what it is normal from.

    Returns:
        The passage, with a reading below the normal range called low instead of normal.
    """
    if restated.normal_from is None or float(restated.now) >= restated.normal_from:
        return prose
    found = A_READING_CALLED_NORMAL.match(prose[closes:])
    if found is None:
        return prose
    opens = closes + found.start(1)
    return prose[:opens] + "low" + prose[opens + len(found.group(1)):]


def the_figure_restated(prose: str, restated: Restated) -> str:
    """One passage with a named measurement's figure rewritten, and every other figure left alone.

    Args:
        prose: The passage.
        restated: The measurement, the figure its report used to hold and the figure it holds now.

    Returns:
        The passage, restated.
    """
    quoted = re.compile(rf"({restated.names}{BEFORE_THE_FIGURE}){A_STATED_FIGURE}", re.I)
    settled = prose
    for found in reversed(list(quoted.finditer(prose))):
        if abs(float(found.group(2)) - restated.was) > A_FIGURE_ROUNDS_WITHIN:
            continue
        if restated.not_this_measurement is not None and \
                restated.not_this_measurement.search(prose[:found.start(1)]):
            continue
        settled = _the_normality_settled(settled, found.end(2), restated)
        settled = settled[:found.start(2)] + restated.now + settled[found.end(2):]
    return settled


def the_passages_restated(holder: Any, restatements: Sequence[Restated]) -> int:
    """Rewrite every passage of a record that quotes a figure its reports no longer hold, in place.

    Args:
        holder: Any part of a record that holds prose, changed in place.
        restatements: The figures that moved.

    Returns:
        How many passages changed.
    """
    if isinstance(holder, dict):
        entries: Any = list(holder.items())
    elif isinstance(holder, list):
        entries = list(enumerate(holder))
    else:
        return 0
    changed = 0
    for key, value in entries:
        # The reports themselves are what the figure was read from, so they are never restated.
        if key == "lab_results":
            continue
        if not isinstance(value, str):
            changed += the_passages_restated(value, restatements)
            continue
        settled = value
        for restated in restatements:
            settled = the_figure_restated(settled, restated)
        if settled != value:
            holder[key] = settled
            changed += 1
    return changed


def the_substitutions_in(moved: Sequence[Restated]) -> Tuple[List[Restated], List[Restated]]:
    """The figures a passage can be restated from, and the ones too ambiguous to restate.

    Two reports at one visit can hold the same figure and want different ones -- a haematocrit of
    26.3 in two panels of one admission -- and a passage quoting it cannot be told which report it
    means, so that figure is left alone for a reading by hand.

    Args:
        moved: Every figure the visit's reports moved.

    Returns:
        The unambiguous substitutions, and the figures two reports could have written.
    """
    now_by: Dict[Tuple[str, float], Restated] = {}
    ambiguous: Dict[Tuple[str, float], bool] = {}
    for item in moved:
        if not item.now or abs(item.was - float(item.now)) <= A_FIGURE_ROUNDS_WITHIN:
            continue
        key = (item.names, item.was)
        if key in now_by and now_by[key].now != item.now:
            ambiguous[key] = True
        now_by.setdefault(key, item)
    return ([item for key, item in now_by.items() if key not in ambiguous],
            [now_by[key]._replace(now="") for key in ambiguous])


def it_is_quoted_in(holder: Any, restated: Restated) -> bool:
    """Whether any passage here states this measurement at the figure its report used to hold.

    Args:
        holder: Any part of a record that holds prose.
        restated: The measurement and the figure a report has moved.

    Returns:
        `True` where a passage quotes it, so that a figure left for a hand is one worth reading.
    """
    quoted = re.compile(rf"{restated.names}{BEFORE_THE_FIGURE}{A_STATED_FIGURE}", re.I)
    return any(abs(float(found.group(1)) - restated.was) <= A_FIGURE_ROUNDS_WITHIN
               for found in quoted.finditer(json.dumps(holder, ensure_ascii=False)))


def the_planned_entry(patient: Dict[str, Any], index: Any) -> Optional[Dict[str, Any]]:
    """The planned timeline's entry for one visit, by the number it carries."""
    return next((entry for entry in patient.get("expected_event_timeline") or []
                 if entry.get("event_index") == index), None)
