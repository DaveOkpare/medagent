"""
Makes a discharge narrative quote the figure its own panel measured that day.

A note's course report is prose about the panels beside it: "Day 3 -- Electrolytes normalised
(Na 136 mmol/L, K 3.6 mmol/L, creatinine 130 umol/L)". Two hundred and nine of the corpus's nine
hundred and sixty-six narratives quote a figure that the panel drawn on that same day contradicts,
and some of the quotes are impossible -- a sodium of 86 introduced by the words "electrolytes
normalised", a potassium of 7.3 by "now within normal range".

The panel is the measurement and the narrative restates it, so the narrative is the side that
moves. That is also the side with nothing downstream: a panel figure carries an `is_abnormal` flag,
a reference band and a place in the timeline's lab highlights, while a sentence carries only itself.
Checked against five of the largest moves, the panel is sound every time -- EV000096 is three months
old and its creatinine of 19 umol/L sits inside the 14 to 35 band printed beside it, where the
narrative's 60 is an adult's figure; PT000908's 230 falling to 137, 80 and 75 is a recovering
kidney injury, and only her narrative claims a potassium of 7.3 is normal.

A figure moves only where the record states which panel figure it is a restatement of:

* the day's panel holds exactly one figure for that analyte. Seventeen figures sit beside a day
  that was sampled twice with different results, and nothing says which draw the sentence means.
* the day quotes that analyte exactly once. Twenty-six sit in a narrative that tracks an analyte
  through a day by the clock -- PT000226's potassium falls 5.2, 4.8, 4.5 across three dialysis
  sessions -- and a single daily figure cannot stand for a series the panels do not hold.
* the unit written after the figure is the panel's. Nineteen quote a different one, and converting
  between them is not a restatement.
* the figure is more than a twentieth away from the panel's. A hundred and seventy-three sit
  within that, which is the corpus's ordinary rounding and reads as agreement.

What this does not touch. Seventy-four figures are held by the panel of the day before or after,
seven narratives being a whole day out of step with their panels; that is one fault per narrative
rather than per figure and it is a different repair. Nor does this move a panel, a reference band,
an `is_abnormal` flag or a vital sign, and it reads no analyte but the three the narratives quote
by name.

Usage:
    python src/sampling/let_a_narrative_quote_the_panel_it_summarises.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
# The note fields that report results day by day. A discharge summary keeps its course in one
# field, a ward note in another and an intensive care note in a third, and the same quotes clash in
# all three: 239 figures, 44 and 1. The five other fields that carry a "Day N" heading -- the plan,
# the objective, the subjective, the assessment and the operative log -- hold none, and are left
# out because a figure in a plan is as likely to be a threshold to act on as a result to report.
WHERE_A_COURSE_IS_REPORTED = ("hospital_course_narrative", "daily_notes", "observations")
THE_NARRATIVE = WHERE_A_COURSE_IS_REPORTED[0]

# How each analyte the narratives quote is written in prose, against the name its panel uses. The
# figure is group one and whatever follows it group two, which is where the unit sits.
HOW_A_NARRATIVE_WRITES_IT = {
    "Sodium": r"(?<![A-Za-z])(?:Na[⁺+]?|[Ss]odium)\s*[:=]?\s*(\d+(?:\.\d+)?)\s*([^\s,);]*)",
    "Potassium": r"(?<![A-Za-z])(?:K[⁺+]?|[Pp]otassium)\s*[:=]?\s*(\d+(?:\.\d+)?)\s*([^\s,);]*)",
    "Creatinine": r"(?<![A-Za-z])(?:Cr|[Cc]reatinine)\s*[:=]?\s*(\d+(?:\.\d+)?)\s*([^\s,);]*)",
}
# What follows a figure that is an order rather than a result. "vitamin K 10 mg" is a dose, and
# reading it as a potassium is how a narrative comes to look as though it reported a lethal one.
AN_ORDER_NOT_A_RESULT = ("mg", "g", "units", "iu", "ml", "mmol")
A_DAY = re.compile(r"Day[\s ]*(\d+)", re.I)
A_FIGURE = re.compile(r"\s*(\d+(?:\.\d+)?)\s*(.*)$")
# The corpus rounds, and a twentieth either way reads as agreement rather than as a contradiction.
CLOSE_ENOUGH = 0.05
# How much of a unit has to match. Enough to tell mmol/L from umol/L and from mg/dL.
ENOUGH_OF_A_UNIT = 4


class AFigureItsPanelSettles(NamedTuple):
    """One figure a narrative quotes, and the figure its own day's panel measured.

    Attributes:
        day: Which day of the stay.
        analyte: Which analyte, as the panel names it.
        start: Where the figure begins in the narrative.
        end: Where it ends.
        was: What the narrative quotes.
        instead: What the panel measured.
    """

    day: int
    analyte: str
    start: int
    end: int
    was: str
    instead: str


def plainly(unit: str) -> str:
    """One unit with its two spellings of the micro sign settled and its punctuation dropped."""
    return unit.replace("µ", "u").replace("μ", "u").rstrip(".,;)").lower()


def agrees(said: str, measured: str) -> bool:
    """Whether a quoted figure is within a twentieth of the one the panel measured."""
    return abs(float(said) - float(measured)) <= CLOSE_ENOUGH * float(measured)


def the_panels_by_day(encounter: Dict[str, Any]) -> Dict[int, Dict[str, List[Tuple[str, str]]]]:
    """Every figure and unit the encounter's dated panels measured, gathered by day.

    Args:
        encounter: The visit.

    Returns:
        A mapping of day to analyte to the figures drawn that day.
    """
    gathered: Dict[int, Dict[str, List[Tuple[str, str]]]] = {}
    for panel in encounter.get("lab_results") or ():
        if panel.get("day") is None:
            continue
        for metric in panel.get("metrics") or ():
            found = A_FIGURE.match(str(metric.get("observed_value", "")))
            if found and metric.get("name") in HOW_A_NARRATIVE_WRITES_IT:
                gathered.setdefault(int(panel["day"]), {}).setdefault(
                    metric["name"], []).append((found.group(1), found.group(2).strip()))
    return gathered


def what_each_day_quotes(narrative: str) -> Dict[Tuple[int, str], List[re.Match]]:
    """Every analyte figure the narrative quotes, gathered by the day it is written under.

    A narrative that writes "Day 1 (06:00)" and "Day 1 (18:00)" opens two blocks for one day, and
    both belong to that day's panel, so they are gathered together rather than block by block.

    Args:
        narrative: The hospital course narrative.

    Returns:
        A mapping of day and analyte to the matches that quote it.
    """
    marks = list(A_DAY.finditer(narrative))
    quoted: Dict[Tuple[int, str], List[re.Match]] = defaultdict(list)
    for position, mark in enumerate(marks):
        ends = marks[position + 1].start() if position + 1 < len(marks) else len(narrative)
        for analyte, pattern in HOW_A_NARRATIVE_WRITES_IT.items():
            for found in re.finditer(pattern, narrative[mark.start():ends]):
                if plainly(found.group(2)) in AN_ORDER_NOT_A_RESULT:
                    continue
                quoted[(int(mark.group(1)), analyte)].append(
                    (found, mark.start()))
    return quoted


def the_figure_the_panel_settles(quoted: List[Tuple[re.Match, int]],
                                 measured: List[Tuple[str, str]],
                                 day: int, analyte: str) -> Optional[AFigureItsPanelSettles]:
    """The one quote of a day that its panel settles, where it settles exactly one.

    Args:
        quoted: That day's quotes of the analyte, each with the offset its block began at.
        measured: What the day's panel measured.
        day: Which day.
        analyte: Which analyte.

    Returns:
        The figure to move, or `None` where the record does not say which figure it restates.
    """
    if len(quoted) != 1 or len({figure for figure, _ in measured}) != 1:
        return None
    found, offset = quoted[0]
    figure, unit = measured[0]
    if agrees(found.group(1), figure):
        return None
    if not plainly(found.group(2)).startswith(plainly(unit)[:ENOUGH_OF_A_UNIT]):
        return None
    return AFigureItsPanelSettles(day, analyte, offset + found.start(1), offset + found.end(1),
                                  found.group(1), figure)


def the_figures_of(written: str, panels: Dict[int, Dict[str, List[Tuple[str, str]]]]
                   ) -> List[AFigureItsPanelSettles]:
    """Every figure of one field that the panels settle, latest in the field first.

    They come back in reverse order of position so that rewriting them one after another leaves
    every offset still standing, however much shorter a replacement is than what it replaces.

    Args:
        written: The field's prose.
        panels: What each day's panel measured.

    Returns:
        The figures to move.
    """
    moving = []
    for (day, analyte), quoted in what_each_day_quotes(written).items():
        measured = (panels.get(day) or {}).get(analyte)
        if measured:
            settled = the_figure_the_panel_settles(quoted, measured, day, analyte)
            if settled:
                moving.append(settled)
    return sorted(moving, key=lambda one: -one.start)


def the_figures_to_move(encounter: Dict[str, Any]) -> Dict[str, List[AFigureItsPanelSettles]]:
    """Every figure of one visit's own course reports that its panels settle, by field.

    Args:
        encounter: The visit.

    Returns:
        A mapping of field to the figures to move, holding only the fields that have any.
    """
    note = (encounter.get("note") or {}).get("note") or {}
    panels = the_panels_by_day(encounter)
    if not panels:
        return {}
    found = {}
    for field in WHERE_A_COURSE_IS_REPORTED:
        written = note.get(field)
        if isinstance(written, str):
            moving = the_figures_of(written, panels)
            if moving:
                found[field] = moving
    return found


def quoted(encounter: Dict[str, Any]) -> int:
    """Rewrite each figure of one visit's course reports to the one its panel measured, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many figures moved.
    """
    moving = the_figures_to_move(encounter)
    if not moving:
        return 0
    note = encounter["note"]["note"]
    for field, figures in moving.items():
        written = note[field]
        for one in figures:
            written = written[:one.start] + one.instead + written[one.end:]
        note[field] = written
    return sum(len(figures) for figures in moving.values())


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Make one cohort's narratives quote the panels they summarise."""
    emr = json.loads((DATA_DIR / COHORT_FILES[cohort]).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for encounters in emr.values():
        for encounter in encounters:
            moved = quoted(encounter)
            if moved:
                counted["a figure its own day's panel settles"] = counted.get(
                    "a figure its own day's panel settles", 0) + moved
                counted["a narrative quoting its panel"] = counted.get(
                    "a narrative quoting its panel", 0) + 1
    if counted and not dry_run:
        write(DATA_DIR / COHORT_FILES[cohort], emr)
    return counted


def main() -> None:
    """Let every discharge narrative quote the panel it summarises."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
