"""Let an anion gap be the arithmetic of the electrolytes beside it.

The anion gap has one definition -- sodium less chloride less bicarbonate -- and a hundred and four
panels state it beside all three. Fifty-five agree. The other forty-nine are all understated, by
between three and twelve millimoles, and no variant of the formula explains them: adding the
potassium, which is the one recognised alternative, fits three.

So each is recomputed from its own three electrolytes. That raises every one of the forty-nine,
which can only strengthen a note that calls the gap raised and cannot create a contradiction with
one that calls it normal. Two records do say something about a normal gap and neither is about the
panel being corrected: PT000041's names a later day's figure, and PT000250's "anion gap
normalising" is a statement about a trend.

Eleven sentences quote a gap being corrected, and each is substituted with the same words. The
substitution is required to match once in its own field, because a serial record states several
gaps and replacing the wrong one would move a figure that was right.

What is not done here is the five-part differential. A hundred and fourteen of 7,741 do not sum to
a hundred, some of them a long way off -- 113, with a lymphocyte fraction of 97 per cent beside a
neutrophil fraction of 11 -- but closing a differential means choosing which of five fractions is
wrong, and the panels do not say.

Raising a gap moves it across its own reference range, so twenty-five results change their
`is_abnormal` flag. `let_each_result_be_flagged_by_its_own_range` owns that field and is run after
this pass; the three flag tests in the suite are what say so out loud.

Usage:
    python src/sampling/let_an_anion_gap_be_its_own_arithmetic.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
WHERE_THE_VALUE_IS = "observed_value"
# How the three electrolytes and the gap are named, whichever spelling a panel uses.
AS_SODIUM_IS_NAMED = re.compile(r"\bsodium\b|\bNa\b", re.I)
AS_CHLORIDE_IS_NAMED = re.compile(r"\bchloride\b|\bCl\b", re.I)
AS_BICARBONATE_IS_NAMED = re.compile(r"bicarbonate|\bHCO3\b", re.I)
AS_THE_GAP_IS_NAMED = re.compile(r"anion gap", re.I)
A_FIGURE = re.compile(r"-?\d+(?:\.\d+)?")


class AsTheGapIsRecomputed(NamedTuple):
    """One anion gap that is not the arithmetic of the electrolytes beside it."""

    mrn: str
    at: int
    panel: int
    metric: int
    was: str
    instead: str


AS_THE_GAP_IS_RECOMPUTED: Dict[str, Tuple[AsTheGapIsRecomputed, ...]] = {
    "train": (
        AsTheGapIsRecomputed("PT000005", 9, 1, 5,
                             "18 mmol/L", "22 mmol/L"),
        AsTheGapIsRecomputed("PT000005", 9, 2, 5,
                             "16 mmol/L", "20 mmol/L"),
        AsTheGapIsRecomputed("PT000005", 9, 3, 5,
                             "14 mmol/L", "18 mmol/L"),
        AsTheGapIsRecomputed("PT000005", 9, 4, 5,
                             "12 mmol/L", "16 mmol/L"),
        AsTheGapIsRecomputed("PT000005", 9, 5, 5,
                             "12 mmol/L", "16 mmol/L"),
        AsTheGapIsRecomputed("PT000031", 10, 0, 2,
                             "20 mmol/L", "24 mmol/L"),
        AsTheGapIsRecomputed("PT000041", 12, 0, 2,
                             "20 mmol/L", "23 mmol/L"),
        AsTheGapIsRecomputed("PT000041", 12, 1, 2,
                             "18 mmol/L", "21 mmol/L"),
        AsTheGapIsRecomputed("PT000041", 12, 2, 2,
                             "15 mmol/L", "19 mmol/L"),
        AsTheGapIsRecomputed("PT000041", 12, 3, 2,
                             "15 mmol/L", "19 mmol/L"),
        AsTheGapIsRecomputed("PT000041", 12, 4, 2,
                             "13 mmol/L", "17 mmol/L"),
        AsTheGapIsRecomputed("PT000041", 12, 5, 2,
                             "12 mmol/L", "15 mmol/L"),
        AsTheGapIsRecomputed("PT000049", 16, 21, 4,
                             "16 mEq/L", "26 mEq/L"),
        AsTheGapIsRecomputed("PT000049", 16, 22, 4,
                             "12 mEq/L", "24 mEq/L"),
        AsTheGapIsRecomputed("PT000049", 16, 23, 4,
                             "8 mEq/L", "20 mEq/L"),
        AsTheGapIsRecomputed("PT000049", 16, 24, 4,
                             "6 mEq/L", "18 mEq/L"),
        AsTheGapIsRecomputed("PT000049", 16, 25, 4,
                             "5 mEq/L", "15 mEq/L"),
        AsTheGapIsRecomputed("PT000117", 12, 1, 7,
                             "19 mmol/L", "22 mmol/L"),
        AsTheGapIsRecomputed("PT000117", 12, 2, 7,
                             "16 mmol/L", "22 mmol/L"),
        AsTheGapIsRecomputed("PT000117", 12, 3, 7,
                             "13 mmol/L", "22 mmol/L"),
        AsTheGapIsRecomputed("PT000117", 12, 4, 7,
                             "10 mmol/L", "21 mmol/L"),
        AsTheGapIsRecomputed("PT000169", 21, 2, 2,
                             "16 mEq/L", "20 mEq/L"),
        AsTheGapIsRecomputed("PT000169", 21, 3, 2,
                             "14 mEq/L", "19 mEq/L"),
        AsTheGapIsRecomputed("PT000169", 21, 4, 2,
                             "12 mEq/L", "17 mEq/L"),
        AsTheGapIsRecomputed("PT000169", 21, 5, 2,
                             "12 mEq/L", "15 mEq/L"),
        AsTheGapIsRecomputed("PT000182", 13, 0, 2,
                             "22 mmol/L", "31 mmol/L"),
        AsTheGapIsRecomputed("PT000190", 12, 0, 8,
                             "24 mmol/L", "34 mmol/L"),
        AsTheGapIsRecomputed("PT000190", 12, 1, 7,
                             "22 mmol/L", "31 mmol/L"),
        AsTheGapIsRecomputed("PT000190", 12, 2, 7,
                             "20 mmol/L", "28 mmol/L"),
        AsTheGapIsRecomputed("PT000190", 12, 3, 7,
                             "18 mmol/L", "24 mmol/L"),
        AsTheGapIsRecomputed("PT000190", 12, 4, 7,
                             "16 mmol/L", "21 mmol/L"),
        AsTheGapIsRecomputed("PT000190", 12, 5, 7,
                             "16 mmol/L", "20 mmol/L"),
        AsTheGapIsRecomputed("PT000250", 12, 0, 7,
                             "20 mmol/L", "28 mmol/L"),
        AsTheGapIsRecomputed("PT000250", 12, 1, 7,
                             "18 mmol/L", "24 mmol/L"),
        AsTheGapIsRecomputed("PT000250", 12, 2, 7,
                             "15 mmol/L", "20 mmol/L"),
        AsTheGapIsRecomputed("PT000250", 12, 3, 7,
                             "14 mmol/L", "18 mmol/L"),
        AsTheGapIsRecomputed("PT000250", 12, 4, 7,
                             "13 mmol/L", "18 mmol/L"),
        AsTheGapIsRecomputed("PT000250", 12, 5, 7,
                             "12 mmol/L", "18 mmol/L"),
        AsTheGapIsRecomputed("PT000283", 11, 0, 2,
                             "20 mEq/L", "31 mEq/L"),
        AsTheGapIsRecomputed("PT000457", 13, 0, 7,
                             "22 mmol/L", "30 mmol/L"),
        AsTheGapIsRecomputed("PT000457", 13, 4, 7,
                             "18 mmol/L", "25 mmol/L"),
        AsTheGapIsRecomputed("PT000457", 13, 5, 7,
                             "15 mmol/L", "21 mmol/L"),
        AsTheGapIsRecomputed("PT000457", 13, 6, 7,
                             "12 mmol/L", "17 mmol/L"),
        AsTheGapIsRecomputed("PT000457", 13, 7, 7,
                             "10 mmol/L", "14 mmol/L"),
    ),
    "eval": (
        AsTheGapIsRecomputed("EV000148", 25, 3, 2,
                             "22 mmol/L", "25 mmol/L"),
        AsTheGapIsRecomputed("EV000148", 25, 4, 2,
                             "18 mmol/L", "24 mmol/L"),
        AsTheGapIsRecomputed("EV000148", 25, 5, 2,
                             "15 mmol/L", "22 mmol/L"),
        AsTheGapIsRecomputed("EV000148", 25, 6, 2,
                             "12 mmol/L", "20 mmol/L"),
        AsTheGapIsRecomputed("EV000148", 25, 7, 2,
                             "10 mmol/L", "16 mmol/L"),
    ),
}


class AsTheQuoteFollows(NamedTuple):
    """One sentence quoting a gap that has been recomputed, and how often it says it."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str
    times: int


AS_THE_QUOTE_FOLLOWS: Dict[str, Tuple[AsTheQuoteFollows, ...]] = {
"train": (
        AsTheQuoteFollows("PT000005", 9, "daily_notes",
                          "anion gap 16", "anion gap 20", 1),
        AsTheQuoteFollows("PT000005", 9, "daily_notes",
                          "anion gap 14", "anion gap 18", 1),
        AsTheQuoteFollows("PT000005", 9, "daily_notes",
                          "anion gap 12", "anion gap 16", 2),
        AsTheQuoteFollows("PT000031", 10, "objective",
                          "anion gap 20", "anion gap 24", 1),
        AsTheQuoteFollows("PT000041", 12, "daily_notes",
                          "anion gap 20", "anion gap 23", 1),
        AsTheQuoteFollows("PT000041", 12, "daily_notes",
                          "anion gap 15", "anion gap 19", 1),
        AsTheQuoteFollows("PT000041", 12, "daily_notes",
                          "anion gap 12", "anion gap 15", 1),
        AsTheQuoteFollows("PT000169", 21, "daily_notes",
                          "anion gap 12", "anion gap 17", 1),
        AsTheQuoteFollows("PT000182", 13, "assessment",
                          "anion gap 22", "anion gap 31", 1),
        AsTheQuoteFollows("PT000190", 12, "assessment",
                          "anion gap 24", "anion gap 34", 1),
        AsTheQuoteFollows("PT000250", 12, "daily_notes",
                          "anion gap 20", "anion gap 28", 1),
    ),
    "eval": (
    ),
}


def the_figure_in(written: Any) -> Optional[float]:
    """The number in a recorded reading, or `None` where it holds none."""
    found = A_FIGURE.search(str(written if written is not None else ""))
    return float(found.group(0)) if found else None


def the_metric_named(metrics: Any, named: re.Pattern) -> Optional[Dict[str, Any]]:
    """The first metric of a panel whose name reads the way a pattern does."""
    return next((metric for metric in metrics or []
                 if named.search(str(metric.get("name") or ""))), None)


def the_gap_of(metrics: Any) -> Optional[float]:
    """What a panel's own electrolytes make its anion gap, or `None` where one cannot be read."""
    read = [the_figure_in((the_metric_named(metrics, named) or {}).get(WHERE_THE_VALUE_IS))
            for named in (AS_SODIUM_IS_NAMED, AS_CHLORIDE_IS_NAMED, AS_BICARBONATE_IS_NAMED)]
    if any(figure is None for figure in read):
        return None
    sodium, chloride, bicarbonate = read
    return sodium - chloride - bicarbonate


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def recomputed(event: Dict[str, Any], row: AsTheGapIsRecomputed) -> bool:
    """Write one anion gap to the arithmetic of its own panel, in place.

    Args:
        event: The visit whose panel is rewritten in place.
        row: Where the gap sits and the two readings of it.

    Returns:
        Whether the gap was written, which is `False` once it already reads the new one.

    Raises:
        ValueError: If the metric is gone, or reads neither value.
    """
    panels = event.get("lab_results") or []
    metrics = panels[row.panel].get("metrics") or [] if row.panel < len(panels) else []
    metric = metrics[row.metric] if row.metric < len(metrics) else None
    if metric is None:
        msg = f"{row.mrn} visit {row.at} has no metric {row.metric} in panel {row.panel}"
        raise ValueError(msg)
    written = metric.get(WHERE_THE_VALUE_IS)
    if written == row.instead:
        return False
    if written != row.was:
        msg = f"{row.mrn} visit {row.at} reads {written!r}, not {row.was!r}"
        raise ValueError(msg)
    metric[WHERE_THE_VALUE_IS] = row.instead
    return True


def the_quotes_followed(event: Dict[str, Any], rows: Tuple[AsTheQuoteFollows, ...]) -> int:
    """Substitute every quoted gap of one field at once, in place.

    One field can quote several gaps, and a figure one substitution writes can be a figure another
    was looking for: PT000005's notes move an anion gap of 12 to 16 where another sentence moves 16
    to 20. So the substitutions are counted against the field as it stands, then made through a
    placeholder, and no substitution can read another's output. For the same reason a field that is
    already settled cannot be recognised by the absence of the old figures -- one of them is
    another substitution's output -- so it is recognised by every new figure being there instead.

    Args:
        event: The visit whose note is rewritten in place.
        rows: Every measured quotation of one field of that visit.

    Returns:
        How many quotations were substituted.

    Raises:
        ValueError: If a field does not quote a figure as often as it was measured to.
    """
    note = (event.get("note") or {}).get("note") or {}
    field = rows[0].field
    written = note.get(field) or ""
    if all(written.count(row.was) == row.times for row in rows):
        pass
    elif all(written.count(row.instead) >= row.times for row in rows):
        return 0
    else:
        wrong = next(row for row in rows if written.count(row.was) != row.times)
        msg = (f"{wrong.mrn} visit {wrong.at} {field} says {wrong.was!r} "
               f"{written.count(wrong.was)} times, not {wrong.times}")
        raise ValueError(msg)
    for position, row in enumerate(rows):
        written = written.replace(row.was, f"\x00{position}\x00")
    for position, row in enumerate(rows):
        written = written.replace(f"\x00{position}\x00", row.instead)
    note[field] = written
    return len(rows)


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Make one cohort's anion gaps the arithmetic of their own electrolytes.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    chart = json.loads(path.read_text(encoding="utf-8"))
    counts: Dict[str, int] = {}
    for row in AS_THE_GAP_IS_RECOMPUTED[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        if recomputed(event, row):
            counts["a gap that was not its own arithmetic"] = counts.get(
                "a gap that was not its own arithmetic", 0) + 1
    quoted: Dict[tuple, list] = {}
    for quote in AS_THE_QUOTE_FOLLOWS[cohort]:
        quoted.setdefault((quote.mrn, quote.at, quote.field), []).append(quote)
    for (mrn, at, _), rows in quoted.items():
        event = the_visit_at(chart.get(mrn) or [], at)
        if event is None:
            msg = f"No visit {at} of {mrn}"
            raise ValueError(msg)
        followed = the_quotes_followed(event, tuple(rows))
        if followed:
            counts["a sentence quoting a gap that moved"] = counts.get(
                "a sentence quoting a gap that moved", 0) + followed
    if counts and not dry_run:
        write(path, chart)
    return counts


def main() -> None:
    """Let every anion gap be the arithmetic of the electrolytes beside it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
