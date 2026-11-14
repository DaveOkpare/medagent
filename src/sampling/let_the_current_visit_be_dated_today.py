"""Let the visit a note is written at be dated today, not at its own offset.

Ten notes write the generator's own offset into their prose. Seven write "(current visit)"
and six of those put a date against it; four more open a field with "Date of visit:" and the
offset after it. One is the corpus's
own phrasing -- PT000346's plan chronology reads "- Today (current visit):" -- and that is what
the others are read against.

Two shapes. Four notes open the patient's own account with the offset as a label, where the
label carries nothing the sentence does not: PT000250's "54 months ago (current visit) Victoria
reports..." and PT000437's "4 months ago (current visit): Grace reports..." read as themselves
without it, PT000389's opened a routine review the same way, and PT000032's left a sentence with
no subject, which the next sentence's "He denies" supplies.

Two more are a row inside a chronology the note lists, where the visit's own offset reads as a
past entry in its own timeline. Those rows are dated today, as PT000346 dates its.

The four "Date of visit:" openings are the same leak with the mask off, one of them writing the
offset as a signed number of months. Each is deleted whole, because what follows reads as the
note's own opening -- "The patient is accompanied by his son", "Vitals: BP 148/90 mmHg" -- and
the parenthetical the leak carries (a routine follow-up, an outpatient review) is the visit's
`setting` and `acuity` restated.

A problem list marking which entry belongs to this visit is not one of these: PT000308's
"Lateral ankle ligament sprain (current visit)" names no date and is left alone.

Usage:
    python src/sampling/let_the_current_visit_be_dated_today.py
"""

import json
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

from data import corpus_files

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
BETWEEN_A_FIGURE_AND_ITS_UNIT = "\u202f"
A_NON_BREAKING_HYPHEN = "\u2011"
HOW_THE_CORPUS_DATES_TODAY = "Today (current visit)"


class AsTheVisitIsDated(NamedTuple):
    """One label that dated the current visit at the offset the metadata already carries."""

    mrn: str
    at: int
    field: str
    said: str
    read_as: str


AS_THE_VISIT_IS_DATED: Dict[str, Tuple[AsTheVisitIsDated, ...]] = {
    "train": (
        # The label left the sentence without a subject, so it reads as the next one does.
        AsTheVisitIsDated("PT000032", 17, "subjective",
                          "09 months ago (current visit):loss of interest",
                          "He reports loss of interest"),
        AsTheVisitIsDated("PT000250", 4, "subjective",
                          "54 months ago (current visit) Victoria reports",
                          "Victoria reports"),
        AsTheVisitIsDated("PT000437", 22, "subjective",
                          "4 months ago (current visit): Grace reports",
                          "Grace reports"),
        AsTheVisitIsDated("PT000389", 21, "subjective",
                          "10 months ago (current visit): Zainab Yakubu",
                          "Zainab Yakubu"),
        AsTheVisitIsDated("PT000192", 5, "subjective",
                          "-42 months (current visit):",
                          f"{HOW_THE_CORPUS_DATES_TODAY}:"),
        AsTheVisitIsDated("PT000458", 4, "assessment",
                          f"- 30{BETWEEN_A_FIGURE_AND_ITS_UNIT}months ago (current visit):",
                          f"- {HOW_THE_CORPUS_DATES_TODAY}:"),
        AsTheVisitIsDated("PT000301", 9, "subjective",
                          "Date of visit: -30 months (current outpatient review). ", ""),
        AsTheVisitIsDated("PT000461", 14, "objective",
                          "Date of visit: 18 months ago (routine hypertension"
                          f" follow{A_NON_BREAKING_HYPHEN}up).\n\n", ""),
    ),
    "eval": (
        AsTheVisitIsDated("EV000072", 3, "subjective",
                          f"Date of visit: -85 months (routine diabetes"
                          f" follow{A_NON_BREAKING_HYPHEN}up). ", ""),
        AsTheVisitIsDated("EV000086", 2, "objective",
                          f"Date of visit: -9{BETWEEN_A_FIGURE_AND_ITS_UNIT}months. ", ""),
    ),
}


def the_visit_at(charts: Dict[str, Any], mrn: str, at: int) -> Optional[Dict[str, Any]]:
    """Return the visit a row addresses, by its own event index rather than its position."""
    return next((event for event in charts.get(mrn) or ()
                 if event["metadata"]["event_index"] == at), None)


def dated_today(event: Dict[str, Any], row: AsTheVisitIsDated) -> int:
    """Rewrite one label so it dates the visit it sits in, in place.

    Returns:
        How many times the label was replaced, which is nought once it has settled.
    """
    body = (event.get("note") or {}).get("note") or {}
    said = body.get(row.field)
    if not isinstance(said, str) or row.said not in said:
        return 0
    body[row.field] = said.replace(row.said, row.read_as)
    return said.count(row.said)


def _cohort(cohort: str) -> int:
    """Date every label one cohort's roster names.

    Raises:
        ValueError: If a measured visit is no longer in the chart.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    charts = json.loads(path.read_text(encoding="utf-8"))
    dated = 0
    for row in AS_THE_VISIT_IS_DATED[cohort]:
        event = the_visit_at(charts, row.mrn, row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        dated += dated_today(event, row)
    if dated:
        corpus_files.write(path, charts)
    return dated


def main() -> Dict[str, int]:
    """Date every current visit the roster names.

    Returns:
        How many labels were dated in each cohort, empty where none were.
    """
    return {cohort: dated for cohort in CHART_FILES if (dated := _cohort(cohort))}


if __name__ == "__main__":
    print(main())
