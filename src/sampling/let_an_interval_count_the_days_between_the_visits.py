"""Count an interval off the record's own dates.

Forty notes date an earlier event by an interval the chart's own offsets contradict, and
eighteen of them give the game away: the figure is the visit's own `date_offset`. "Patient presents
255 days after her last documented clinic encounter" sits at -255 days and its previous visit is
forty-five days back; "65 days after his last visit (-65 days)" sits at -65 and its previous visit
is a fortnight back. The template asked for an interval and was handed an offset.

The other twenty-two are plain miscounts in the same clause -- six weeks written over three months, five
years over one -- and three of those state the interval twice and disagree with themselves: one
reads "unchanged over the past two years since his last clinic review 1.4 years ago" about a review
five months earlier.

Which earlier visit a claim counts from is the claim's own business, and most of them say: "his
previous visit", "her last neurology review", "his initial consultation for academic stress and
burnout". Five point at a visit the record does not hold -- a phimosis consultation in a chart of
bronchitis, psychosis and bladder cancer; a post-surgical review in a record with no surgery; a
previous hearing-loss review at the visit that first finds the hearing loss -- and there the clause
is what is wrong, so it comes out and the sentence keeps its complaint.

Each row names the visit it counts from, and the test re-derives the figure from that visit's
offset rather than trusting the words, so a later re-dating cannot leave these behind.

Measured and left alone:

* **PT000309's "six months after the initial head injury".** Its own visit is the earliest the
  injury appears in and the chart begins thirty days before it, so the injury predates the record.
  An interval to an event the chart never held is unverifiable, not wrong.
* **PT000274's "three months since the last seizure".** The visit is the first and only one that
  codes the epilepsy, so the seizure it counts from is inside its own history.
* **Twenty-one further claims** whose figure matches the gap to some earlier visit other than the
  immediately preceding one, which is the claim pointing at that visit and counting correctly.

Usage:
    python src/sampling/let_an_interval_count_the_days_between_the_visits.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": "emr.json", "eval": "emr_eval.json"}
# A claim whose clause is struck rather than recounted, because the visit it counts from is one
# the record does not hold.
NO_VISIT_TO_COUNT_FROM: Optional[int] = None


class AnIntervalMiscounted(NamedTuple):
    """One interval claim, the visit it counts from, and the two readings of it."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str
    counts_from: Optional[int]


AN_INTERVAL_MISCOUNTED: Tuple[AnIntervalMiscounted, ...] = (
    # --- the figure is the visit's own offset
    # Her presbycusis is found at this visit and at no earlier one, so there is no previous
    # hearing-loss review to count from and the decline the next sentence describes is the
    # history she brings.
    AnIntervalMiscounted(
        "PT000006", 20, "subjective",
        "Chantal presents 10 months after her previous outpatient review for age‑related "
        "hearing loss.",
        "Chantal presents for a first review of age‑related hearing loss.",
        NO_VISIT_TO_COUNT_FROM),
    # A chart of bronchitis, an acute psychotic episode and a bladder carcinoma holds no phimosis
    # consultation. The complaint and its three months stand on their own.
    AnIntervalMiscounted(
        "PT000154", 4, "subjective",
        "presents today (9 months after his initial phimosis consultation) with persistent",
        "presents today with persistent",
        NO_VISIT_TO_COUNT_FROM),
    # The visit that first codes her chronic lower back pain cannot be sixteen months after it.
    AnIntervalMiscounted(
        "EV000119", 5, "subjective",
        "Patient presents to the outpatient clinic 16 months after her initial chronic lower "
        "back pain diagnosis.",
        "Patient presents to the outpatient clinic with chronic lower back pain.",
        NO_VISIT_TO_COUNT_FROM),
    # Her record holds no surgery, and the visit a day earlier is a post-stroke disability review.
    AnIntervalMiscounted(
        "PT000381", 2, "subjective",
        "Deborah presents for her routine breast cancer follow‑up, now approximately 12 "
        "months after her initial post‑surgical review.",
        "Deborah presents for her routine breast cancer follow‑up.",
        NO_VISIT_TO_COUNT_FROM),
    # The index stroke is one the chart carries as history: its first visit, eight years before
    # this one, already codes a previous cerebral infarction. The parenthetical dates the last
    # rehabilitation review against it and cannot be right; the review itself is in the record.
    AnIntervalMiscounted(
        "PT000288", 20, "subjective",
        "since the last rehabilitation review (approximately six weeks after the index ischaemic "
        "stroke) her mother",
        "since the last rehabilitation review her mother",
        NO_VISIT_TO_COUNT_FROM),
    # The rest count from a visit the record holds, and the figure is the gap to it.
    AnIntervalMiscounted("PT000078", 16, "subjective",
                         "approximately 1 month after her previous review",
                         "approximately 5 months after her previous review", 13),
    AnIntervalMiscounted("PT000231", 3, "subjective",
                         "11 months after his previous visit", "1 month after his previous visit", 2),
    AnIntervalMiscounted("PT000244", 2, "subjective",
                         "14 months after his initial presentation",
                         "18 days after his initial presentation", 1),
    AnIntervalMiscounted("PT000244", 10, "subjective",
                         "six months after his initial presentation with phimosis",
                         "two months after his initial presentation with phimosis", 6),
    AnIntervalMiscounted("PT000294", 16, "subjective",
                         "1 month after his previous visit",
                         "2 weeks after his previous visit", 15),
    AnIntervalMiscounted("PT000348", 2, "subjective",
                         "five years after her initial diagnosis",
                         "one year after her initial diagnosis", 1),
    AnIntervalMiscounted("PT000369", 25, "subjective",
                         "three weeks after her previous visit",
                         "nine days after her previous visit", 24),
    AnIntervalMiscounted("PT000384", 2, "subjective",
                         "five years after his initial diagnosis",
                         "one year after his initial diagnosis", 1),
    AnIntervalMiscounted("PT000407", 8, "subjective",
                         "255 days after her last documented clinic encounter",
                         "45 days after her last documented clinic encounter", 6),
    AnIntervalMiscounted("PT000414", 17, "subjective",
                         "approximately one month after the previous visit",
                         "approximately two months after the previous visit", 16),
    AnIntervalMiscounted("PT000484", 2, "objective",
                         "6 weeks after the initial presentation",
                         "2 weeks after the initial presentation", 1),
    AnIntervalMiscounted("PT000498", 4, "subjective",
                         "7 weeks after his initial consultation for academic stress",
                         "10 months after his initial consultation for academic stress", 2),
    AnIntervalMiscounted("PT000681", 3, "subjective",
                         "six months after the previous visit",
                         "one month after the previous visit", 2),
    AnIntervalMiscounted("PT000706", 2, "subjective",
                         "five years after his previous outpatient review",
                         "one year after his previous outpatient review", 1),
    # The leading space keeps the new reading out of the old one: "2 months" sits inside
    # "12 months", and a row whose replacement its own anchor contains never settles.
    AnIntervalMiscounted("PT001416", 2, "subjective",
                         " 12 months after the initial onchocerciasis diagnosis (previous visit)",
                         " 2 months after the initial onchocerciasis diagnosis (previous visit)", 1),
    AnIntervalMiscounted("EV000050", 5, "subjective",
                         "approximately 16 months after her previous recorded visit",
                         "approximately 1 month after her previous recorded visit", 4),
    AnIntervalMiscounted("EV000104", 4, "subjective",
                         "23 months after her last visit", "13 months after her last visit", 3),
    AnIntervalMiscounted("EV000153", 3, "subjective",
                         "two years after her first course", "one year after her first course", 1),
    AnIntervalMiscounted("EV000167", 8, "subjective",
                         "22 months after his last visit", "14 months after his last visit", 7),
    AnIntervalMiscounted("EV000241", 2, "subjective",
                         "two months after her initial presentation with fever",
                         "four months after her initial presentation with fever", 1),
    # --- the figure is a plain miscount
    AnIntervalMiscounted("PT000041", 7, "subjective",
                         "approximately 6 weeks since her previous visit",
                         "approximately 3 months since her previous visit", 6),
    AnIntervalMiscounted("PT000193", 2, "subjective",
                         "over the past three months since his last follow‑up",
                         "over the past seven months since his last follow‑up", 1),
    AnIntervalMiscounted("PT000200", 25, "subjective",
                         "approximately six weeks after his previous review",
                         "approximately three months after his previous review", 24),
    AnIntervalMiscounted("PT000323", 6, "subjective",
                         "over the past three months since her last visit",
                         "over the past six months since her last visit", 5),
    AnIntervalMiscounted("PT000727", 5, "subjective",
                         "three months since his last review", "six months since his last review", 4),
    AnIntervalMiscounted("EV000251", 3, "subjective",
                         "three months since his last visit",
                         "eleven months since his last visit", 2),
    # Her second meningitis is thirteen months after the first, and the subjective and the
    # assessment both put it at twenty -- which is the first visit's own offset.
    AnIntervalMiscounted("PT001141", 2, "subjective",
                         "approximately twenty months ago she was treated",
                         "approximately thirteen months ago she was treated", 1),
    AnIntervalMiscounted("PT001141", 2, "assessment",
                         "approximately twenty months after the prior episode",
                         "approximately thirteen months after the prior episode", 1),
    # His first course is at visit 7 and this relapse at visit 18, eleven months later. "Two
    # years" is how long ago that first course is from today, not from the visit writing it.
    AnIntervalMiscounted("EV000164", 18, "subjective",
                         "pulmonary tuberculosis approximately two years ago",
                         "pulmonary tuberculosis approximately eleven months ago", 7),
    AnIntervalMiscounted("EV000164", 18, "assessment",
                         "two years after a course completed under directly observed therapy",
                         "eleven months after a course completed under directly observed therapy",
                         7),
    # --- the clause states the interval twice, or states the earlier visit's offset beside it
    # "two years" and "1.4 years" about one review five months back. One figure is enough.
    AnIntervalMiscounted(
        "EV000099", 6, "subjective",
        "persisted unchanged over the past two years since his last clinic review 1.4 years "
        "ago.",
        "persisted unchanged over the past five months since his last clinic review.", 4),
    # The parenthetical names the previous visit's offset, and had this visit's own in it.
    AnIntervalMiscounted("EV000387", 5, "subjective",
                         "65 days after his last visit (‑65 days)",
                         "15 days after his last visit (‑80 days)", 4),
    AnIntervalMiscounted("PT000034", 6, "subjective",
                         "3 months after his previous visit (‑39 months)",
                         "6 months after his previous visit (‑48 months)", 5),
    # The previous visit's LDL was 115, not 148, and it was six months before this one.
    AnIntervalMiscounted(
        "PT000458", 6, "subjective",
        "3 months after her previous visit (at which time LDL was 148 mg/dL)",
        "6 months after her previous visit (at which time LDL was 115 mg/dL)", 5),
    # --- round 30's four
    # Her prosthetic reviews are 29 days apart, and the later one puts a year between them.
    AnIntervalMiscounted("PT000197", 12, "subjective",
                         "at her last prosthetic review 12 months ago",
                         "at her last prosthetic review one month ago", 11),
    # The urinary tract infection it recalls is six months back, not a few weeks.
    AnIntervalMiscounted("PT000234", 7, "subjective",
                         "the urinary tract infection he experienced a few weeks ago",
                         "the urinary tract infection he experienced six months ago", 6),
    # "Sixteen months" is visit 1's own offset from today; the gap between the two cholera
    # outbreaks is seven weeks.
    AnIntervalMiscounted("EV000393", 2, "subjective",
                         "a prior episode of cholera approximately sixteen months ago",
                         "a prior episode of cholera approximately seven weeks ago", 1),
)


def the_note_recounted(visit: Dict, row: AnIntervalMiscounted) -> bool:
    """Write one interval claim the way the record's dates have it.

    Args:
        visit: The encounter holding the claim.
        row: The claim, and the visit it counts from.

    Returns:
        `True` where the passage moved, `False` where it already read that way.
    """
    note = (visit.get("note") or {}).get("note")
    if not isinstance(note, dict) or row.field not in note:
        return False
    passage = note[row.field]
    if row.instead in passage:
        return False
    if row.was not in passage:
        msg = f"{row.mrn} E{row.at} does not read {row.was!r}"
        raise ValueError(msg)
    note[row.field] = passage.replace(row.was, row.instead)
    return True


def _settle(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Recount every miscounted interval in one cohort.

    Args:
        cohort: "main" or "eval".
        dry_run: Where true, nothing is written.

    Returns:
        How many claims moved, and in how many records.
    """
    path = DATA_DIR / COHORT_FILES[cohort]
    charts = json.loads(path.read_text())
    moved, records = 0, set()
    for row in AN_INTERVAL_MISCOUNTED:
        chart = charts.get(row.mrn)
        if chart is None:
            continue
        for visit in chart:
            if (visit.get("metadata") or {}).get("event_index") != row.at:
                continue
            if the_note_recounted(visit, row):
                moved += 1
                records.add(row.mrn)
    if moved and not dry_run:
        write(path, charts)
    return {"an interval counted off the record's dates": moved,
            "records": len(records)} if moved else {}


def main() -> None:
    """Recount the intervals in both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps({cohort: _settle(cohort, args.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
