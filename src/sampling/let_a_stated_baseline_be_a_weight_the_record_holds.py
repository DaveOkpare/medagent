"""Let a stated baseline be a weight the record holds.

A note that compares today's weight with an earlier one makes a claim the chart can check. One
hundred and seventeen notes make it, and **seventy are a patient's report** -- "down from her
baseline 30.2 kg", "his usual weight of about 70 kg", "down from 95 kg six months ago". Those are
left whole: PT000558 and PT000583 each hold one in a single-visit record, where no chart figure
could ever support it, so reporting a prior weight is this corpus's own idiom and not a fault.

What the chart does refute is a clause that **names the record as its source** -- "at previous
visit", "recorded at last visit", "at baseline", "previous documented weight" -- and then states a
figure the record does not hold. That is forty-five clauses in thirty-nine records, and the repair
is always a figure already in the chart.

**Seven misquote the cited visit.** PT000005's visit 11 says "down from 85 kg at the previous
visit" where that visit weighed 95; EV000034's says 21.0 where its own previous visit says 21.6.
The direction is right and only the figure moves.

**Ten name the wrong visit for a real change.** PT000403's visit 8 claims a fall from 17.8 kg "at
baseline" when baseline is 13.3 -- but the chart holds 17.1 kg ten months earlier and 16.0 kg
today, so the fall is real and the clause re-points onto it. PT000394's 114.5 kg is its own patient
header, not any visit; the chart's heaviest reading is 106 kg, and the 12.5 kg loss its subjective
and assessment both compute from the header figure becomes the 4 kg the chart records.

**Twenty-one compare today with a visit that weighed the same.** PT000457's visit 10 says "down
from 96 kg at previous visit" with 92 kg recorded at that visit and at this one. There is no change
to report and no figure to substitute, so the comparison comes out -- a parenthetical, which leaves
the sentence stating the weight, the height and the BMI exactly as the corpus's commonest form does.

**Twelve of those are a growing child.** A child whose every recorded weight rises cannot be down
from a figure above all of them, so the clause is refuted whether or not it cites the record.
Three name a birth weight the record contradicts outright: 15.2 kg for a three-year-old
(PT000196), 14 kg for another (EV000111), and 7.8 kg for PT000064's infant, whose own first visit
two days after birth records 3.9 kg. That one keeps its clause, reversed onto the record's figure,
because the corpus writes "(up from 3.4 kg at initial visit)" fifty times over.

**Two took the patient header's weight for the note's own.** PT000326's first visit prints "Weight
now 6.1 kg (up from 3.4 kg at initial visit)" -- 6.1 kg is the header's weight today and 3.4 kg is
this visit's. The infant was two days old here, 3.4 kg and 48 cm, and reaches 6.1 kg by the end of
the record, so the series is sound and only the sentence read the wrong row. PT000351 is the same
shape.

**Five cite a previous visit on a first encounter.** The figure stands as a report; the claim that
the record holds it does not, so "up from 102 kg at previous visit" becomes "up from a previously
reported 102 kg".

Measured and left alone besides the seventy reports: the patient header's `weight_kg` differs from
the last recorded visit in 313 of 1,407 records by a median of 0.9 kg, which is drift rather than a
class, so no header moves here.

Usage:
    python src/sampling/let_a_stated_baseline_be_a_weight_the_record_holds.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}


class AStatedBaseline(NamedTuple):
    """One weight comparison, as the note writes it and as the record supports it."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


# The cited visit records a weight, and the clause quotes a different one.
MISQUOTES_THE_CITED_VISIT: Tuple[AStatedBaseline, ...] = (
    AStatedBaseline("PT000005", 12, "objective",
                    "down from 85 kg at the previous visit",
                    "down from 95 kg at the previous visit"),
    AStatedBaseline("PT000016", 6, "objective",
                    "up from 44.2 kg at the prior visit",
                    "up from 44.7 kg at the prior visit"),
    AStatedBaseline("PT000171", 11, "subjective",
                    "up from his previous recorded weight of 71.3 kg",
                    "up from his previous recorded weight of 78.5 kg"),
    AStatedBaseline("PT000218", 3, "objective",
                    "up from 38.5 kg at last visit",
                    "up from 38.3 kg at last visit"),
    AStatedBaseline("PT000419", 3, "objective",
                    "up from 45.0 kg at previous visit",
                    "up from 45.4 kg at previous visit"),
    AStatedBaseline("PT000499", 3, "plan",
                    "up from 48 kg at last visit",
                    "up from 47.6 kg at last visit"),
    AStatedBaseline("EV000034", 2, "objective",
                    "up from 21.0 kg at previous visit",
                    "up from 21.6 kg at previous visit"),
)

# The change the clause describes is in the chart, under another visit.
NAMES_THE_WRONG_VISIT: Tuple[AStatedBaseline, ...] = (
    # His heaviest two readings are 112 kg, four and three and a half years before this review;
    # baseline is 95 kg, which he has gained from rather than fallen from.
    AStatedBaseline("PT000045", 9, "assessment",
                    "fallen from 108 kg at baseline to 105 kg",
                    "fallen from 112 kg to 105 kg"),
    # Her first visit is two days after birth and records 3.9 kg, so that is the birth weight the
    # clause wants; at five months she is 6.6 kg, which is a gain.
    AStatedBaseline("PT000064", 5, "objective",
                    "down from birth weight 7.8 kg",
                    "up from birth weight 3.9 kg"),
    AStatedBaseline("PT000086", 8, "objective",
                    "up from 60 kg at previous visit",
                    "up from 58 kg recorded nearly two years earlier"),
    # The 25.2 kg is her profile's current weight, and visit 10 was holding it too until
    # `let_a_childs_growth_record_agree_with_its_chart` read that visit off its neighbours.
    # Her chart runs 21.9 to 22.3 kg either side of this visit, and the note itself reports
    # that the weight "has not increased as expected" and calls the gain suboptimal, so there
    # is no fall to report and the clause states what the rest of the note does.
    AStatedBaseline("PT000137", 12, "objective",
                    "down from 25.2 kg recorded at baseline six months earlier",
                    "unchanged from 22.1 kg recorded at the previous visit"),
    AStatedBaseline("PT000181", 7, "objective",
                    "up from 30.0 kg at last visit",
                    "up from 27.4 kg recorded three months earlier"),
    # The parenthesis this clause opens is never closed, and swallows the height and the MUAC.
    AStatedBaseline("PT000247", 10, "objective",
                    "up from 15.5 kg at last visit, Height",
                    "up from 15.8 kg recorded ten months earlier), Height"),
    AStatedBaseline("PT000394", 18, "objective",
                    "down from 114.5 kg at baseline",
                    "down from 106 kg recorded three months earlier"),
    AStatedBaseline("PT000394", 18, "subjective",
                    "he has intentionally lost about 12.5 kg since the previous visit",
                    "he has intentionally lost about 4 kg over the past few months"),
    AStatedBaseline("PT000394", 18, "assessment",
                    "recent intentional weight loss of ~12.5 kg",
                    "recent intentional weight loss of ~4 kg"),
    AStatedBaseline("PT000403", 8, "objective",
                    "down from 17.8 kg at baseline",
                    "down from 17.1 kg recorded ten months earlier"),
    AStatedBaseline("PT000403", 13, "objective",
                    "up from 15.8 kg at previous visit",
                    "up from 16.1 kg recorded a month earlier"),
    AStatedBaseline("PT000718", 3, "objective",
                    "down from 73.5 kg at his last visit",
                    "down from 71.5 kg recorded four years earlier"),
)

# The cited visit weighed what this one weighs, so there is no change to state.
NO_CHANGE_TO_REPORT: Tuple[AStatedBaseline, ...] = (
    AStatedBaseline("PT000021", 7, "objective",
                    " (down from previous documented weight of 12.1 kg)", ""),
    AStatedBaseline("PT000021", 11, "objective",
                    " (down from 12.1 kg recorded at previous visit)", ""),
    AStatedBaseline("PT000050", 10, "objective",
                    " (up from 50.3 kg at previous visit)", ""),
    AStatedBaseline("PT000086", 3, "objective", " (down from 60 kg at previous visit)", ""),
    AStatedBaseline("PT000100", 2, "objective", " (up from 4.5 kg at last visit)", ""),
    AStatedBaseline("PT000275", 3, "objective", " (down from 21.1 kg baseline)", ""),
    AStatedBaseline("PT000275", 6, "objective",
                    " (down from 21.1 kg recorded 7 months earlier)", ""),
    AStatedBaseline("PT000282", 19, "objective", " (up from recorded baseline 58 kg)", ""),
    AStatedBaseline("PT000344", 7, "objective", " (up from 65.9 kg at prior visit)", ""),
    AStatedBaseline("PT000359", 3, "objective",
                    " (down from 15.9 kg 6 months ago, ≈4 % loss)", ""),
    AStatedBaseline("PT000362", 2, "objective",
                    " (down from 16 kg recorded at last visit)", ""),
    AStatedBaseline("PT000362", 8, "objective", " (down from 16.0 kg at previous visit)", ""),
    AStatedBaseline("PT000370", 7, "objective", " (down from 12.5 kg baseline)", ""),
    AStatedBaseline("PT000409", 2, "objective", " (down from 78 kg at previous visit)", ""),
    AStatedBaseline("PT000453", 9, "objective", " (up from 71.4 kg at baseline)", ""),
    AStatedBaseline("PT000457", 11, "objective", " (down from 96 kg at previous visit)", ""),
    # Here the parenthesis carries a second claim, which the chart does support.
    AStatedBaseline("PT000196", 8, "objective",
                    "(down from 15.2 kg recorded at birth, stable for age)", "(stable for age)"),
    AStatedBaseline("EV000049", 4, "objective", " (down from 15.6 kg baseline)", ""),
    AStatedBaseline("EV000086", 4, "objective", " (down from 10.0 kg baseline)", ""),
    AStatedBaseline("EV000111", 5, "objective", " (down from 14 kg recorded at birth)", ""),
    AStatedBaseline("PT000454", 2, "objective", "Weight 3.5 kg (previous 3.2 kg), height",
                    "Weight 1.9 kg, height"),
)

# The note printed the patient header's weight for today's and demoted today's to a baseline.
READS_THE_HEADER_FOR_THE_VISIT: Tuple[AStatedBaseline, ...] = (
    AStatedBaseline("PT000326", 1, "objective",
                    "Weight now 6.1 kg (up from 3.4 kg at initial visit).", "Weight 3.4 kg."),
    AStatedBaseline("PT000351", 1, "objective",
                    "Weight 5.0 kg (up from 3.7 kg at previous visit).", "Weight 3.7 kg."),
)

# A first encounter cannot cite a previous visit, so the figure stands as a report.
CITES_A_VISIT_THE_CHART_LACKS: Tuple[AStatedBaseline, ...] = (
    AStatedBaseline("PT000055", 1, "objective",
                    "up from 70 kg at previous visit three years ago",
                    "up from 70 kg three years ago"),
    AStatedBaseline("PT000181", 1, "objective",
                    "up from 24.1 kg at prior visit", "up from a previously reported 24.1 kg"),
    AStatedBaseline("PT000195", 1, "objective",
                    "up from 102 kg at previous visit",
                    "up from a previously reported 102 kg"),
    AStatedBaseline("PT000455", 3, "objective",
                    "up from 22.8 kg at the previous visit",
                    "up from a previously reported 22.8 kg"),
    AStatedBaseline("EV000072", 1, "objective",
                    "up from 84.0 kg at the previous visit 9 months ago",
                    "up from 84.0 kg 9 months ago"),
)

# A sentence elsewhere in the same note arguing from the figure that moved.
ARGUES_FROM_THE_MOVED_FIGURE: Tuple[AStatedBaseline, ...] = (
    # Her chart runs 65 kg down to 60 and never records a gain, so the progression answers to the
    # body mass index the same sentence pair already names.
    AStatedBaseline("PT000050", 10, "subjective", ", especially after a recent weight gain", ""),
    AStatedBaseline("PT000050", 10, "assessment",
                    "with clinical progression likely related to recent weight gain",
                    "with clinical progression likely related to her raised body mass index"),
    AStatedBaseline("PT000021", 11, "assessment",
                    "Nutritional status – mild weight loss relative to previous baseline, "
                    "requires close monitoring.",
                    "Nutritional status – weight gain has slowed relative to earlier in the "
                    "year, requires close monitoring."),
    AStatedBaseline("PT000326", 1, "assessment",
                    "Growth appropriate for age after catch‑up weight gain.",
                    "Growth appropriate for age."),
    AStatedBaseline("PT000403", 8, "subjective",
                    " (weight now 16.0 kg, down from previous visit)", ""),
    # Her two visits are a day apart and both record 1.9 kg, the weight
    # `let_the_preterm_weight_follow_its_stated_birth_weight` reads off her stated birth weight.
    AStatedBaseline("PT000454", 2, "subjective",
                    "Weight has increased from 3.2 kg to 3.5 kg since the last visit, but",
                    "Weight has held at 1.9 kg since yesterday's review, and"),
    # The span here is `let_a_phrase_not_outlive_the_patient_it_is_about`'s, shortened to the
    # infant's own week of life, so only the share computed from the 3.2 kg comes out.
    AStatedBaseline("PT000454", 2, "assessment",
                    "modest weight gain (≈9 % increase over the past week)",
                    "the modest weight gain recorded over the past week"),
)

EVERY_BASELINE_SETTLED: Tuple[AStatedBaseline, ...] = (
    MISQUOTES_THE_CITED_VISIT + NAMES_THE_WRONG_VISIT + NO_CHANGE_TO_REPORT
    + READS_THE_HEADER_FOR_THE_VISIT + CITES_A_VISIT_THE_CHART_LACKS
    + ARGUES_FROM_THE_MOVED_FIGURE
)


def the_cohort_of(mrn: str) -> str:
    """Which chart a record is written in, which its own prefix says."""
    return "eval" if mrn.startswith("EV") else "train"


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def settled(event: Dict[str, Any], row: AStatedBaseline) -> bool:
    """Write one weight comparison to what the record supports, in place.

    Args:
        event: The visit whose note is rewritten in place.
        row: The comparison as written and as the record supports it.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the note does not hold the old words exactly once.
    """
    note = (event.get("note") or {}).get("note") or {}
    written = note.get(row.field) or ""
    if row.was not in written and row.instead in written:
        return False
    if written.count(row.was) != 1:
        msg = (f"{row.mrn} visit {row.at} {row.field} says {row.was!r} "
               f"{written.count(row.was)} times, not once")
        raise ValueError(msg)
    note[row.field] = written.replace(row.was, row.instead)
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's stated baselines be weights its records hold.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    chart_path = DATA_DIR / CHART_FILES[cohort]
    chart = json.loads(chart_path.read_text(encoding="utf-8"))
    written = 0
    for row in EVERY_BASELINE_SETTLED:
        if the_cohort_of(row.mrn) != cohort:
            continue
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        written += settled(event, row)
    if written and not dry_run:
        write(chart_path, chart)
    return {"a baseline the record does not hold": written} if written else {}


def main() -> None:
    """Let every stated baseline be a weight the record holds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
