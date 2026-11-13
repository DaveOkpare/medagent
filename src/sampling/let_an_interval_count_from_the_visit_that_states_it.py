"""Let an interval count from the visit that states it.

A hundred and twenty-nine notes date a prior encounter of their own chart, and seventy-two of them
name an interval no visit of that chart sits at. The fault has one cause: the generator holds each
visit's date as an offset from today, and a note written at one of those visits restates the offset
as though it were a gap. A visit a year back then says "twelve months ago" of the visit six months
before it, and a visit three years back says "previous review six years ago" of the one six months
before it.

Thirty-eight are not a fault. A record's first visit may cite care from before the record opens --
"his last clinic visit was four years ago for a bacterial skin infection" -- and a chart that begins
two years ago cannot refute it. Those are left alone, and so are the fifteen where the figure points
at no visit but the chart has nothing to say about which one was meant.

The remaining fifty-four take the gap to the visit the sentence means, written in the idiom the
sentence already uses: a figure in words stays in words, a figure in digits stays in digits, and the
unit follows the corpus's own habit of weeks under two months and years over two.

Ten sentences name what happened at the visit they date, and those are dated by that visit rather
than by the nearest one: PT000154's phimosis review, PT000260's last kidney review, PT000231's two
consultations, EV000029's bleeding ulcer, EV000042's skin infection and EV000195's rhinitis each
skip over a nearer visit for an unrelated complaint.

**Four sentences whose repair is not a figure.** PT000026's myalgia visit was the day before, so the
interval becomes a day rather than two months. PT000373's ninth visit is the first his chart records
rectal bleeding at, so the comparison it draws with an earlier visit comes out and the two months he
has had the bleeding stay. PT000959's second visit recalls "a prior admission for cutaneous
anthrax two months ago" at its own offset; anthrax appears nowhere in his record or his profile, and
the clause goes. PT000125's second visit claims fourteen kilograms lost since a visit her chart puts
at 78 kg, the same weight it records that day, and her assessment calls the same loss modest.

**Eleven more the same cause, found by reading rather than by the pattern.** These date an event
instead of a visit -- a surgery, an episode, an admission, a course of antibiotics -- which the
pattern above does not reach. PT000382's bowel surgery was four weeks before the visit describing
it, not eight; PT000318's stroke was four months, not eight; EV000223's azithromycin course was 585
days, not the 1105 that is her first visit's offset; PT000092's ketoacidosis admission was six
months, not fourteen. PT000427's sixth visit carries a leaked generator token -- "Date of visit: -8
months (outpatient follow-up)" -- and its seventh recalls a urinary infection three months ago,
which is the visit it is written at; her chart holds no earlier one, so the recall moves outside the
record where it can stand.

EV000126's "2 weeks ago Nkechi was in intensive care" was reported as a slip and is not one: her
previous visit is twelve days back, which is two weeks.

Usage:
    python src/sampling/let_an_interval_count_from_the_visit_that_states_it.py [--dry-run]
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
BETWEEN_A_FIGURE_AND_ITS_UNIT = " "


class AnIntervalIsSettled(NamedTuple):
    """One passage dating a prior encounter at an interval the chart does not hold."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


AN_INTERVAL_IS_SETTLED: Dict[str, Tuple[AnIntervalIsSettled, ...]] = {
    "train": (
        AnIntervalIsSettled("PT000044", 2, "subjective",
                            'previous visit twelve months ago',
                            'previous visit six months ago'),  # gap 6.0 mo
        AnIntervalIsSettled("PT000050", 10, "subjective",
                            'last visit three months ago',
                            'last visit four weeks ago'),  # gap 1.0 mo
        AnIntervalIsSettled("PT000073", 5, "subjective",
                            'previous visit 4\u202fyears ago',
                            'previous visit 12\u202fmonths ago'),  # gap 12.0 mo
        AnIntervalIsSettled("PT000129", 6, "subjective",
                            'previous visit two months ago',
                            'previous visit three months ago'),  # gap 3.0 mo
        AnIntervalIsSettled("PT000154", 13, "subjective",
                            'last encounter four weeks ago',
                            'last encounter eight months ago'),  # gap 8.08 mo
        AnIntervalIsSettled("PT000159", 17, "subjective",
                            'last visit two months ago',
                            'last visit three months ago'),  # gap 3.0 mo
        AnIntervalIsSettled("PT000162", 2, "assessment",
                            'previous review six years ago',
                            'previous review six months ago'),  # gap 6.0 mo
        AnIntervalIsSettled("PT000186", 11, "assessment",
                            'last review three months ago',
                            'last review five months ago'),  # gap 4.9 mo
        AnIntervalIsSettled("PT000255", 4, "subjective",
                            'last review seven years ago',
                            'last review twelve months ago'),  # gap 12.0 mo
        AnIntervalIsSettled("PT000260", 24, "subjective",
                            'last review of chronic kidney disease 3 months ago',
                            'last review of chronic kidney disease 2 months ago'),  # gap 1.85 mo
        AnIntervalIsSettled("PT000264", 9, "assessment",
                            'previous visit eight months ago',
                            'previous visit four weeks ago'),  # gap 1.0 mo
        AnIntervalIsSettled("PT000276", 2, "subjective",
                            'previous review at 72 months ago',
                            'previous review at 6 months ago'),  # gap 6.0 mo
        AnIntervalIsSettled("PT000281", 20, "subjective",
                            'last visit two months ago',
                            'last visit four weeks ago'),  # gap 1.0 mo
        AnIntervalIsSettled("PT000297", 23, "subjective",
                            'last review two months ago',
                            'last review four weeks ago'),  # gap 1.0 mo
        AnIntervalIsSettled("PT000325", 19, "subjective",
                            'last visit 3 months ago',
                            'last visit 2 weeks ago'),  # gap 0.5 mo
        AnIntervalIsSettled("PT000355", 22, "subjective",
                            'last visit three months ago',
                            'last visit two months ago'),  # gap 2.0 mo
        AnIntervalIsSettled("PT000360", 2, "plan",
                            'previous visit 20\u202fmonths ago',
                            'previous visit 6\u202fmonths ago'),  # gap 6.0 mo
        AnIntervalIsSettled("PT000363", 4, "subjective",
                            'last review (42 months ago',
                            'last review (6 months ago'),  # gap 6.0 mo
        AnIntervalIsSettled("PT000367", 4, "subjective",
                            'previous visit four years ago',
                            'previous visit six months ago'),  # gap 6.0 mo
        AnIntervalIsSettled("PT000369", 18, "subjective",
                            'previous visit 6 months earlier',
                            'previous visit 2 months earlier'),  # gap 2.4 mo
        AnIntervalIsSettled("PT000414", 2, "subjective",
                            'last visit five years ago',
                            'last visit twelve months ago'),  # gap 12.0 mo
        AnIntervalIsSettled("PT000435", 17, "subjective",
                            'prior visit one month ago',
                            'prior visit three months ago'),  # gap 3.0 mo
        AnIntervalIsSettled("PT000444", 7, "subjective",
                            'last visit three months ago',
                            'last visit five months ago'),  # gap 5.0 mo
        AnIntervalIsSettled("PT000156", 4, "subjective",
                            'last visit three months ago',
                            'last visit three weeks ago'),  # gap 0.6 mo
        AnIntervalIsSettled("PT000393", 5, "subjective",
                            'last reviewed six months ago',
                            'last reviewed one week ago'),  # gap 0.2 mo
        AnIntervalIsSettled("PT000400", 4, "subjective",
                            'last reviewed six months ago',
                            'last reviewed one week ago'),  # gap 0.2 mo
        AnIntervalIsSettled("PT000430", 5, "subjective",
                            'last reviewed six months ago',
                            'last reviewed six weeks ago'),  # gap 1.4 mo
        AnIntervalIsSettled("PT000443", 3, "subjective",
                            'last clinic visit six weeks ago',
                            'last clinic visit 13 months ago'),  # gap 12.6 mo
        AnIntervalIsSettled("PT000468", 2, "subjective",
                            'previous admission 8\u202fweeks ago',
                            'previous admission 2\u202fweeks ago'),  # gap 0.5 mo
        AnIntervalIsSettled("PT000701", 2, "subjective",
                            'previous visit five months ago',
                            'previous visit twelve months ago'),  # gap 12.0 mo
        # The myalgia visit was the day before this one, so the interval is a day.
        AnIntervalIsSettled("PT000026", 3, "subjective",
                            'his last visit two months ago for myalgia',
                            'his visit yesterday for myalgia'),
        # Two figures in one sentence, and the record holds a visit for each: the first at
        # eighteen months, the second at six.
        AnIntervalIsSettled("PT000163", 3, "subjective",
                            'previous visits six and five years ago',
                            'previous visits six and eighteen months ago'),
        AnIntervalIsSettled("PT000183", 3, "subjective",
                            'last visit five years ago when diabetes was diagnosed and four '
                            'years ago for cerebral palsy',
                            'last visit eighteen months ago when diabetes was diagnosed and '
                            'six months ago for cerebral palsy'),
        AnIntervalIsSettled("PT000231", 3, "subjective",
                            'chronic insomnia (14 months ago) and a self‑limited fever of '
                            'unknown origin (12 months ago)',
                            'chronic insomnia (3 months ago) and a self‑limited fever of '
                            'unknown origin (4 weeks ago)'),
        # His ninth visit is the first his chart records rectal bleeding at, and his own first
        # sentence has already said how long he has had it.
        AnIntervalIsSettled("PT000373", 9, "subjective",
                            'He says the bleeding is similar to what he described at his '
                            'previous visit three months ago.',
                            'He says the bleeding has not changed since it began.'),
        # Cutaneous anthrax appears nowhere in his record or his profile, and the admission is
        # dated at this visit's own offset.
        AnIntervalIsSettled("PT000959", 2, "subjective",
                            "He mentions a recent episode of Bell's palsy that resolved with "
                            "treatment and recalls a prior admission for cutaneous anthrax two "
                            "months ago.",
                            "He mentions a recent episode of Bell's palsy that resolved with "
                            "treatment."),
        AnIntervalIsSettled("PT000125", 2, "subjective",
                            f'since her last visit five years ago, she has lost approximately 14'
                            f'{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg through dietary changes and '
                            f'increased walking',
                            'since her last visit twelve months ago, she has held her weight '
                            'steady through dietary changes and increased walking'),
        AnIntervalIsSettled("PT000125", 2, "assessment",
                            'modest weight loss achieved since prior visit',
                            'weight held steady since prior visit'),
        AnIntervalIsSettled("PT000382", 2, "subjective",
                            'required surgery eight weeks ago',
                            'required surgery four weeks ago'),
        AnIntervalIsSettled("PT000318", 11, "subjective",
                            'the episode he had eight months ago',
                            'the episode he had four months ago'),
        AnIntervalIsSettled("PT000060", 6, "subjective",
                            'previous visit ten months ago', 'previous visit four months ago'),
        AnIntervalIsSettled("PT000060", 18, "subjective",
                            f'typhoid fever 14{BETWEEN_A_FIGURE_AND_ITS_UNIT}months ago',
                            'typhoid fever twelve months ago'),
        AnIntervalIsSettled("PT000060", 18, "subjective",
                            f'enteric fever 10{BETWEEN_A_FIGURE_AND_ITS_UNIT}months and 8'
                            f'{BETWEEN_A_FIGURE_AND_ITS_UNIT}months ago',
                            'enteric fever eight months and six months ago'),
        AnIntervalIsSettled("PT000087", 5, "subjective",
                            'her visit four months ago for intestinal taeniasis',
                            'her visit two months ago for intestinal taeniasis'),
        # The episode where no parasites were identified is the visit before this one, which is
        # the weight-loss evaluation a month back, not the refractive error four months back.
        AnIntervalIsSettled("PT000087", 4, "subjective",
                            'a previous clinic visit four months ago',
                            'a previous clinic visit one month ago'),
        AnIntervalIsSettled("PT000427", 6, "subjective",
                            'Date of visit: -8 months (outpatient follow‑up). ', ''),
        # Her chart holds no earlier urinary infection, and this visit is the one she is dating,
        # so the recall moves to where it can stand.
        AnIntervalIsSettled("PT000427", 7, "subjective",
                            'urinary tract infection about three months ago that',
                            'urinary tract infection some years before this record that'),
        AnIntervalIsSettled("PT001449", 2, "subjective",
                            'mirrors his visit five months ago',
                            'mirrors his visit twelve months ago'),
        AnIntervalIsSettled("PT000092", 8, "subjective",
                            f'his DKA admission 14{BETWEEN_A_FIGURE_AND_ITS_UNIT}months ago',
                            'his DKA admission six months ago'),
        AnIntervalIsSettled("PT000092", 8, "assessment",
                            f'a prior episode 14{BETWEEN_A_FIGURE_AND_ITS_UNIT}months ago',
                            'a prior episode six months ago'),
        AnIntervalIsSettled("PT000435", 2, "subjective",
                            'his last diabetes review three years ago',
                            'his last diabetes review six months ago'),
        AnIntervalIsSettled("PT000018", 6, "subjective",
                            'last review three months ago',
                            'last review six months ago'),  # gap 6.0 mo
        AnIntervalIsSettled("PT000051", 3, "subjective",
                            'last visit six months ago',
                            'last visit twelve months ago'),  # gap 12.0 mo
        AnIntervalIsSettled("PT000068", 3, "subjective",
                            'last visit (approximately one year ago',
                            'last visit (approximately six months ago'),  # gap 6.0 mo
        AnIntervalIsSettled("PT000068", 5, "subjective",
                            'last review three weeks ago',
                            'last review six months ago'),  # gap 6.0 mo
        AnIntervalIsSettled("PT000073", 10, "subjective",
                            'last review three months ago',
                            'last review six months ago'),  # gap 6.0 mo
        AnIntervalIsSettled("PT000086", 3, "subjective",
                            'last review six weeks ago',
                            'last review six months ago'),  # gap 6.0 mo
        AnIntervalIsSettled("PT000095", 11, "subjective",
                            'last visit six weeks ago',
                            'last visit three months ago'),  # gap 2.8 mo
        AnIntervalIsSettled("PT000150", 3, "subjective",
                            'last visit six weeks ago',
                            'last visit six months ago'),  # gap 6.0 mo
        AnIntervalIsSettled("PT000162", 7, "subjective",
                            'last reviewed six weeks ago',
                            'last reviewed six months ago'),  # gap 6.0 mo
        AnIntervalIsSettled("PT000181", 3, "subjective",
                            'previous visit two months ago',
                            'previous visit four months ago'),  # gap 4.1 mo
        AnIntervalIsSettled("PT000200", 3, "subjective",
                            'last visit three months ago',
                            'last visit nine months ago'),  # gap 9.0 mo
        AnIntervalIsSettled("PT000220", 5, "subjective",
                            'last visit four weeks ago',
                            'last visit six months ago'),  # gap 6.2 mo
        AnIntervalIsSettled("PT000281", 7, "subjective",
                            'last review three months ago',
                            'last review six months ago'),  # gap 6.0 mo
        AnIntervalIsSettled("PT000288", 5, "subjective",
                            'last review six weeks ago',
                            'last review six months ago'),  # gap 6.0 mo
        AnIntervalIsSettled("PT000321", 5, "subjective",
                            'last visit three months ago',
                            'last visit six months ago'),  # gap 6.0 mo
        AnIntervalIsSettled("PT000348", 2, "subjective",
                            'last visit six months ago',
                            'last visit twelve months ago'),  # gap 12.0 mo
        AnIntervalIsSettled("PT000367", 3, "subjective",
                            'last review three months ago',
                            'last review six months ago'),  # gap 6.0 mo
        AnIntervalIsSettled("PT000367", 10, "subjective",
                            'last visit three months ago',
                            'last visit two weeks ago'),  # gap 0.4 mo
        AnIntervalIsSettled("PT000421", 9, "subjective",
                            'last review three months ago',
                            'last review four weeks ago'),  # gap 1.0 mo
        AnIntervalIsSettled("PT000428", 17, "subjective",
                            'previous presentation two weeks ago',
                            'previous presentation four months ago'),  # gap 3.6 mo
        AnIntervalIsSettled("PT000447", 3, "subjective",
                            'last visit three months ago',
                            'last visit ten months ago'),  # gap 10.2 mo
        AnIntervalIsSettled("PT000490", 5, "subjective",
                            'previous review three months ago',
                            'previous review six months ago'),  # gap 6.0 mo
        AnIntervalIsSettled("PT000397", 2, "subjective",
                            'last visit three months ago',
                            'last visit five months ago'),  # gap 5.0 mo
        # Her only low-vision visit is this one; the visual review the sentence dates is her
        # diabetes review eight months back, where the retina is looked at.
        AnIntervalIsSettled("PT000038", 4, "subjective",
                            'She was last reviewed for visual problems about six months ago',
                            'She was last reviewed for visual problems at her diabetes review '
                            'eight months ago'),
    ),

    "eval": (
        AnIntervalIsSettled("EV000008", 16, "subjective",
                            'last visit two months ago',
                            'last visit 15 months ago'),  # gap 15.0 mo
        AnIntervalIsSettled("EV000011", 15, "subjective",
                            'last clinic review ten days ago',
                            'last clinic review nine months ago'),  # gap 8.7 mo
        AnIntervalIsSettled("EV000021", 2, "subjective",
                            'last visit three months ago',
                            'last visit four weeks ago'),  # gap 0.9 mo
        AnIntervalIsSettled("EV000029", 8, "subjective",
                            'last admission for a bleeding ulcer 22 months ago',
                            'last admission for a bleeding ulcer 4 weeks ago'),  # gap 1.0 mo
        AnIntervalIsSettled("EV000034", 5, "subjective",
                            'last visit three months ago',
                            'last visit four months ago'),  # gap 4.0 mo
        AnIntervalIsSettled("EV000034", 5, "assessment",
                            'previous visit three months ago',
                            'previous visit four months ago'),  # gap 4.0 mo
        AnIntervalIsSettled("EV000042", 2, "subjective",
                            'last clinic visit was four years ago',
                            'last clinic visit was twelve months ago'),  # gap 12.0 mo
        AnIntervalIsSettled("EV000042", 10, "subjective",
                            'last visit six weeks ago',
                            'last visit three weeks ago'),  # gap 0.6 mo
        AnIntervalIsSettled("EV000051", 5, "subjective",
                            'previous visit six years ago',
                            'previous visit twelve months ago'),  # gap 12.0 mo
        AnIntervalIsSettled("EV000062", 5, "subjective",
                            'last visit six years ago',
                            'last visit twelve months ago'),  # gap 12.0 mo
        AnIntervalIsSettled("EV000065", 10, "subjective",
                            'last visit two years ago',
                            'last visit twelve months ago'),  # gap 11.5 mo
        AnIntervalIsSettled("EV000069", 6, "subjective",
                            'previous visit five months ago',
                            'previous visit two months ago'),  # gap 2.0 mo
        AnIntervalIsSettled("EV000101", 2, "subjective",
                            'last visit six years ago',
                            'last visit twelve months ago'),  # gap 12.0 mo
        AnIntervalIsSettled("EV000118", 2, "subjective",
                            'last visit three months ago',
                            'last visit four weeks ago'),  # gap 0.9 mo
        AnIntervalIsSettled("EV000137", 2, "subjective",
                            'previous visit six months ago',
                            'previous visit four weeks ago'),  # gap 1.0 mo
        AnIntervalIsSettled("EV000172", 16, "subjective",
                            'previous review three months ago',
                            'previous review four months ago'),  # gap 4.0 mo
        AnIntervalIsSettled("EV000185", 5, "objective",
                            'previous review five years ago',
                            'previous review six months ago'),  # gap 5.7 mo
        AnIntervalIsSettled("EV000194", 13, "subjective",
                            'previous visit two months ago',
                            'previous visit four weeks ago'),  # gap 1.0 mo
        AnIntervalIsSettled("EV000195", 4, "subjective",
                            'last visit four months ago',
                            'last visit eight months ago'),  # gap 8.0 mo
        AnIntervalIsSettled("EV000201", 2, "subjective",
                            'last visit three months ago',
                            'last visit two weeks ago'),  # gap 0.5 mo
        AnIntervalIsSettled("EV000210", 2, "subjective",
                            'previous visit 21 months ago',
                            'previous visit 6 months ago'),  # gap 6.0 mo
        AnIntervalIsSettled("EV000223", 19, "subjective",
                            'last visit two months ago',
                            'last visit eleven months ago'),  # gap 11.0 mo
        AnIntervalIsSettled("EV000313", 2, "subjective",
                            'last visit eight months ago',
                            'last visit five months ago'),  # gap 5.0 mo
        AnIntervalIsSettled("EV000341", 2, "subjective",
                            'prior visit from three months ago',
                            'prior visit from six weeks ago'),  # gap 1.4 mo
        # Her first visit's offset, copied in twice: the course was 585 days before this visit.
        AnIntervalIsSettled("EV000223", 15, "subjective",
                            f'1105{BETWEEN_A_FIGURE_AND_ITS_UNIT}days ago',
                            f'585{BETWEEN_A_FIGURE_AND_ITS_UNIT}days ago'),
        AnIntervalIsSettled("EV000223", 15, "assessment",
                            f'was 1105{BETWEEN_A_FIGURE_AND_ITS_UNIT}days ago',
                            f'was 585{BETWEEN_A_FIGURE_AND_ITS_UNIT}days ago'),
        AnIntervalIsSettled("EV000194", 10, "subjective",
                            'previous visit three months ago',
                            'previous visit four weeks ago'),  # gap 1.0 mo
        AnIntervalIsSettled("EV000223", 7, "subjective",
                            'last visit six weeks ago',
                            'last visit one week ago'),  # gap 0.3 mo
        AnIntervalIsSettled("EV000223", 13, "subjective",
                            'last review three months ago',
                            'last review four weeks ago'),  # gap 1.0 mo
        AnIntervalIsSettled("EV000276", 2, "subjective",
                            'last visit six weeks ago',
                            'last visit six months ago'),  # gap 6.0 mo
        AnIntervalIsSettled("EV000287", 3, "subjective",
                            'last visit three months ago',
                            'last visit eleven months ago'),  # gap 11.0 mo
    ),
}


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """The visit of a chart carrying one event index."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def settled(event: Dict[str, Any], row: AnIntervalIsSettled) -> bool:
    """Write one interval to the gap its own chart holds, in place.

    Args:
        event: The visit whose note is rewritten in place.
        row: The field and the two readings of the passage.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the passage does not hold the old words exactly once.
    """
    note = (event.get("note") or {}).get("note") or {}
    written = note.get(row.field) or ""
    if row.instead in written and row.was not in written:
        return False
    if written.count(row.was) != 1:
        msg = (f"{row.mrn} visit {row.at} {row.field} says {row.was!r} "
               f"{written.count(row.was)} times, not once")
        raise ValueError(msg)
    note[row.field] = written.replace(row.was, row.instead)
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's intervals count from the visits that state them.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    chart_path = DATA_DIR / CHART_FILES[cohort]
    chart = json.loads(chart_path.read_text(encoding="utf-8"))

    def visit_of(mrn: str, at: int) -> Dict[str, Any]:
        event = the_visit_at(chart.get(mrn) or [], at)
        if event is None:
            msg = f"No visit {at} of {mrn}"
            raise ValueError(msg)
        return event

    written = sum(settled(visit_of(row.mrn, row.at), row)
                  for row in AN_INTERVAL_IS_SETTLED[cohort])
    if written and not dry_run:
        write(chart_path, chart)
    return {"an interval counted from today": written} if written else {}


def main() -> None:
    """Let every interval count from the visit that states it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
