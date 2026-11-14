"""Let an interval be counted from the visit that states it, where the figure is that offset.

`let_an_interval_count_from_the_visit_that_states_it` closed 106 passages by requiring the phrase
to name an encounter of the chart and asking whether any earlier visit sat at the stated distance.
This takes the narrower question that pattern did not: does the figure *equal the offset the
metadata carries for this very visit*, which is the generator's own tell?

Asking it of every note reports 111 passages. 63 are coincidence -- an earlier visit really does
sit that far back, and the match on the own offset means nothing -- and the tolerance has to be
proportional to catch that: twenty days is four per cent of six months and fifty-seven per cent of
five weeks, and a flat window read PT000029's "seven weeks ago" at a five-week visit as its own
offset. 13 more have no earlier visit at all, where a chart is a window and care before it opened
is not checkable, so those stand as `let_an_interval_count_from_the_visit_that_states_it` left
PT000427's.

That leaves 35, and 30 of them are settled here. Two more come from the same reading applied to
a phrase that dates an event rather than an encounter, which no pattern here reaches: PT000136's
"23 months after the acute upper gastrointestinal haemorrhage" at a visit 23 months back, where
that haemorrhage is its own previous visit one month earlier, and its "similar episode of cholera
with severe dehydration about two years ago" where the cholera is six months back.

**29 are re-counted from the visit the phrase names.** A bare phrase -- "last visit", "previous
appointment", "last encounter" -- is dated by the nearest earlier visit, even where that is two
days, which is the decision the earlier pass took for PT000026's myalgia review. A phrase that
names what happened is dated by the visit it describes: PT000124's "previous admission for acute
kidney injury" by the kidney injury at fifteen months rather than the atrial fibrillation at four,
PT000260's "previous visit ... when her kidney function was noted to be stabilising" by the stage
4 review, PT000394's "last visit ... when work stress precipitated a rise in glucose" by the
diabetes review, PT000395's "prior episode ... evaluated for chest pain" by the chest pain, and
PT000196's "sickle-cell dactylitis crisis" by the dactylitis.

**3 are deleted, because the record holds no such episode.** PT000013's adverse drug reaction
"mirrors prior episode 310 days ago that responded to cetirizine" where cetirizine and urticaria
appear nowhere else in six years of chart; PT000376's ring-shaped patches are "similar to a prior
episode of tinea corporis ... approximately 1.5 years ago" where its five-year chart records tinea
only at this visit; and PT000483's cystitis says a "Previous episode 8 months ago responded to
cefixime" where its only other urinary visits come three and six months later. Each figure is that
visit's own offset, so each clause goes, as PT000959's anthrax clause did.

**6 are left for a decision this pass cannot make.** PT000353's fifth visit says it has been
taking "the prescribed nitrofurantoin as directed since the previous visit eight months ago" and
that visit is where the nitrofurantoin was prescribed, so the sentence is self-referential rather
than mis-dated. EV000007's two are crossed as well as mis-dated: its ninth visit labels its last
visit "(migraine without aura)" and the chart's only migraine is the day *after*. EV000029's
nearest earlier visit is the same day, and EV000199's "previous visit for an upper respiratory
infection" is the visit writing it.

The sentence keeps its own idiom: a figure in words stays in words, digits stay digits, and the
unit follows the corpus's habit of weeks under two months and years over two.

Usage:
    python src/sampling/let_an_interval_be_counted_from_its_own_visit.py
"""

from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

from data import corpus_files

from data.corpus_files import read

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
BETWEEN_A_FIGURE_AND_ITS_UNIT = "\u202f"


class AsAnIntervalIsCounted(NamedTuple):
    """One interval, with what the visit it names is really distant by.

    An empty `read_as` deletes the clause, which is the repair where the record holds no such
    episode for the interval to be counted to.
    """

    mrn: str
    at: int
    field: str
    said: str
    read_as: str


AS_AN_INTERVAL_IS_COUNTED: Dict[str, Tuple[AsAnIntervalIsCounted, ...]] = {
    "train": (
        AsAnIntervalIsCounted("PT000013", 22, "assessment",
                              " Presentation mirrors prior episode"
                              f" 310{BETWEEN_A_FIGURE_AND_ITS_UNIT}days ago that responded to"
                              " cetirizine.", ""),
        AsAnIntervalIsCounted("PT000017", 9, "subjective",
                              "last review eight months ago", "last review four months ago"),
        AsAnIntervalIsCounted("PT000136", 15, "subjective",
                              "23 months after the acute upper gastrointestinal haemorrhage",
                              "one month after the acute upper gastrointestinal haemorrhage"),
        AsAnIntervalIsCounted("PT000136", 18, "subjective",
                              "severe dehydration about two years ago",
                              "severe dehydration about six months ago"),
        AsAnIntervalIsCounted("PT000124", 25, "subjective",
                              "acute kidney injury eight months ago",
                              "acute kidney injury 15 months ago"),
        AsAnIntervalIsCounted("PT000196", 2, "subjective",
                              "dactylitis crisis 14 months ago",
                              "dactylitis crisis five weeks ago"),
        AsAnIntervalIsCounted("PT000197", 10, "plan",
                              f"last appointment 9{BETWEEN_A_FIGURE_AND_ITS_UNIT}months ago",
                              "last appointment one month ago"),
        AsAnIntervalIsCounted("PT000240", 18, "subjective",
                              "previous review 14 months ago",
                              "previous review one month ago"),
        AsAnIntervalIsCounted("PT000244", 6, "subjective",
                              "last visit eight months ago", "last visit one month ago"),
        AsAnIntervalIsCounted("PT000260", 17, "subjective",
                              f"previous visit 14{BETWEEN_A_FIGURE_AND_ITS_UNIT}months ago",
                              "previous visit four months ago"),
        AsAnIntervalIsCounted("PT000289", 7, "subjective",
                              "last reviewed six months ago", "last reviewed six days ago"),
        AsAnIntervalIsCounted("PT000311", 8, "subjective",
                              "last visit seven months ago", "last visit one month ago"),
        AsAnIntervalIsCounted("PT000312", 4, "subjective",
                              "previous visit 8 months ago", "previous visit 2 months ago"),
        AsAnIntervalIsCounted("PT000346", 8, "subjective",
                              "previous appointment eight months ago",
                              "previous appointment one month ago"),
        AsAnIntervalIsCounted("PT000368", 8, "subjective",
                              "last review eight months ago", "last review two days ago"),
        AsAnIntervalIsCounted("PT000376", 10, "subjective",
                              " She describes the lesions as similar to a prior episode of tinea"
                              " corporis she experienced approximately"
                              f" 1.5{BETWEEN_A_FIGURE_AND_ITS_UNIT}years ago, which resolved"
                              " after topical antifungal therapy.", ""),
        AsAnIntervalIsCounted("PT000394", 17, "subjective",
                              "last visit 14 months ago", "last visit four months ago"),
        AsAnIntervalIsCounted("PT000395", 6, "subjective",
                              f"prior episode 9{BETWEEN_A_FIGURE_AND_ITS_UNIT}months ago",
                              "prior episode one month ago"),
        AsAnIntervalIsCounted("PT000424", 10, "subjective",
                              "last visit eight months ago", "last visit one month ago"),
        AsAnIntervalIsCounted("PT000446", 2, "subjective",
                              "hypertension management 85 months ago",
                              "hypertension management six months ago"),
        AsAnIntervalIsCounted("PT000483", 8, "assessment",
                              " Previous episode 8 months ago responded to cefixime without"
                              " complication.", ""),
        AsAnIntervalIsCounted("PT000495", 25, "assessment",
                              "previous visit 8 days ago", "previous visit 5 days ago"),
    ),
    "eval": (
        AsAnIntervalIsCounted("EV000046", 7, "subjective",
                              "last visit two years ago", "last visit five days ago"),
        AsAnIntervalIsCounted("EV000106", 22, "subjective",
                              "previous visit eight months ago", "previous visit two months ago"),
        AsAnIntervalIsCounted("EV000110", 8, "subjective",
                              "last visit four years ago", "last visit five days ago"),
        AsAnIntervalIsCounted("EV000114", 17, "assessment",
                              "previous visit 17 months ago", "previous visit two months ago"),
        AsAnIntervalIsCounted("EV000119", 14, "subjective",
                              "last visit 7 months ago", "last visit 2 months ago"),
        AsAnIntervalIsCounted("EV000123", 2, "assessment",
                              "visit for insomnia five years ago",
                              "visit for insomnia four days ago"),
        AsAnIntervalIsCounted("EV000141", 5, "plan",
                              "last review four years ago", "last review two years ago"),
        AsAnIntervalIsCounted("EV000207", 4, "subjective",
                              f"previous visit 11{BETWEEN_A_FIGURE_AND_ITS_UNIT}months ago",
                              "previous visit five months ago"),
        AsAnIntervalIsCounted("EV000207", 4, "assessment",
                              f"previous episode 11{BETWEEN_A_FIGURE_AND_ITS_UNIT}months ago",
                              "previous episode five months ago"),
        AsAnIntervalIsCounted("EV000223", 2, "assessment",
                              "prior visit three years ago", "prior visit five days ago"),
    ),
}


def the_visit_at(charts: Dict[str, Any], mrn: str, at: int) -> Optional[Dict[str, Any]]:
    """Return the visit a row addresses, by its own event index rather than its position."""
    return next((event for event in charts.get(mrn) or ()
                 if event["metadata"]["event_index"] == at), None)


def counted_from_its_own_visit(event: Dict[str, Any], row: AsAnIntervalIsCounted) -> int:
    """Re-count one interval, or delete its clause where `read_as` is empty, in place.

    Returns:
        How many intervals moved, which is nought once the sentence has settled.
    """
    body = (event.get("note") or {}).get("note") or {}
    said = body.get(row.field)
    if not isinstance(said, str) or row.said not in said:
        return 0
    body[row.field] = said.replace(row.said, row.read_as, 1)
    return 1


def _cohort(cohort: str) -> int:
    """Re-count every interval one cohort's roster names.

    Raises:
        ValueError: If a measured visit is no longer in the chart.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    counted = 0
    for row in AS_AN_INTERVAL_IS_COUNTED[cohort]:
        event = the_visit_at(charts, row.mrn, row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        counted += counted_from_its_own_visit(event, row)
    if counted:
        corpus_files.write(path, charts)
    return counted


def main() -> Dict[str, int]:
    """Re-count every interval the roster names.

    Returns:
        How many moved in each cohort, empty where none did.
    """
    return {cohort: counted for cohort in CHART_FILES if (counted := _cohort(cohort))}


if __name__ == "__main__":
    print(main())
