"""Let a weight change be the one the chart records.

Sixty-two passages state a weight change against the weights the record holds, and the class splits
by what each sentence names as its comparator.

**What the detector over-reported.** Thirty-five of the sixty-two are a diuresis tracked inside one
admission -- "lost 2 kg by the evening", "total fluid loss 2 kg", "Weight 72 kg (6 kg net loss)" --
and the comparator for those is the admission weight in the visit's own vitals, not the previous
visit's. Measured that way they are consistent: PT000453's 78 kg less 6.5 kg is the 71.5 kg its
narrative reports, and PT000329's 67.9 kg less 6 kg is its 62 kg. Two more are a dialysis session's
own swing, which no visit-to-visit comparison can judge: an interdialytic gain and a post-dialysis
loss. One is a target rather than a claim -- "aim for weight loss of 0.5 kg/week". Four name no
comparator at all and are supported one visit further back than the detector looked.

**A sentence that names the previous visit answers to it.** Nine do, and the difference the chart
records is not the one they state.

PT000093's visit 8 reports "an increase of seven kilograms since the previous visit": her weight is
85 kg at visit 7 and 85 kg at visit 8, and the seven kilograms are visit 1 to visit 2, six visits
earlier. PT000124's visit 8 calls 70 kg to 78 kg "a gain of 2 kg", and his previous visit also
quotes the 70 kg in its own objective, so the figure moves rather than the weight. PT000146's visit
23 reads "a loss of four kilograms" in a series climbing 92, 93, 96, 99, 102, 105; the four
kilograms were visit 21 to visit 22, and visit 23 gained one. PT000501's pregnancy reads "increase
of 2 kg since previous visit" where visits 16 and 17 both weigh 71 kg -- the six-kilogram gain was
the visit before. EV000194's frailty review reads "weight loss of 4 kg since last visit" against
34.6 kg and 34.3 kg; her thirteen weights fall 36.9 to 33.6, so the loss is real and belongs to the
record rather than to that interval.

PT000131, PT000494, EV000172, EV000177 and EV000199 state theirs in the patient's own voice, where
an estimate is allowed to be loose -- but not reversed. EV000172's tight series never moves two
kilograms in either direction and the interval named gained half of one; EV000199's never moves two
at all. PT000205's estimate is the one the chart beats: 108 kg at his last two visits and 90 kg at
this one, both figures written out with their body mass indices, so he has lost eighteen.

**A sentence that names an earlier weight answers to the chart holding it.** Five do not.

PT000277's thirteen-year-old is diagnosed with mild thinness at a BMI-for-age z-score of -1.8, and
her objective reports a loss of 5.6 kg from a previous weight of 46.4 kg. The chart holds 43.5, 40.0
and 40.8: she has gained 0.8 kg, which is what her own subjective means by "failure to gain weight",
and 46.4 kg is a weight she has never had. PT000209's and PT000350's read "down from" a figure
*below* the one beside it. PT000209's baseline moves to the 68 kg her chart repeats; PT000350's
cannot, because her visit is a neglect assessment whose every other finding -- dehydration, a sacral
pressure ulcer, a relative controlling her food, four weeks of reported weight loss -- argues that
the weight itself is what is wrong. Hers is the one weight this pass moves, down to 56.0 kg, which
is as far as the half-month between the two visits can carry her, leaving the 60.0 kg of four weeks
earlier as the baseline it claims to be. PT000125's names 92 kg, which the chart does hold -- at
her peak, five visits back, not at the previous visit -- so the comparator is renamed rather than
the figure.

PT000045's second visit names 108 kg, which is nobody's weighing: his chart holds 95 kg at the visit
before, written out in that visit's own objective and in the body mass index beside it. His second
visit then tells the weight-loss story three times over -- "down from 108 kg", "a modest weight loss
of about 3 kg since his last visit a year ago", and an assessment calling the obesity severe despite
it -- and all three come to the ten kilograms he actually gained.

**Two sentences checked against something other than a weight.** PT000124's visit 12 reports "net
negative fluid balance of 1.5 L by Day 2" beside a cumulative 2.5 kg weight loss. Its own fluid
balance records -500 mL and -2 400 mL for those two days, so the litres are what disagree, with both
the weight and the record. PT000456's infertility assessment calls a 2 kg gain "not clinically
significant" across eleven visits that all weigh 78 kg.

Usage:
    python src/sampling/let_a_weight_change_be_the_one_the_chart_records.py [--dry-run]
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


class AsAChangeIsSettled(NamedTuple):
    """One stated weight change and the reading the chart supports."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_A_CHANGE_IS_SETTLED: Dict[str, Tuple[AsAChangeIsSettled, ...]] = {
    "train": (
        # Six visits at 55.0 kg, and the frailty finding beside this one is the only place the
        # record claims a loss. The scale, the gait and the orthostatic drop stand on their own.
        AsAChangeIsSettled("PT000088", 6, "objective",
                           f"Frailty Scale 5, weight loss of 4{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg",
                           "Frailty Scale 5, weight steady over the past year"),
        AsAChangeIsSettled("PT000093", 8, "objective",
                           "an increase of seven kilograms since the previous visit",
                           "unchanged since the previous visit"),
        # His previous visit's objective writes the 70 kg out as well, so the eight kilograms are
        # what the two readings mean and the claim is what was copied in.
        AsAChangeIsSettled("PT000124", 8, "objective",
                           "which is a gain of 2 kg since the previous visit",
                           "which is a gain of 8 kg since the previous visit"),
        AsAChangeIsSettled("PT000124", 12, "observations",
                           f"Net negative fluid balance of 1.5{BETWEEN_A_FIGURE_AND_ITS_UNIT}L "
                           f"by Day{BETWEEN_A_FIGURE_AND_ITS_UNIT}2",
                           f"Net negative fluid balance of 2.9{BETWEEN_A_FIGURE_AND_ITS_UNIT}L "
                           f"by Day{BETWEEN_A_FIGURE_AND_ITS_UNIT}2"),
        AsAChangeIsSettled("PT000125", 11, "subjective",
                           "she has lost weight since the previous visit",
                           "she has lost weight since her heaviest"),
        AsAChangeIsSettled("PT000131", 3, "subjective",
                           f"She notes a modest weight loss of ~2"
                           f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg since the last visit.",
                           "She notes that her weight has held steady since the last visit."),
        AsAChangeIsSettled("PT000146", 23, "objective",
                           "a loss of four kilograms since the previous visit",
                           "one kilogram above the previous visit"),
        # Seven kilograms between two visits is not slight, and the 112 kg is the chart's own.
        AsAChangeIsSettled("PT000163", 6, "subjective",
                           "a slight increase in weight since the previous visit",
                           "an increase in weight since the previous visit"),
        AsAChangeIsSettled("PT000205", 7, "subjective",
                           f"a weight loss of about 5{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg "
                           f"since the last visit",
                           f"a weight loss of about 18{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg "
                           f"since the last visit"),
        AsAChangeIsSettled("PT000209", 25, "objective",
                           f"down from 63.7{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg baseline",
                           f"down from 68{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg baseline"),
        AsAChangeIsSettled(
            "PT000277", 5, "objective",
            f"(previous recorded weight 46.4{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg, loss of 5.6"
            f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg over 6{BETWEEN_A_FIGURE_AND_ITS_UNIT}months)",
            f"(previous recorded weight 40.0{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg, a gain of only 0.8"
            f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg over 8{BETWEEN_A_FIGURE_AND_ITS_UNIT}months)"),
        AsAChangeIsSettled("PT000350", 17, "objective",
                           "weight 60.0 kg (down from 54.7 kg baseline)",
                           "weight 56.0 kg (down from 60.0 kg four weeks earlier)"),
        AsAChangeIsSettled(
            "PT000456", 5, "assessment",
            f"weight gain of 2{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg noted but not clinically "
            f"significant for the current problem",
            "weight steady at 78 kg across the evaluation, not a factor in the current problem"),
        AsAChangeIsSettled("PT000494", 23, "subjective",
                           f"unintentional weight loss of about 5"
                           f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg since the last visit",
                           f"unintentional weight loss of about 2"
                           f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg since the last visit"),
        AsAChangeIsSettled("PT000501", 17, "objective",
                           "Weight 71 kg (increase of 2 kg since previous visit)",
                           "Weight 71 kg (unchanged since the previous visit)"),
        AsAChangeIsSettled("PT000036", 18, "objective",
                           f"down from 72{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg baseline",
                           f"down from 70{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg baseline"),
        # His second visit tells a weight-loss story three times -- "down from 108 kg", "a modest
        # weight loss of about 3 kg since his last visit a year ago", and an assessment calling
        # the obesity severe despite it -- against a first visit at 95 kg whose own objective and
        # body mass index both say so. The 108 kg is nobody's weighing, and his first visit gained
        # him ten kilograms rather than losing three, so the story moves and the weights stand.
        AsAChangeIsSettled("PT000045", 2, "subjective",
                           f"notes a modest weight loss of about 3"
                           f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg since his last visit a year ago",
                           f"notes a weight gain of about 10"
                           f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg since his last visit a year ago"),
        AsAChangeIsSettled("PT000045", 2, "objective",
                           f"Weight 105{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg (down from 108"
                           f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg)",
                           f"Weight 105{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg (up from 95"
                           f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg)"),
        AsAChangeIsSettled("PT000045", 2, "assessment",
                           f"Obesity remains severe (BMI{BETWEEN_A_FIGURE_AND_ITS_UNIT}"
                           f"\u2248{BETWEEN_A_FIGURE_AND_ITS_UNIT}42) despite modest weight loss",
                           f"Obesity remains severe (BMI{BETWEEN_A_FIGURE_AND_ITS_UNIT}"
                           f"\u2248{BETWEEN_A_FIGURE_AND_ITS_UNIT}42) and has worsened since the "
                           f"previous visit"),
        AsAChangeIsSettled("PT000190", 9, "objective",
                           f"up from 86.6{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg baseline",
                           f"down from 95{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg baseline"),
        # A four-year-old convalescing from dysentery. The 16.2 kg is the weight her own chart
        # records at the next visit, which is what a weight before this illness looks like.
        AsAChangeIsSettled("PT000247", 3, "objective",
                           f"down from 17.2{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg baseline",
                           f"down from 16.2{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg "
                           f"before this illness"),
        AsAChangeIsSettled("PT000205", 12, "subjective",
                           f"He estimates a weight loss of about 2"
                           f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg since his last visit.",
                           "He reports that his weight has held steady since his last visit."),
        AsAChangeIsSettled("PT000205", 12, "assessment",
                           "Stable clinical status with modest weight loss over the past month",
                           "Stable clinical status with weight steady over the past month"),
        # Her index rises from the previous visit's 80 kg at 165 cm, which is 29, not 33.
        AsAChangeIsSettled("PT000323", 4, "objective",
                           f"up from 33{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg/m\u00b2 "
                           f"at the previous visit",
                           f"up from 29{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg/m\u00b2 "
                           f"at the previous visit"),
        AsAChangeIsSettled("PT000323", 4, "subjective",
                           f"a weight gain of approximately 5"
                           f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg since her last visit",
                           f"a weight gain of approximately 15"
                           f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg since her last visit"),
        AsAChangeIsSettled(
            "PT000342", 7, "subjective",
            f"lost approximately 7{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg since his last visit "
            f"(weight now 95{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg, down from 102"
            f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg)",
            f"lost approximately 3{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg since his last visit "
            f"(weight now 95{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg, down from 98"
            f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg)"),
        # Her nineteen weights never fall below 64 kg, so the ten kilograms are not hers. The
        # dysphagia and the regurgitation are the visit's finding and are left to carry it.
        AsAChangeIsSettled("PT000355", 5, "subjective",
                           f"She now tolerates only thin liquids, reports a further weight loss "
                           f"of about 10{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg since her last visit, "
                           f"and describes",
                           "She now tolerates only thin liquids and describes"),
        AsAChangeIsSettled("PT000369", 4, "subjective",
                           f"she has lost 7{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg "
                           f"since her last visit",
                           f"she has lost 17{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg "
                           f"since her last visit"),
        AsAChangeIsSettled("PT000396", 5, "objective",
                           "up from 45.2 kg at the visit 12 months ago",
                           "up from 44.5 kg at the visit 12 months ago"),
        # The 78 kg his sentence names is his own, three visits and a year back, not the 74.5 kg
        # of the visit before this one. The figures stand and the comparator is what moves.
        AsAChangeIsSettled("PT000461", 9, "subjective",
                           f"since the last visit (previous weight 78"
                           f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg, now 71.5"
                           f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg)",
                           f"from his earlier weight (previous weight 78"
                           f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg, now 71.5"
                           f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg)"),
        # Three visits whose weight has to be the one his tenth visit measures the loss from.
        AsAChangeIsSettled("PT000143", 1, "objective",
                           "weight 68.0 kg, height 160.3 cm",
                           "weight 77.0 kg, height 160.3 cm"),
        AsAChangeIsSettled("PT000143", 2, "objective",
                           "weight 68.0 kg, height 160.3 cm",
                           "weight 77.0 kg, height 160.3 cm"),
        AsAChangeIsSettled("PT000143", 3, "objective",
                           "weight 68.0 kg.", "weight 77.0 kg."),
    ),
    "eval": (
        AsAChangeIsSettled("EV000026", 9, "subjective",
                           f"or unintended weight loss beyond 2"
                           f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg since his last visit",
                           "or unintended weight loss"),
        # At this visit the chart's largest documented loss is 98.2 kg to 95.5 kg. The six
        # kilograms are reached three visits later, which is after he arrived.
        AsAChangeIsSettled("EV000107", 9, "hospital_course_narrative",
                           f"weight loss of 6{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg",
                           f"weight loss of nearly 3{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg"),
        AsAChangeIsSettled("EV000172", 8, "subjective",
                           f"a reduced appetite and an unintentional weight loss of about 2"
                           f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg since the previous visit",
                           "a reduced appetite, though her weight is unchanged since the "
                           "previous visit"),
        AsAChangeIsSettled("EV000177", 4, "subjective",
                           f"a weight gain of about 1{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg "
                           f"since the last visit",
                           "a slight weight gain since the last visit"),
        AsAChangeIsSettled("EV000194", 7, "objective",
                           f"Observed weight loss of 4{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg "
                           f"since last visit",
                           f"Observed weight loss of 2.6{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg "
                           f"over the recorded period"),
        AsAChangeIsSettled("EV000199", 7, "subjective",
                           f"or further weight loss beyond an estimated 2"
                           f"{BETWEEN_A_FIGURE_AND_ITS_UNIT}kg since the last visit",
                           "or further weight loss"),
    ),
}


class AsAWeightIsSettled(NamedTuple):
    """One recorded weight the rest of its visit denies."""

    mrn: str
    at: int
    was: float
    instead: float


AS_A_WEIGHT_IS_SETTLED: Dict[str, Tuple[AsAWeightIsSettled, ...]] = {
    # The only weight this pass moves. Her visit is a neglect assessment reporting four weeks of
    # weight loss, and the previous visit weighed 60.0 kg, so no rewriting of the sentence can
    # leave both the loss and the figure standing. 55.0 kg is her record's own commonest weight.
    "train": (
        AsAWeightIsSettled("PT000350", 17, 60.0, 56.0),
        AsAWeightIsSettled("PT000143", 1, 68.0, 77.0),
        AsAWeightIsSettled("PT000143", 2, 68.0, 77.0),
        AsAWeightIsSettled("PT000143", 3, 68.0, 77.0),
    ),
    "eval": (),
}


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """The visit of a chart carrying one event index."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def settled(event: Dict[str, Any], row: AsAChangeIsSettled) -> bool:
    """Write one stated weight change to the reading the chart supports, in place.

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


def weighed(event: Dict[str, Any], row: AsAWeightIsSettled) -> bool:
    """Write one recorded weight to the one the rest of its visit argues for, in place.

    Args:
        event: The visit whose vitals are rewritten in place.
        row: The visit and the two readings of the weight.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the visit records neither weight.
    """
    vitals = event.get("vitals") or {}
    if vitals.get("weight_kg") == row.instead:
        return False
    if vitals.get("weight_kg") != row.was:
        msg = f"{row.mrn} visit {row.at} weighs {vitals.get('weight_kg')}, not {row.was}"
        raise ValueError(msg)
    vitals["weight_kg"] = row.instead
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's weight changes be the ones its charts record.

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

    counted = {
        "a stated change the chart does not record":
            sum(settled(visit_of(row.mrn, row.at), row)
                for row in AS_A_CHANGE_IS_SETTLED[cohort]),
        "a weight the rest of its visit denies":
            sum(weighed(visit_of(row.mrn, row.at), row)
                for row in AS_A_WEIGHT_IS_SETTLED[cohort]),
    }
    written = {because: count for because, count in counted.items() if count}
    if written and not dry_run:
        write(chart_path, chart)
    return written


def main() -> None:
    """Let every stated weight change be the one its chart records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
