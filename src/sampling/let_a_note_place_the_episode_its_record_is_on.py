"""
Lets a note place the episode its own record is on.

A note says which episode of an illness it is looking at, and the chart beside it says whether
that is true. Two readings of the corpus fault twenty notes.

Ten visits code a first episode although an earlier visit of the same chart already records the
same illness. Five of the ten are not faults and are left alone: two are explicit follow-ups of
the first episode -- Eric presents "for follow-up after his first witnessed generalised seizure
evaluated in the ED", Willem is a post-discharge teaching note "now stable with no recurrent
events" -- where the diagnosis under review is correctly the one being followed; one is a review
dated on the same day as the attendance it reviews, by the coarse-date vocabulary, and belongs to
whatever pass settles that; and two are HIV records whose problem list carries "HIV/AIDS, new
diagnosis" as the registered condition itself, which every visit for it repeats by design.

The other five are second episodes calling themselves first. Esperance has a generalised seizure
four days after the one evaluated in the same department, and her history says she has had none
before. Msafiri has one a month after the first, which his own subjective says and his
assessment does not. Omar presents a month after his, and both notes read as the first. Two
genital herpes attendances a month apart are each coded as a first episode, and in one of them
the subjective reports no episodes "since the previous HSV presentation seven months ago" when
the previous presentation was one month before. Two unprovoked seizures more than a day apart
are epilepsy, which is what three of these records already carry on their problem lists, so the
seizure codes become a newly diagnosed epilepsy and the herpes codes become recurrent episodes.
Nothing else moves: the visit heading stays the seizure evaluation or the herpes attendance it
was, because the heading names what the visit was for and not which episode it is.

Fourteen notes compare a visit to an episode dated at that visit’s own date -- "similar to the
episode six months ago" in a note written six months ago, within ten days and a fifth of the
offset in every one of them. The interval is the visit’s own offset, substituted where the
earlier episode’s should have gone. Two have a real earlier episode of the same illness in the
chart and are re-dated to it: Margaret’s incontinence six months before, Tapiwa’s strain ten
months before. The other twelve have none, and the comparison is dropped rather than given a date
the record cannot support; where the sentence already says the problem is recurrent
or relapsing -- "has again developed", "chronic relapsing", "Recurrent cellulitis" -- that wording
stays, because a recurrence before the record begins is not a thing the chart can deny.

A fifteenth note is a day out rather than self-dating. Baraka’s pneumonia review, written a day
ago, looks back to "the episode six days ago", which is exactly where his first pneumonia
attendance sits counted from today -- but a note counts from the day it is written, which is where
every other interval in this corpus counts from, and from there the episode was five days before.
It says five.

One note faults itself without needing the chart. Chidinma’s herpes assessment says the findings
"are consistent with a first episode ... and represent a recurrence of the same presentation noted
at her previous visit" in one sentence, and her chart holds no earlier herpes attendance at all.
It is the first episode, so the recurrence clause goes.

Usage:
    python src/sampling/let_a_note_place_the_episode_its_record_is_on.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_moved_note_read_as_one_record import the_passage_settled

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}

# What was measured, as the docstring sets it out. A re-run finds nothing.
VISITS_CODING_A_FIRST_EPISODE_WITH_AN_EARLIER_ONE = 10
OF_THOSE_A_FOLLOW_UP_OF_THE_FIRST = 2
OF_THOSE_A_REVIEW_DATED_ON_ITS_OWN_ATTENDANCE = 1
OF_THOSE_A_REGISTERED_CONDITION_EVERY_VISIT_REPEATS = 2
SECOND_EPISODES_CALLING_THEMSELVES_FIRST = 5
NOTES_DATING_AN_EPISODE_AT_THEIR_OWN_DATE = 14
OF_THOSE_RE_DATED_TO_A_REAL_EARLIER_EPISODE = 2
OF_THOSE_WHOSE_COMPARISON_IS_DROPPED = 12
NOTES_CLAIMING_A_RECURRENCE_AND_A_FIRST_EPISODE_AT_ONCE = 1
NOTES_WHOSE_INTERVAL_WAS_A_DAY_OUT = 1
# How far apart a named interval and the visit's own date may be and still be the same date: ten
# days, and a fifth of the offset. The share matters, because four days between a named six and a
# visit one day old is not one date read twice, it is a week counted from a different day.
A_DATE_AND_ITS_OWN_OFFSET = 10.0
AND_WITHIN_THIS_SHARE_OF_IT = 0.2

# Two unprovoked seizures more than a day apart are epilepsy, and the code says so.
AN_ESTABLISHED_EPILEPSY = "Epilepsy, newly diagnosed after a second unprovoked seizure"
AN_EPILEPSY_CODE = "G40.9"
A_RECURRENT_HERPES = "Genital herpes simplex infection, recurrent episode"
A_HERPES_CODE = "A60.0"


class AsTheEpisodeIsCoded(NamedTuple):
    """One coded diagnosis calling itself a first episode where the chart holds an earlier one."""

    mrn: str
    index: int
    was: str
    instead: str
    code: str
    reason: str


class AsThePassageShouldRead(NamedTuple):
    """One passage of a note that places the episode somewhere its record does not."""

    mrn: str
    index: int
    field: str
    was: str
    instead: str


AS_THE_EPISODE_IS_CODED: Tuple[AsTheEpisodeIsCoded, ...] = (
    AsTheEpisodeIsCoded(
        "PT000137", 15, "First unprovoked seizure", AN_ESTABLISHED_EPILEPSY, AN_EPILEPSY_CODE,
        "the same department evaluated her first unprovoked seizure four days earlier"),
    AsTheEpisodeIsCoded(
        "PT001064", 2, "First unprovoked seizure", AN_ESTABLISHED_EPILEPSY, AN_EPILEPSY_CODE,
        "his own subjective calls it a further seizure a month after the first"),
    AsTheEpisodeIsCoded(
        "EV000065", 18, "First unprovoked seizure", AN_ESTABLISHED_EPILEPSY, AN_EPILEPSY_CODE,
        "the same department evaluated his first unprovoked seizure a month earlier"),
    AsTheEpisodeIsCoded(
        "PT000229", 12, "Genital herpes simplex infection, first episode", A_RECURRENT_HERPES,
        A_HERPES_CODE, "a first episode was attended and coded one month earlier"),
    AsTheEpisodeIsCoded(
        "PT000431", 11, "Genital herpes simplex infection, first episode", A_RECURRENT_HERPES,
        A_HERPES_CODE,
        "a first episode was attended one month earlier, where he reported no prior episodes"),
)

AS_THE_PASSAGE_SHOULD_READ: Tuple[AsThePassageShouldRead, ...] = (
    # The five second episodes, in the prose that calls them first.
    AsThePassageShouldRead(
        "PT000137", 15, "assessment",
        "First unprovoked seizure (ICD‑10 R56.9) in an 8‑year‑old, moderate severity.",
        "A second unprovoked seizure four days after the one evaluated in this department, which "
        "establishes epilepsy (ICD‑10 G40.9), in an 8‑year‑old, moderate severity."),
    AsThePassageShouldRead(
        "PT000137", 15, "subjective",
        "She denies fever, head injury, alcohol or drug ingestion, and reports no previous "
        "seizures.",
        "She denies fever, head injury, alcohol or drug ingestion, and reports no seizures before "
        "the one evaluated here four days ago."),
    AsThePassageShouldRead(
        "PT001064", 2, "assessment",
        "Impression: First unprovoked seizure, severe acute presentation.",
        "Impression: a second unprovoked seizure a month after the first, which establishes "
        "epilepsy (ICD‑10 G40.9); severe acute presentation."),
    AsThePassageShouldRead(
        "EV000065", 18, "assessment",
        "The presentation is consistent with a first unprovoked seizure.",
        "The presentation is consistent with a second unprovoked seizure a month after the first, "
        "which establishes epilepsy."),
    AsThePassageShouldRead(
        "PT000229", 12, "assessment",
        "Genital herpes simplex infection, first episode (ICD‑10 A60.0), mild presentation.",
        "Genital herpes simplex infection, recurrent episode (ICD‑10 A60.0), mild "
        "presentation."),
    AsThePassageShouldRead(
        "PT000431", 11, "assessment",
        "Genital herpes simplex infection, first episode – moderate severity,",
        "Genital herpes simplex infection, recurrent episode – moderate severity,"),
    AsThePassageShouldRead(
        "PT000431", 11, "subjective",
        "He reports no similar episodes since the previous HSV presentation seven months ago and "
        "no new skin problems",
        "He reports that the ulcers have returned a month after the previous HSV presentation, "
        "and no new skin problems"),
    # The one note that holds both readings in a single sentence.
    AsThePassageShouldRead(
        "PT000127", 10, "assessment",
        "These findings are consistent with a first episode of genital herpes simplex infection, "
        "moderate severity, and represent a recurrence of the same presentation noted at her "
        "previous visit.",
        "These findings are consistent with a first episode of genital herpes simplex infection, "
        "moderate severity."),
    # The three comparisons the chart re-dates.
    AsThePassageShouldRead(
        "PT000019", 4, "subjective",
        "very similar to the episode six days ago when Baraka was diagnosed with pneumonia.",
        "very similar to the episode five days ago when Baraka was diagnosed with pneumonia."),
    AsThePassageShouldRead(
        "PT000098", 19, "subjective",
        "similar to the episode documented four months previously when Margaret first presented",
        "similar to the episode documented six months previously when Margaret first presented"),
    AsThePassageShouldRead(
        "PT000162", 18, "subjective",
        "describing it as very similar to the episode he presented with six months ago.",
        "describing it as very similar to the episode he presented with ten months ago."),
    # The twelve the chart cannot date, where the comparison goes.
    AsThePassageShouldRead(
        "PT000022", 2, "subjective",
        "She describes the weakness as similar to the episode that prompted her clinic visit "
        "21 months ago when she first reported new leg weakness after childhood poliomyelitis.",
        "She describes the weakness as the same weakness she first reported after childhood "
        "poliomyelitis."),
    AsThePassageShouldRead(
        "PT000127", 10, "subjective",
        "She describes the lesions as shallow and erythematous, similar to the episode she "
        "attended the clinic for four months ago.",
        "She describes the lesions as shallow and erythematous."),
    AsThePassageShouldRead(
        "PT000223", 20, "subjective",
        "He describes the discomfort as similar to the episode he presented with nine months ago.",
        "He describes the discomfort as the same pattern he has had intermittently before."),
    AsThePassageShouldRead(
        "PT000373", 13, "assessment",
        "This is a repeat, likely stress‑related tension headache similar to the episode seen "
        "4 weeks ago.",
        "This is a repeat, likely stress‑related tension headache."),
    AsThePassageShouldRead(
        "PT000413", 5, "subjective",
        "for the past five days, similar to the episode she presented with 12 months ago "
        "following a febrile illness.",
        "for the past five days, following a febrile illness."),
    AsThePassageShouldRead(
        "PT000429", 11, "subjective",
        "She says the rash is similar to the episode six months ago that resolved after "
        "treatment.",
        "She says the rash is like an earlier one that resolved after treatment."),
    AsThePassageShouldRead(
        "PT000487", 12, "assessment",
        "The presentation is similar to the episode treated one month ago, but there is no "
        "evidence",
        "The presentation is that of an uncomplicated lower urinary tract infection, with no "
        "evidence"),
    AsThePassageShouldRead(
        "EV000049", 4, "subjective",
        "for the past 4‑5 days, similar to the episode seen nine months ago.",
        "for the past 4‑5 days."),
    AsThePassageShouldRead(
        "EV000074", 4, "assessment",
        "chronic relapsing flexural dermatitis, similar to the episode three years ago.",
        "chronic relapsing flexural dermatitis."),
    AsThePassageShouldRead(
        "EV000158", 5, "assessment",
        "Recurrent mild cellulitis of the lower leg, clinically similar to the episode "
        "7 months prior.",
        "Recurrent mild cellulitis of the lower leg."),
    AsThePassageShouldRead(
        "EV000164", 4, "assessment",
        "Recurrent cellulitis of the right lower leg, moderate severity, clinically similar to "
        "the episode three years prior.",
        "Recurrent cellulitis of the right lower leg, moderate severity."),
    AsThePassageShouldRead(
        "EV000212", 11, "subjective",
        "of several weeks’ duration, describing it as similar to the episode he attended the "
        "clinic for 11 months ago..",
        "of several weeks’ duration."),
)


def the_visit_at(events: Any, index: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the index it numbers itself with."""
    return next((event for event in events or []
                 if (event.get("metadata") or {}).get("event_index") == index), None)


def the_visit_of(mrn: str, events: Any, index: int) -> Dict[str, Any]:
    """One visit a row names, refusing a chart that no longer holds it.

    Args:
        mrn: The patient.
        events: Their visits.
        index: The visit's own index.

    Returns:
        The visit.

    Raises:
        ValueError: If the chart holds no such visit.
    """
    visit = the_visit_at(events, index)
    if visit is None:
        msg = f"{mrn} holds no visit {index}"
        raise ValueError(msg)
    return visit


def the_note_of(visit: Dict[str, Any]) -> Dict[str, Any]:
    """The written note of one visit, or an empty one where it holds none."""
    note = (visit.get("note") or {}).get("note")
    return note if isinstance(note, dict) else {}


def the_code_of(visit: Dict[str, Any], row: AsTheEpisodeIsCoded) -> bool:
    """Settle one coded diagnosis to the episode its chart is on, in place.

    Args:
        visit: The encounter, corrected in place.
        row: The reading by hand.

    Returns:
        Whether a diagnosis changed.
    """
    changed = False
    for coded in ((visit.get("metadata") or {}).get("diagnoses") or []):
        if str(coded.get("name") or "") != row.was:
            continue
        coded["name"] = row.instead
        coded["icd10_code"] = row.code
        changed = True
    return changed


def the_passage_of(visit: Dict[str, Any], row: AsThePassageShouldRead) -> bool:
    """Settle one passage of a note to the episode its record is on, in place.

    Args:
        visit: The encounter, corrected in place.
        row: The reading by hand.

    Returns:
        Whether the field changed.
    """
    note = the_note_of(visit)
    written = str(note.get(row.field) or "")
    settled = the_passage_settled(written, row.was, row.instead)
    if not written or settled == written:
        return False
    note[row.field] = settled
    return True


def the_chart_settled(mrn: str, events: Any) -> Dict[str, int]:
    """Place every episode one chart names where its own record is, in place.

    Args:
        mrn: The patient.
        events: Their visits, corrected in place.

    Returns:
        How many codes and passages were settled.

    Raises:
        ValueError: If a row names a visit the chart no longer holds.
    """
    counted = {"codes": 0, "passages": 0}
    for roster, settle, counter in ((AS_THE_EPISODE_IS_CODED, the_code_of, "codes"),
                                    (AS_THE_PASSAGE_SHOULD_READ, the_passage_of, "passages")):
        for row in roster:
            if row.mrn != mrn:
                continue
            counted[counter] += settle(the_visit_of(mrn, events, row.index), row)
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Place one cohort's episodes where their own records are."""
    chart_file = CHART_FILES[cohort]
    charts = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
    counted = {"coded diagnoses naming the episode their chart is on": 0,
               "passages placing the episode their record is on": 0}
    keys = list(counted)
    for mrn, events in charts.items():
        for key, value in zip(keys, the_chart_settled(mrn, events).values()):
            counted[key] += value
    if not dry_run:
        write(DATA_DIR / chart_file, charts)
    return counted


def main() -> None:
    """Let a note place the episode its record is on."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
