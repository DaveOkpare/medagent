"""
Stops a note recalling a visit its own chart does not hold.

A note may look back only as far as the chart goes. Seventeen notes in seventeen records recall a
previous admission with none earlier in the chart, and they divide by what is actually behind them.

Seven recall an illness the record holds, but as an outpatient visit rather than an admission:
PT000277's urinary-tract infection fourteen months before and her gastroenteritis eight months
before are both in her chart as clinic visits, and her two admissions are three and four months
*after* the note that recalls them. PT000339's urinary schistosomiasis is hers and was seen in
clinic; EV000037's urinary infection is two years before, not an admission; PT001147's first
stroke was an emergency-department attendance; EV000164's hypertension review was four days
before the visit, not three years; PT001094's "earlier admission" is the admission it is written
in; and EV000148 has no admission before hers at all.

Six recall an episode the chart has nowhere. PT000311's note opens her record with a continuity
line about admissions for post-traumatic stress and pyelonephritis: the pyelonephritis admission
is three months after it and no post-traumatic stress disorder appears anywhere. PT000339's
onchocerciasis, PT000277's bacterial meningitis, EV000145's urinary infection and nephrotic
syndrome, EV000164's severe amoebiasis and PT000384's hyperglycaemic admission are the same: named
in a recital, absent from the chart.

Four are the visit recalling itself. PT000384's note is written at the hyperosmolar hyperglycaemic
state it says the symptoms "echo"; PT000500's at the hypertensive emergency; PT000855's at the
leptospirosis; PT001314's at the acute kidney injury; and PT000539, PT001345 and PT001356 each
have one visit in the whole chart and a note that remembers being in hospital before it.

PT000384's note gives that concern to "the child", which reads as the eighty-two-year-old until
the record is read: his consultation is by an adult child, the note itself says "accompanied by
his adult son. The son reports", and fourteen other elderly records use the same words for the
same person. So the speaker stays and only the admission goes, with "the son" in place of "the
child" because that is what this note calls him two sentences earlier.

One was left for a pass of its own. PT000426's follow-up "after treated neonatal sepsis" was
dated the day *before* the sepsis admission it follows, in a baby eighteen days old, and neither
the prose nor the date settled alone: the two visits had to change days and the conversations
citing them had to follow. `let_a_follow_up_come_after_the_admission_it_follows` does that, so
nothing in either cohort now recalls an admission its chart does not hold.

Usage:
    python src/sampling/let_a_note_recall_only_the_visits_its_chart_holds.py [--dry-run]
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
NOTES_RECALLING_AN_ADMISSION_THE_CHART_HAS_NOT = 17
OF_THOSE_RECALLING_AN_OUTPATIENT_VISIT_AS_AN_ADMISSION = 7
OF_THOSE_RECALLING_AN_EPISODE_THE_CHART_HAS_NOWHERE = 6
OF_THOSE_RECALLING_THE_VISIT_THEY_ARE_WRITTEN_IN = 4
PASSAGES_SETTLED = 16
# The one this pass left, which `let_a_follow_up_come_after_the_admission_it_follows` settled by
# moving the two visits onto the days their own prose gives.
RECORDS_LEFT_FOR_A_PASS_OF_THEIR_OWN = 1
THE_RECORD_LEFT_FOR_A_PASS_OF_ITS_OWN = "PT000426"


class AsTheChartHoldsIt(NamedTuple):
    """One passage looking further back than its chart goes, and what the chart supports."""

    mrn: str
    index: int
    field: str
    was: str
    instead: str
    reason: str


AS_THE_CHART_HOLDS_IT: Tuple[AsTheChartHoldsIt, ...] = (
    AsTheChartHoldsIt(
        'PT000277',
        5,
        'subjective',
        'She recalls previous admissions for bacterial meningitis (‑20 and ‑7\u202fmonths), a urinary‑tract infection (‑14\u202fmonths) and an episode of acute gastroenteritis (‑8\u202fmonths).',
        'She recalls previous visits for a urinary‑tract infection (‑14\u202fmonths) and an episode of acute gastroenteritis (‑8\u202fmonths).',
        'both of those are in her chart, as outpatient visits; no meningitis is anywhere in it, and her two admissions are three and four months after this visit'),
    AsTheChartHoldsIt(
        'PT000311',
        3,
        'assessment',
        'Continuity: Since her previous admissions for severe PTSD (‑1.2\u202fyears) and acute pyelonephritis (‑1.1\u202fyears), there have been no reported recurrences of mental health crises or urinary symptoms.',
        '',
        'this is the first visit her chart holds; the pyelonephritis admission is three months after it and no post-traumatic stress disorder is anywhere in the record'),
    AsTheChartHoldsIt(
        'PT000339',
        13,
        'assessment',
        'no new concerns since previous admissions for urinary infections and onchocerciasis.',
        'no new concerns since her previous visits for urinary schistosomiasis.',
        'the schistosomiasis visits are hers and were outpatient; the onchocerciasis is not in her chart at all, and her one admission is two weeks after this visit'),
    AsTheChartHoldsIt(
        'PT000384',
        13,
        'subjective',
        'The child is concerned that these symptoms echo a previous admission for a hyperglycaemic emergency.',
        'The son is concerned that these symptoms are those of the high blood sugar his diabetes is watched for.',
        'this visit is itself the hyperosmolar hyperglycaemic state and his chart holds no admission at all; the concern stays the son\'s, which is whose the note gives it to'),
    AsTheChartHoldsIt(
        'PT000500',
        9,
        'subjective',
        'She recalls a similar episode during a prior admission for hypertensive emergency and is concerned it may be recurring.',
        'She recalls that her blood pressure has run high before and is concerned it may be happening again.',
        'this visit is itself the hypertensive emergency, and her hypertension is on the record from her first visit'),
    AsTheChartHoldsIt(
        'PT000539',
        1,
        'subjective',
        'She reports that she has been unable to keep oral fluids down and feels markedly unwell, much as she did during the previous admission.',
        'She reports that she has been unable to keep oral fluids down and feels markedly unwell.',
        'this is the only visit her chart holds'),
    AsTheChartHoldsIt(
        'PT000855',
        1,
        'subjective',
        'The daughter feels the picture mirrors a previous admission for leptospirosis and now adds that David is coughing up blood, his urine output has fallen markedly and he has bleeding from the gums.',
        'The daughter adds that David is coughing up blood, his urine output has fallen markedly and he has bleeding from the gums.',
        'this visit is itself the leptospirosis, and it is the only one his chart holds'),
    AsTheChartHoldsIt(
        'PT001094',
        1,
        'hospital_course_narrative',
        'his leg ulcer from the earlier admission was clean',
        'his leg ulcer from earlier in the admission was clean',
        'the admission is this one; his chart holds no other'),
    AsTheChartHoldsIt(
        'PT001147',
        2,
        'subjective',
        'She is adherent to aspirin 300\u202fmg daily and atorvastatin 40\u202fmg daily prescribed after the last admission.',
        'She is adherent to aspirin 300\u202fmg daily and atorvastatin 40\u202fmg daily prescribed after her first stroke.',
        'the stroke two years before this one was an emergency-department attendance, not an admission'),
    AsTheChartHoldsIt(
        'PT001314',
        1,
        'subjective',
        'He denies flank pain and reports that the picture is reminiscent of a prior admission for acute kidney injury.',
        'He denies flank pain.',
        'this visit is itself the acute kidney injury, and it is the only one his chart holds'),
    AsTheChartHoldsIt(
        'PT001345',
        1,
        'assessment',
        'initiated after her previous admission for meningitis',
        'initiated when the meningitis was diagnosed',
        'this is the only visit her chart holds'),
    AsTheChartHoldsIt(
        'PT001356',
        1,
        'subjective',
        'She recalls a similar episode of confusion during a previous admission for acute gastroenteritis four months ago, but this time the fever is higher and the disorientation is more marked.',
        'She says the confusion has come on like this before, but this time the fever is higher and the disorientation is more marked.',
        'this is the only visit her chart holds, and it is four months old itself'),
    AsTheChartHoldsIt(
        'EV000037',
        4,
        'hospital_course_narrative',
        'reporting recurrence of haematuria and dysuria similar to a prior admission.',
        'reporting recurrence of haematuria and dysuria similar to her urinary infection two years ago.',
        'that infection is in her chart as an outpatient visit; her only other admission is the day after this one'),
    AsTheChartHoldsIt(
        'EV000145',
        3,
        'subjective',
        'No new illnesses have occurred since his previous admissions for urinary tract infection and nephrotic syndrome ten months ago;',
        'No new illnesses have occurred;',
        'this is the first visit his chart holds, and neither illness is anywhere in it'),
    AsTheChartHoldsIt(
        'EV000148',
        18,
        'assessment',
        'is unchanged from her last admission',
        'is unchanged from her previous readings',
        'her chart holds no admission before this visit'),
    AsTheChartHoldsIt(
        'EV000164',
        3,
        'subjective',
        'Compared with his last attendance three years ago for hypertension review and a prior admission for severe amoebiasis, this is a new acute gastrointestinal complaint.',
        'Compared with his hypertension review four days ago, this is a new acute gastrointestinal complaint.',
        'that review is four days before this visit, not three years, and no amoebiasis is anywhere in his chart'),
)


def the_visit_at(events: Any, index: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the index it numbers itself with."""
    return next((event for event in events or []
                 if (event.get("metadata") or {}).get("event_index") == index), None)


def the_note_of(visit: Dict[str, Any]) -> Dict[str, Any]:
    """The written note of one visit, or an empty one where it holds none."""
    note = (visit.get("note") or {}).get("note")
    return note if isinstance(note, dict) else {}


def the_passage_of(visit: Dict[str, Any], row: AsTheChartHoldsIt) -> bool:
    """Settle one passage to what its own chart holds, in place.

    A row whose replacement is empty takes the passage out, leaving the sentences around it.

    Args:
        visit: The encounter, corrected in place.
        row: The reading by hand.

    Returns:
        Whether the field changed.
    """
    note = the_note_of(visit)
    written = str(note.get(row.field) or "")
    if not written:
        return False
    settled = the_passage_settled(written, row.was, row.instead).strip()
    if settled == written:
        return False
    note[row.field] = settled
    return True


def the_chart_settled(mrn: str, events: Any) -> int:
    """Settle every passage on one chart that looks further back than the chart goes, in place.

    Args:
        mrn: The patient.
        events: Their visits, corrected in place.

    Returns:
        How many passages changed.

    Raises:
        ValueError: If a row names a visit the chart no longer holds.
    """
    changed = 0
    for row in AS_THE_CHART_HOLDS_IT:
        if row.mrn != mrn:
            continue
        visit = the_visit_at(events, row.index)
        if visit is None:
            msg = f"{row.mrn} holds no visit {row.index}"
            raise ValueError(msg)
        changed += the_passage_of(visit, row)
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's notes against how far back their charts go."""
    name = CHART_FILES[cohort]
    charts = json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
    changed = sum(the_chart_settled(mrn, events) for mrn, events in charts.items())
    if not dry_run:
        write(DATA_DIR / name, charts)
    return {"notes recalling only the visits their chart holds": changed}


def main() -> None:
    """Let a note recall only the visits its own chart holds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
