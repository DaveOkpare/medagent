"""Let a summary describe the visit it summarises, not the one before it.

EV000293 has one visit, a routine follow-up, and its note says what that visit is: "At the
current visit she reports that the hand-washing ritual has reduced to approximately 1.5 hours
daily", and in the examination "Y-BOCS score 20, down from 24 at the previous visit, indicating
partial improvement". Its summary describes the visit that note looks back at -- washing "over
2 hours a day for 6 weeks", "Y-BOCS score 24", and a diagnosis made that day -- and so does the
note highlight taken from it. The metadata agrees with the note and not the summary: the acuity
reads "Chronic - Stable / Routine Follow-up".

It is the only one that detector finds. Asking which summaries keep a figure their own note says
belonged to the previous visit -- a note writing "X, down from Y at the previous visit" where the
summary holds Y and not X -- reports this record and no other, in either cohort.

Five more came from the other end, the briefs. A brief that looks back at a visit quotes its
summary verbatim, so a reviewer reading the brief is reading the summary, and five of those
quotes said something the visit did not.

PT000242's relapse carries the summary of the admission it relapsed from, thirteen months
earlier: "distended tender abdomen with guarding, confused at times ... suspected perforation ...
surgical review for perforation", where its own note records a fever of two weeks, a patient
"less toxic than on prior admission", an abdomen "mildly tender centrally, no guarding or
rigidity", and a plan of ceftriaxone for fourteen days. Its whole summary is the wrong visit's.

The other four are a phrase each. EV000209's drowning says it was "admitted to intensive care"
where its setting is the emergency department and its own plan admits to a high-dependency unit,
and says the child was pulled out "1 hour before arrival" where the note says approximately two.
EV000173's cellulitis says the leg has been red "for several weeks" against the note's three
days. PT000384's assault says he was "hit and kicked by a partner" where the note says struck by
a relative and the diagnosis reads assault by a household member. And PT000268's nephrotic
syndrome carries both arms of a paediatric dosing rule, "prednisolone 60 mg/m2 daily (children)
or 1 mg/kg (adults)", in a woman of thirty-four, so only the adult arm stays.

The summary keeps its own shape, which is the corpus's: the complaint, then the examination, then
the diagnosis and the plan, separated as its 675 siblings separate them. What changes is that each
of those now reads off this visit. "Diagnosed with" goes with it, because the diagnosis was not
made here; the corpus writes a known diagnosis as a bare clause instead, as EV000005's "Epilepsy,
stable presentation" does.

A brief quotes the summary verbatim, so `let_the_recap_quote_the_visit_it_cites` carries it into
the one segment that looks back at this visit.

Usage:
    python src/sampling/let_a_summary_describe_the_visit_it_summarises.py
"""

from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

from data import corpus_files

from data.corpus_files import read

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RECORD_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
THE_SUMMARY = "encounter_summary"
THE_NOTE_HIGHLIGHTS = "note_highlights"
BETWEEN_A_FIGURE_AND_ITS_UNIT = "\u202f"


class AsAVisitIsSummarised(NamedTuple):
    """One planned entry's summary and note highlight, as its own visit reads.

    `highlighted` is empty where the entry's note highlight quotes nothing that moves.
    """

    mrn: str
    at: int
    said: str
    read_as: str
    highlighted: str = ""
    reads_as: str = ""


AS_A_VISIT_IS_SUMMARISED: Dict[str, Tuple[AsAVisitIsSummarised, ...]] = {
    "train": (
        AsAVisitIsSummarised(
            "PT000242", 23,
            "Obinna was brought to the emergency department with step-wise rising fever, frontal"
            " headache, abdominal discomfort, constipation and loss of appetite for 1 week."
            " Febrile, toxic and dehydrated, distended tender abdomen with guarding, confused at"
            " times. Diagnosed with Complicated enteric fever with suspected perforation;"
            " admitted for IV ceftriaxone, serial abdominal examination and surgical review for"
            " perforation.",
            "Obinna was brought to the emergency department with a recurrent high-grade fever for"
            " 2 weeks, after completing a ceftriaxone course for a complicated enteric fever"
            " thirteen months ago. Less toxic than on the prior admission, mildly tender"
            " centrally with no guarding or rigidity, alert. Enteric fever relapse confirmed on"
            " blood culture; ceftriaxone 2 g intravenously once daily for 14 days pending"
            " susceptibility testing."),
        AsAVisitIsSummarised(
            "PT000268", 2,
            "prednisolone 60 mg/m2 daily (children) or 1 mg/kg (adults)",
            "prednisolone 1 mg/kg daily"),
        AsAVisitIsSummarised(
            "PT000384", 12,
            "injuries from being hit and kicked by a partner",
            "injuries from being struck and kicked by a relative"),
    ),
    "eval": (
        AsAVisitIsSummarised(
            "EV000173", 11,
            "painful, spreading redness of the leg for several weeks",
            "painful, spreading redness of the leg for 3 days"),
        AsAVisitIsSummarised(
            "EV000209", 8,
            "Mumbua was admitted to intensive care with submersion in a river pulled out by"
            " bystanders 1 hour before arrival",
            "Mumbua was brought to the emergency department with submersion in a river, pulled"
            " out by bystanders 2 hours before arrival"),
        AsAVisitIsSummarised(
            "EV000293", 1,
            "Fatoumata was seen in clinic with intrusive fears of contamination with repeated"
            " hand washing and checking taking over 2 hours a day for 6 weeks. Anxious, dry"
            " cracked hands from washing, insight retained that fears are excessive, Y-BOCS"
            " score 24. Diagnosed with Obsessive-compulsive disorder; CBT with exposure and"
            " response prevention, fluoxetine, emollient for hands, family guidance to avoid"
            " accommodating rituals.",
            "Fatoumata was seen in clinic for review of intrusive fears of contamination with"
            " repeated hand washing and checking, the washing now reduced to about 1.5 hours a"
            " day. Mildly anxious, hands with reduced fissuring on emollient, insight retained"
            " that fears are excessive, Y-BOCS score 20 down from 24. Obsessive-compulsive"
            " disorder with partial response to fluoxetine; continue fluoxetine 20 mg once"
            " daily, maintain weekly CBT with exposure and response prevention, emollient for"
            " hands, family guidance to avoid accommodating rituals, review in 4 weeks.",
            "Anxious, dry cracked hands from washing, insight retained that fears are excessive,"
            " Y-BOCS score 24",
            "Mildly anxious, hands with reduced fissuring on emollient, insight retained that"
            " fears are excessive, Y-BOCS score 20 down from 24"),
    ),
}


def the_plan_item_at(record: Dict[str, Any], at: int) -> Optional[Dict[str, Any]]:
    """Return the planned entry a row addresses, by its own event index."""
    return next((planned for planned in record.get("expected_event_timeline") or ()
                 if planned.get("event_index") == at), None)


def summarised_as_the_visit_reads(planned: Dict[str, Any],
                                  row: AsAVisitIsSummarised) -> Dict[str, int]:
    """Rewrite the summary and the note highlight taken from it, in place.

    Returns:
        What moved, empty where the entry has already settled.
    """
    moved: Dict[str, int] = {}
    said = planned.get(THE_SUMMARY)
    if isinstance(said, str) and row.said in said:
        planned[THE_SUMMARY] = said.replace(row.said, row.read_as, 1)
        moved["the summary"] = 1
    highlights = (planned.get("key_highlights") or {}).get(THE_NOTE_HIGHLIGHTS)
    for where, written in enumerate(highlights or ()):
        if written == row.highlighted:
            highlights[where] = row.reads_as
            moved["the note highlight"] = 1
    return moved


def _cohort(cohort: str) -> Dict[str, int]:
    """Settle every summary one cohort's roster names.

    Raises:
        ValueError: If a measured record or planned entry is no longer there.
    """
    path = DATA_DIR / RECORD_FILES[cohort]
    records = read(path)
    by_record = {one["mrn_no"]: one for one in records}
    written: Dict[str, int] = {}
    for row in AS_A_VISIT_IS_SUMMARISED[cohort]:
        planned = the_plan_item_at(by_record.get(row.mrn) or {}, row.at)
        if planned is None:
            msg = f"No planned entry {row.at} of {row.mrn}"
            raise ValueError(msg)
        for because, count in summarised_as_the_visit_reads(planned, row).items():
            written[because] = written.get(because, 0) + count
    if written:
        corpus_files.write(path, records)
    return written


def main() -> Dict[str, Dict[str, int]]:
    """Settle every summary the roster names.

    Returns:
        What moved in each cohort, empty where nothing did.
    """
    return {cohort: written for cohort in RECORD_FILES if (written := _cohort(cohort))}


if __name__ == "__main__":
    print(main())
