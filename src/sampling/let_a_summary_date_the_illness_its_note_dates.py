"""Let an encounter summary date the illness its own note dates.

A summary opens with the complaint the patient came with and how long they have had it, and so
does the note. 74 pairs disagree, and most of them are not disagreeing at all -- which is the
whole difficulty of this class.

Three readings have to be taken away before a pair means anything. A figure after a duration can
say how much of each day the illness takes ("intrusive fears and checking rituals for 2 hours a
day" against an illness of three months) or how long one episode runs ("periods lasting seven
days" against three months of them). And a duration beside a change verb says how long the
illness has been getting worse, not how long it has run: a discharge that "increased in volume
over the past two days" in an illness of ten days, patches that "have become slightly larger over
the last three months" in a vitiligo of three years, a pain that "remains the dominant problem"
over seven weeks of a three-year injury. Comparing any two durations in the two texts reports 258
pairs in the eval cohort alone; requiring the two openings to be describing the same complaint,
by the symptom words they share, and then taking those three readings away, leaves 15.

Three more came from a suite this pass had not thought to answer to. Correcting PT000212's third
visit to the three days its note states made that summary word for word identical to its second
visit's, which `test_no_two_visits_read_word_for_word` reports. Reading all three showed the
duplicate was the symptom: its second visit's note says "a 24-hour history of fever" and its
seventh says the fever has run "for the past two days since the last visit", and both summaries
said three days. The detector could not see either -- a 24-hour history is not written "for N
days", and "continues to have" is a change verb the onset guard takes away -- so the three are
settled together and the summaries read as their own notes do.

EV000009 is the same collision read the other way. Correcting its twenty-third visit to the two
months its note states made that summary identical to its first visit's, and there both notes
really do say two months -- but the first one says the symptoms "have persisted for another two
months, similar to her last visit", which is a continuation and not an onset. So the first
summary takes the note's own word, "for another 2 months", and the two visits read as the
different visits they are.

Thirteen of the fifteen are a plain disagreement about the same symptom list, and the note is the
record: it dates the symptoms specifically and in the patient's own account, where the summary is
a restatement. The other two are a change verb of the same kind -- "re-appeared over the last ten
days" against two weeks, "intensified over the past three weeks" against six -- so they are left
alone on the same grounds. The first of them needs the non-breaking hyphen the corpus writes
"re\u2011appeared" with: a guard spelling that verb with an ASCII hyphen reads its note as an
onset and reports it.

The summary keeps its own idiom. The corpus writes digits in a summary and words in a note, so a
note's "for the past three days" becomes "for 3 days" and not "for three days".

A brief quotes the summary verbatim, so `let_the_recap_quote_the_visit_it_cites` carries each of
these into the briefs afterwards.

Usage:
    python src/sampling/let_a_summary_date_the_illness_its_note_dates.py
"""

from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

from data import corpus_files

from data.corpus_files import read

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RECORD_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
THE_SUMMARY = "encounter_summary"


class AsAnIllnessIsDated(NamedTuple):
    """One summary's duration, with the one its visit's own note states."""

    mrn: str
    at: int
    said: str
    read_as: str


AS_AN_ILLNESS_IS_DATED: Dict[str, Tuple[AsAnIllnessIsDated, ...]] = {
    "train": (
        AsAnIllnessIsDated("PT000116", 2, "for 3 months", "for 2 weeks"),
        AsAnIllnessIsDated("PT000185", 9, "for 2 days", "for 3 days"),
        AsAnIllnessIsDated("PT000212", 3, "for 2 days", "for 3 days"),
        AsAnIllnessIsDated("PT000212", 2, "for 3 days", "for 24 hours"),
        AsAnIllnessIsDated("PT000212", 7, "for 3 days", "for 2 days"),
        AsAnIllnessIsDated("PT000219", 12, "for 1 day", "for 3 days"),
        AsAnIllnessIsDated("PT000225", 2, "for 2 weeks", "for 5 days"),
        AsAnIllnessIsDated("PT000322", 16, "for 3 days", "for 2 days"),
        AsAnIllnessIsDated("PT000370", 8, "for 3 days", "for 24 hours"),
        AsAnIllnessIsDated("PT000490", 23, "for 1 day", "for 3 days"),
        AsAnIllnessIsDated("PT001348", 1, "for 1 day", "for 2 days"),
    ),
    "eval": (
        AsAnIllnessIsDated("EV000009", 1, "for 2 months", "for another 2 months"),
        AsAnIllnessIsDated("EV000009", 23, "for 3 months", "for 2 months"),
        AsAnIllnessIsDated("EV000042", 7, "for 3 days", "for 5 days"),
        AsAnIllnessIsDated("EV000154", 16, "for 1 day", "for 8 days"),
        AsAnIllnessIsDated("EV000197", 1, "for 2 days", "for 7 days"),
    ),
}


def the_plan_item_at(record: Dict[str, Any], at: int) -> Optional[Dict[str, Any]]:
    """Return the planned entry a row addresses, by its own event index."""
    return next((planned for planned in record.get("expected_event_timeline") or ()
                 if planned.get("event_index") == at), None)


def dated_as_the_note_dates_it(planned: Dict[str, Any], row: AsAnIllnessIsDated) -> int:
    """Date the summary as its visit's note dates the illness, in place.

    Returns:
        How many durations moved, which is nought once the summary has settled.
    """
    said = planned.get(THE_SUMMARY)
    if not isinstance(said, str) or row.said not in said:
        return 0
    planned[THE_SUMMARY] = said.replace(row.said, row.read_as, 1)
    return 1


def _cohort(cohort: str) -> int:
    """Date every summary one cohort's roster names.

    Raises:
        ValueError: If a measured record or planned entry is no longer there.
    """
    path = DATA_DIR / RECORD_FILES[cohort]
    records = read(path)
    by_record = {one["mrn_no"]: one for one in records}
    dated = 0
    for row in AS_AN_ILLNESS_IS_DATED[cohort]:
        planned = the_plan_item_at(by_record.get(row.mrn) or {}, row.at)
        if planned is None:
            msg = f"No planned entry {row.at} of {row.mrn}"
            raise ValueError(msg)
        dated += dated_as_the_note_dates_it(planned, row)
    if dated:
        corpus_files.write(path, records)
    return dated


def main() -> Dict[str, int]:
    """Date every summary the roster names.

    Returns:
        How many durations moved in each cohort, empty where none did.
    """
    return {cohort: dated for cohort in RECORD_FILES if (dated := _cohort(cohort))}


if __name__ == "__main__":
    print(main())
