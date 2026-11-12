"""
Makes a patient's own record call them by their own name.

A hundred and twenty-three patients have a planned timeline whose summaries open with somebody
else's name: "Sarah was brought to the emergency department...", on the record of a woman called
Aisha. Every one is a patient the dispersals created, or one this corpus has since renamed. When an
illness moves to a patient of its own the dispersal rewrites the visits and the conversations it
carries across, and it hands over the planned timeline entries without rewriting those; when a
patient is renamed to stop two records sharing a name, the same entries are left behind.

On its own that would be a hundred and thirty-nine summaries nobody reads. It is worse than that,
because a brief that looks back at a visit quotes the summary verbatim -- that is what
`let_the_recap_quote_the_visit_it_cites` keeps true -- so the donor's name travels out of the
timeline and into ninety-four patients' conversations, where a reader meets a patient called Aisha
recalling what happened to Sarah.

Both are corrected here rather than leaving the conversations to be refreshed from the summaries
afterwards. Correcting the summary is exactly what stops the refresher recognising the quote as a
copy of it, so a pass that fixed only the timeline would strand every quote it had just orphaned.

A name in one of these entries is the patient's, because a planned summary says what happened to the
patient. Four exceptions. A relative named as a relative -- "her daughter Joy" -- is left alone,
and so is every part of the patient's own name, because a hyphenated one holds a name inside it and
rewriting Jean-Pierre's "Jean" gives Jean-Pierre-Pierre. The other two are words this corpus hands
out as given names which are not names where they are written: a word hyphenated into a compound
term, because Alpha-Fetoprotein is a laboratory analyte and not a patient called Alpha; and a day
or a month, because "a job they were hired for starts on Friday" is a date. Without those two the
detector reported twenty-nine passages and every one of them was a false positive -- fifteen
analytes and fourteen Fridays.

Usage:
    python src/sampling/let_every_record_name_its_own_patient.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
# Each cohort's patients, and the conversations that quote their planned summaries back.
COHORT_FILES = (("patients.json", "session_seeds.json"),
                ("patient_eval.json", "session_seeds_eval.json"))

# A capitalised word long enough to be a given name rather than an abbreviation.
A_NAME = re.compile(r"\b([A-Z][a-z]{3,})\b")
# What joins two names into one, so that each part can be recognised as the patient's own.
A_PART_OF_A_NAME = re.compile(r"[^A-Za-z]+")
# A name introduced as somebody else's is somebody else's: "her daughter Joy", "his neighbour Faith".
SOMEBODY_ELSE_IS_NAMED = re.compile(
    r"\b(?:her|his|their|mother|father|son|daughter|husband|wife|brother|sister|sibling|"
    r"neighbou?r|friend|aunt|uncle|cousin|niece|nephew|twin|co-?wife|guardian|carer|caregiver|"
    r"grand(?:mother|father|child|son|daughter)|child)\b[\s,'’\w]{0,16}$", re.I)
THE_WORDS_BEFORE_IT = 24
# What joins a word into a compound term. The corpus writes both of these between two capitals.
A_HYPHEN_JOINING_A_TERM = frozenset("-\u2011")
# The calendar words this corpus also hands out as given names. Only Friday is one today, but a
# date is never a name, so the whole calendar is named rather than the one that happens to clash.
A_DAY_OR_A_MONTH = frozenset((
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "January", "February", "March", "April", "June", "July", "August", "September",
    "October", "November", "December"))
# The fields of a planned event that are written in words about the patient.
WHAT_A_PLANNED_EVENT_SAYS = ("encounter_summary",)
WHAT_ITS_HIGHLIGHTS_SAY = "key_highlights"


def the_given_names_in_use(patients: List[Dict[str, Any]]) -> Set[str]:
    """Every given name the corpus hands out, which is what makes a stray name somebody else's.

    Args:
        patients: Every patient in both cohorts.

    Returns:
        The given names.
    """
    return {parts[0] for patient in patients
            if (parts := str(patient.get("name") or "").split())}


def _is_somebody_elses(written: str, found: re.Match) -> bool:
    """Whether a name is introduced as a relative's rather than used as the patient's."""
    return bool(SOMEBODY_ELSE_IS_NAMED.search(written[max(0, found.start() - THE_WORDS_BEFORE_IT):
                                                      found.start()]))


def _is_not_a_name_here(written: str, found: re.Match) -> bool:
    """Whether the word is a term or a date rather than anybody's name.

    `Alpha-Fetoprotein` is a laboratory analyte and `starts on Friday` is a day of the week, but
    Alpha and Friday are both given names this corpus hands out, so each would otherwise be
    rewritten to the patient's own.
    """
    if found.group(1) in A_DAY_OR_A_MONTH:
        return True
    before = written[found.start() - 1] if found.start() else ""
    after = written[found.end()] if found.end() < len(written) else ""
    return before in A_HYPHEN_JOINING_A_TERM or after in A_HYPHEN_JOINING_A_TERM


def as_the_patients_own(written: str, patient: Dict[str, Any], in_use: Set[str]) -> str:
    """One passage with every other patient's name in it put to this patient's name.

    Args:
        written: The passage.
        patient: The patient whose record it is.
        in_use: Every given name the corpus hands out.

    Returns:
        The passage, speaking about the patient it belongs to.
    """
    theirs = str(patient.get("name") or "").split()
    if not theirs:
        return written
    # Every part of their name, hyphens taken apart, so a Jean-Pierre keeps the Jean in it.
    own = {part for whole in theirs for part in A_PART_OF_A_NAME.split(whole) if part}

    def _settled(found: re.Match) -> str:
        name = found.group(1)
        if (name in own or name not in in_use or _is_somebody_elses(written, found)
                or _is_not_a_name_here(written, found)):
            return name
        return theirs[0]

    return A_NAME.sub(_settled, written)


def _every_passage_of(entry: Dict[str, Any]) -> List[Any]:
    """Each place one planned event writes about the patient in words."""
    highlights = entry.get(WHAT_ITS_HIGHLIGHTS_SAY) or {}
    return [(entry, field) for field in WHAT_A_PLANNED_EVENT_SAYS] + \
           [(highlights, field) for field in highlights]


def named_for_themselves(patient: Dict[str, Any], record: Dict[str, Any], in_use: Set[str]) -> int:
    """Put every name in one patient's own record to that patient's name, in place.

    Args:
        patient: The patient, corrected in place.
        record: Their conversations, whose briefs quote the summaries back.
        in_use: Every given name the corpus hands out.

    Returns:
        How many passages were rewritten.
    """
    rewritten = 0
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            written = str(segment.get("details") or "")
            if written and (settled := as_the_patients_own(written, patient, in_use)) != written:
                segment["details"] = settled
                rewritten += 1
    for entry in patient.get("expected_event_timeline") or []:
        for holder, field in _every_passage_of(entry):
            written = holder.get(field)
            if isinstance(written, str):
                if (settled := as_the_patients_own(written, patient, in_use)) != written:
                    holder[field] = settled
                    rewritten += 1
            elif isinstance(written, list):
                settled_list = [as_the_patients_own(item, patient, in_use) if isinstance(item, str)
                                else item for item in written]
                if settled_list != written:
                    holder[field] = settled_list
                    rewritten += 1
    return rewritten


def _cohort(cohort: Tuple[str, str], in_use: Set[str], dry_run: bool) -> Dict[str, int]:
    """Make one cohort's records name their own patients."""
    patients_file, seed_file = cohort
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    passages = people = 0
    for patient in patients:
        rewritten = named_for_themselves(patient, seeds.get(patient["mrn_no"]) or {}, in_use)
        passages += rewritten
        people += bool(rewritten)
    # Both files are large, so a run that rewrote nothing leaves them alone.
    if passages and not dry_run:
        write(DATA_DIR / patients_file, patients)
        write(DATA_DIR / seed_file, seeds)
    return {"passages rewritten": passages, "patients": people}


def main() -> None:
    """Let every record call its patient by their own name."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    # A given name is only somebody else's if the corpus hands it to somebody, and a cohort on its
    # own does not know the other cohort's names.
    everyone = [patient for patients_file, _ in COHORT_FILES
                for patient in json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))]
    in_use = the_given_names_in_use(everyone)
    print(json.dumps({cohort[0]: _cohort(cohort, in_use, arguments.dry_run)
                      for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
