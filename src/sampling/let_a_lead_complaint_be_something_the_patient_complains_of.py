"""
Takes ten briefs off a lead complaint that is not a complaint.

A brief tells whoever writes the conversation which part of the illness the patient mentions first:
"of everything this condition brings, they lead with heartburn and the rest only comes out when
asked". The complaint is drawn from the condition's own authored history by
`data.presentation_axes.complaints_in`, which splits that history on its commas and its "and"s and
drops the fragments that qualify a complaint rather than being one -- a duration, a context, a
timing.

A fragment opening with a bare "on" was not among them, so four histories offered one as though a
patient could lead with it. Six reflux briefs had the patient leading with "on lying down", which is
when the heartburn comes rather than anything they would say they have, and four breast-cancer
briefs with "on endocrine therapy", which is what the patient is taking. `_NOT_A_COMPLAINT` now
refuses a bare "on", and the two histories nothing currently leads with -- "on ART since diagnosis",
"on a diet of mostly refined staples" -- are refused with them.

The six reflux briefs lead instead with the complaint the same stable choice lands on once the
timing is out of the running, so each still differs from its neighbours. A breast-cancer follow-up
has only the one complaint left, and `lead_complaint` says nothing at all about a presentation that
offers no choice, so those four briefs lose the clause the way every brief without a second
complaint does.

Only the leads the corrected filter refuses are corrected. Asking the wider question -- whether a
brief's stated lead is still in its history's candidate list at all -- flags ninety-eight, because
templates and their age and sex variants moved after those briefs were written, and the redraw it
offers is worse than the drift: a constipation becoming a snore, a facial droop becoming nothing.
That is drift, not a fault.

Usage:
    python src/sampling/let_a_lead_complaint_be_something_the_patient_complains_of.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.presentation_axes import is_a_complaint, lead_complaint
from sampling.add_segment_details import authored_history

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("session_seeds.json", "patients.json"),
                "eval": ("session_seeds_eval.json", "patient_eval.json")}

AS_A_LEAD_READS = re.compile(
    r"of everything this condition brings, they lead with (?P<complaint>.+?) "
    r"and the rest only comes out when asked")


def the_lead_the_brief_states(segment: Dict[str, Any]) -> Optional[str]:
    """The complaint a brief says the patient mentions first.

    Args:
        segment: One session segment.

    Returns:
        The complaint, or `None` for a brief that names none.
    """
    stated = AS_A_LEAD_READS.search(str(segment.get("details") or ""))
    return stated.group("complaint") if stated else None


def the_brief_led_by(segment: Dict[str, Any], complaint: Optional[str]) -> str:
    """The brief with its lead-complaint clause rewritten, or dropped where there is no choice.

    Args:
        segment: The segment whose brief states a lead complaint.
        complaint: The complaint to lead with, or `None` to drop the clause entirely.

    Returns:
        The brief, rewritten.
    """
    written = str(segment["details"])
    stated = AS_A_LEAD_READS.search(written)
    if complaint:
        return written.replace(stated.group(0), stated.group(0).replace(
            stated.group("complaint"), complaint, 1), 1)
    return written.replace(f"{stated.group(0)}; ", "", 1)


def the_record_corrected(record: Dict[str, Any], patient: Dict[str, Any], tally: Counter) -> int:
    """Correct one patient's briefs.

    Args:
        record: One patient's session-seed record, corrected in place.
        patient: The biodata record that owns it.
        tally: What was corrected, updated in place.

    Returns:
        How many briefs were corrected.
    """
    corrected = 0
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            stated = the_lead_the_brief_states(segment)
            if stated is None or is_a_complaint(stated):
                continue
            condition = segment["specific_condition_name"]
            history = authored_history(condition, patient, session)
            instead = lead_complaint(history, patient["mrn_no"], session["session_id"],
                                     segment["segment_id"], condition)
            segment["details"] = the_brief_led_by(segment, instead)
            tally[f"a brief led by {stated!r} now led by {instead!r}"] += 1
            corrected += 1
    return corrected


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort's briefs.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    seed_file, patient_file = COHORT_FILES[cohort]
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    roster = {patient["mrn_no"]: patient
              for patient in json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))}
    tally: Counter = Counter()
    corrected = sum(the_record_corrected(record, roster[mrn], tally)
                    for mrn, record in seeds.items())
    if corrected and not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return tally


def main() -> None:
    """Let every lead complaint be something the patient complains of."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} corrected")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
