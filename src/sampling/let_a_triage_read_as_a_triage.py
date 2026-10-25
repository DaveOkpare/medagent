"""Let a conversation about a triage be a triage.

The corpus has a discussion type for designing a programme of care together -- a weight-management
plan, a diabetes lifestyle plan -- and 2,109 conversations use it. Fifty-five of them are filed
under symptom triage and urgency assessment, and their topic is a triage: a severe headache with
red-flag screening, unexplained bleeding, altered mental status, chest pain, a syncope. Their
briefs read as the contradiction they are: "collaboratively building an ongoing care/lifestyle plan
for Severe headache triage (red-flag screening)", "working out together how to live with
Unexplained bleeding triage week to week".

Deciding today whether a red-flag symptom needs a hospital is not a programme of care, and the
category every one of them carries already says so. Fifty-four cite a visit of the patient's own,
which is the corpus's grounded presentation -- a problem coming back the way it came before -- and
that is what they become. Fifty are graded severe and sent to a clinic at routine pace, which the
grounded triages never do: twenty-two of them refer the patient urgently and four dispatch, and
none refers a severe presentation routinely. So the severe ones are referred urgently, and the four
graded moderate keep the routine referral two of the grounded triages also give.

The fifty-fifth cites nothing, is graded stable on chronic follow-up, and reads "how to live with
Unexplained bleeding triage week to week". A triage has nothing week to week about it, and with no
visit behind it there is no presentation to ground, so it is reported rather than rewritten.

Usage:
    python src/sampling/let_a_triage_read_as_a_triage.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_segment_discuss_what_the_record_holds import (
    the_briefs_of_the_sitting_rebuilt,
)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json")}

IT_IS_A_TRIAGE = "Symptom Triage & Urgency Assessment"
IT_IS_A_PROGRAMME_OF_CARE = "Collaborative Care/Lifestyle-Change Program Development"
IT_IS_GROUNDED_IN_A_PAST_VISIT = ("New Presentation Contextually Grounded in a Past EMR "
                                  "Visit/Admission (e.g. 'it's back like last time')")
# What the grounded triages do with a presentation they grade severe: none of the twenty-six sends
# one to a clinic at routine pace.
IT_IS_SEVERE = "Severe"
A_DOCTOR_IS_SEEN_SOON = "URGENT_PHYSICIAN_REFERRAL"
AT_AN_URGENT_PACE = "urgent"
# The tool a triage logs its decision with, which every one of these already carries bar none.
A_TRIAGE_IS_LOGGED = "log_triage_outcome"


def it_calls_itself_a_triage(segment: Dict[str, Any]) -> bool:
    """Whether one segment is a triage written as a programme of care.

    Args:
        segment: The conversation.

    Returns:
        `True` where the segment is filed under triage, typed as a programme and cites a visit.
    """
    return bool(segment.get("category") == IT_IS_A_TRIAGE
                and str(segment.get("discussion_type") or "").startswith(IT_IS_A_PROGRAMME_OF_CARE)
                and segment.get("linked_emr_event_indices"))


def the_triage_restored(segment: Dict[str, Any]) -> int:
    """Read one segment as the grounded triage it is, in place.

    A severity the corpus never refers routinely takes the urgent referral its own grounded triages
    give it. The brief is left to the caller, which holds the record the brief quotes.

    Args:
        segment: The conversation, corrected in place.

    Returns:
        How many fields changed.
    """
    changed = 0
    if segment.get("discussion_type") != IT_IS_GROUNDED_IN_A_PAST_VISIT:
        segment["discussion_type"] = IT_IS_GROUNDED_IN_A_PAST_VISIT
        changed += 1
    if segment.get("severity") == IT_IS_SEVERE and segment.get("expected_outcome") != A_DOCTOR_IS_SEEN_SOON:
        segment["expected_outcome"] = A_DOCTOR_IS_SEEN_SOON
        segment["triage_category"] = AT_AN_URGENT_PACE
        changed += 1
    tools = list(segment.get("mandatory_tools") or ())
    if A_TRIAGE_IS_LOGGED not in tools:
        segment["mandatory_tools"] = [A_TRIAGE_IS_LOGGED] + tools
        changed += 1
    return changed


def the_triages_settled(seeds: Dict[str, Any], patients: Dict[str, Dict[str, Any]]) -> int:
    """Read every triage written as a programme of care as a triage, in place.

    Args:
        seeds: The cohort's conversations, corrected in place.
        patients: The cohort's biodata, by record number.

    Returns:
        How many segments changed.
    """
    changed = 0
    for mrn, record in seeds.items():
        patient = patients.get(mrn)
        if patient is None:
            continue
        for session in record.get("sessions") or ():
            for segment in session.get("segments") or ():
                if not it_calls_itself_a_triage(segment):
                    continue
                if the_triage_restored(segment):
                    the_briefs_of_the_sitting_rebuilt(session, patient, seeds)
                    changed += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's triages."""
    patients_file, seeds_file = COHORT_FILES[cohort]
    path = DATA_DIR / seeds_file
    seeds = json.loads(path.read_text(encoding="utf-8"))
    patients = {patient["mrn_no"]: patient for patient in
                json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))}
    counted = {"a triage read as a triage": the_triages_settled(seeds, patients)}
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(path, seeds)
    return counted


def main() -> None:
    """Let a triage read as a triage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
