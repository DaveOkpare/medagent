"""Let a diversity note be the one its patient and session would draw.

A brief's diversity note is drawn from the patient and from the segment's place in the corpus, so a
conversation that moves to another patient, or loses a motive the record rules out, holds a note
its own keys no longer produce. `let_the_diversity_note_match_its_conversation` leaves those where
they are, and its test pinned how many: 659 whose motive was taken out and 196 whose conversation
moved, on top of the 3,300 older ones. A pinned count of the notes a pass has disturbed is a
census of the pass rather than a property of the corpus, and it moves every time a pass runs.

Two of the three kinds can simply be drawn again.

A conversation filed under a patient it moved to is a conversation of that patient, and the draw
for it is theirs: the generator's note for the new patient and the session's place is as good as
the one the old patient's keys gave, because what the note says is how somebody of that life talks.

A note whose motive the record rules out holds no motive at all, and the generator now draws
another one from what the record allows. That is the draw the corpus would have made had the
pool been narrowed when it was written.

The third kind stays. A severe presentation referred urgently, or an ambulance, was drawn a motive
that says nothing is happening, which the generator cannot know because it never sees severity,
and drawing it again would hand that motive back. Those notes are the ones the test counts.

Usage:
    python src/sampling/let_a_note_be_drawn_for_the_patient_and_session_it_is_filed_under.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from data.presentation_axes import _RAN_OUT_OF_TABLETS, _everything_a_day_could_hand_a_patient
from sampling.add_segment_details import _diversity_note
from sampling.let_a_dispatch_be_prompted_by_something_urgent import (
    WHAT_AN_EMERGENCY_DENIES, the_clause_removed)
from sampling.let_a_fresh_severe_presentation_not_be_prompted_by_a_lapsed_refill import (
    is_a_fresh_severe_presentation)
from sampling.let_the_brief_name_the_day_the_clock_says import the_day_settled
from sampling.let_the_diversity_note_match_its_conversation import the_note_standing

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json")}
# The first record number the dispatch of a serial patient's surplus gave a new patient. Everything
# from here up was minted by `let_a_serial_catastrophe_go_to_its_own_patient`.
THE_FIRST_PATIENT_A_CONVERSATION_MOVED_TO = {"main": "PT001457", "eval": "EV999999"}


def lacks_only_a_motive_the_record_rules_out(said: str, wanted: str) -> bool:
    """Whether a stored note is the generator's note with one allowed motive taken out of it.

    Args:
        said: The stored note.
        wanted: The note the generator draws now.

    Returns:
        `True` where taking a motive out of `wanted` gives `said`, and the motive is not one an
        emergency or an urgent referral denies, which is the draw this pass must not repeat.
    """
    return any(the_clause_removed(wanted, motive) == said
               for motive in _everything_a_day_could_hand_a_patient()
               if motive in wanted and motive not in WHAT_AN_EMERGENCY_DENIES)


def lacks_only_a_motive_an_urgency_denies(said: str, wanted: str) -> bool:
    """Whether a stored note is the generator's note with an urgency-denying motive taken out.

    Args:
        said: The stored note.
        wanted: The note the generator draws now.

    Returns:
        `True` where taking one of the two quiet-moment or eight emergency-denying motives out of
        `wanted` gives `said`, which is a note this pass leaves as it is.
    """
    return any(the_clause_removed(wanted, motive) == said
               for motive in WHAT_AN_EMERGENCY_DENIES if motive in wanted)


def lacks_only_a_lapsed_refill_a_fresh_emergency_denies(segment: Dict[str, Any], said: str, wanted: str) -> bool:
    """Whether a stored note is the generator's note with the lapsed-refill motive taken out of an emergency.

    Args:
        segment: The conversation the note belongs to.
        said: The stored note.
        wanted: The note the generator draws now.

    Returns:
        `True` where the conversation is a fresh severe presentation and taking the lapsed refill
        out of `wanted` gives `said`, which is a note this pass leaves as it is, as is one that also lacks a motive an urgency denies.
    """
    if not is_a_fresh_severe_presentation(segment):
        return False
    without_it = the_clause_removed(wanted, _RAN_OUT_OF_TABLETS)
    return without_it == said or lacks_only_a_motive_an_urgency_denies(said, without_it)


def settled(cohort: str, patient: Dict[str, Any], record: Dict[str, Any]) -> int:
    """Draw again every note of one record whose keys moved, in place.

    Args:
        cohort: `main` or `eval`.
        patient: The patient.
        record: Their conversations, corrected in place.

    Returns:
        How many notes were drawn again.
    """
    moved_to = str(patient["mrn_no"]) >= THE_FIRST_PATIENT_A_CONVERSATION_MOVED_TO[cohort]
    drawn = 0
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            details = str(segment.get("details") or "")
            found = the_note_standing(details)
            if found is None:
                continue
            said = details[found[0]:found[1]]
            wanted = _diversity_note(segment, patient, session)
            if said.strip() == wanted.strip():
                continue
            if lacks_only_a_motive_an_urgency_denies(said.strip(), wanted.strip()):
                continue
            if lacks_only_a_lapsed_refill_a_fresh_emergency_denies(segment, said.strip(), wanted.strip()):
                continue
            if not (moved_to or lacks_only_a_motive_the_record_rules_out(said.strip(), wanted.strip())):
                continue
            trailing = said[len(said.rstrip()):]
            # The weekday the clock stamp holds overrides the one the draw names, so what is
            # compared with the brief as it stands is the note after that, or a note whose draw
            # names another day would be drawn again every run.
            redrawn = {**segment, "details": details[:found[0]] + wanted.strip() + trailing
                       + details[found[1]:]}
            the_day_settled(redrawn, str(patient.get("name") or ""))
            if redrawn["details"] != details:
                segment["details"] = redrawn["details"]
                drawn += 1
    return drawn


def _cohort(cohort: str, dry_run: bool) -> int:
    """Settle one cohort."""
    patient_file, seed_file = COHORT_FILES[cohort]
    patients, seeds = read(DATA_DIR / patient_file), read(DATA_DIR / seed_file)
    drawn = sum(settled(cohort, patient, seeds.get(patient["mrn_no"]) or {}) for patient in patients)
    if drawn and not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return drawn


def main() -> None:
    """Let every note be the one its patient and session would draw."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}))


if __name__ == "__main__":
    main()
