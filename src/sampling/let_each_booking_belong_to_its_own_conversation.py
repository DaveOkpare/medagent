"""Rebuild the hundred and twenty-nine bookings that belong to somebody else's conversation.

Fifty-four booked conversations say the clinic will see the patient "within a week" while ending in
something that is not an urgent referral -- an administrative task completed, a record detail
clarified, self-care advised. The generator writes that field from one expression, `"a week" if
is_urgent(segment) else "two months"`, so it cannot have written these.

It did not. PT000648's booking carries the reference `PT000118|S-020|SEG-02|Primary Health
Centre|32`, and recomputing the first offered slot's id from that key reproduces the stored
`SLOT-373C53` exactly: the whole block -- the reference, the window, the six slots and their ids,
the facility, the patient's own stated constraints -- is PT000118's booking, sitting in another
patient's record. A hundred and twenty-nine bookings are like this. Eighty-seven name a different
patient, thirty-eight a different session of the same patient, four a different segment of the same
session; the off-by-one sessions are the fingerprint of conversations having been moved or
renumbered with the booking left behind.

A booking is a pure function of the conversation it belongs to, and nothing in it is free: the
reference is the key the clinic's diary is seeded from, every slot id is built from the same key,
the window follows the outcome, the facility follows the patient's record, and the constraints
follow the patient's work and age. So each of these is rebuilt by calling the functions that wrote
the others -- `facility_tier_for`, `plan_booking` and `apply_to_segment` -- rather than patching the
one field that was noticed. Patching the window alone would have left PT000648 holding six slots
whose ids still encode PT000118. Writing the block without `apply_to_segment` left eight
conversations whose rebuilt negotiation finds no time both sides can take still carrying
`booking_confirmed`, which is why the module's own writer does it and not this pass.

`apply_appointment_booking`, which owns these blocks, cannot be re-run: it estimates turns for
every segment first and raises on a discussion type the turn table has never held. Its rules are
imported instead, which is why only the hundred and twenty-nine wrong blocks move and the eleven
hundred and forty-seven correct ones are left untouched.

Run `let_the_brief_say_what_the_segment_holds` after this, because a brief states the booking it is
about.

A second round of a hundred and seventy, from the other end of the same function. What a patient
volunteers when a time is proposed comes from their working life, and `work_life_of` was misreading
a hundred and eighty-seven occupations: a hundred and sixty-nine bookings had a bank teller, a
software developer, a lawyer or an architect refusing slots because the children have to be
collected in the afternoon, and twenty-four marketing staff refusing them because Monday and
Thursday are market days and the stall cannot be left. The constraint is not a line of dialogue
that can be reworded on its own -- it decides which slots suit both sides, which decides what kind
of booking this is and whether a slot is confirmed at all -- so each of those blocks is rebuilt
whole, the same way.

Usage:
    python src/sampling/let_each_booking_belong_to_its_own_conversation.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.apply_appointment_booking import apply_to_segment
from sampling.appointment_negotiation import BookingSite, facility_tier_for, plan_booking

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

# How many parts of a reference name the conversation it belongs to: the record, the session and
# the segment. The facility and the day after them are what the clinic's endpoint rebuilds from.
A_REFERENCE_NAMES = 3
THE_PARTS_ARE_SPLIT_BY = "|"


def whose_booking_it_is(booking: Dict[str, Any]) -> Tuple[str, ...]:
    """The conversation a booking's own reference names.

    Args:
        booking: The stored booking block.

    Returns:
        (record, session, segment), or an empty tuple where the reference does not name one.
    """
    parts = str(booking.get("booking_ref") or "").split(THE_PARTS_ARE_SPLIT_BY)
    return tuple(parts[:A_REFERENCE_NAMES]) if len(parts) >= A_REFERENCE_NAMES else ()


def what_the_writer_would_produce(site: BookingSite, segment: Dict[str, Any]) -> Dict[str, Any]:
    """The booking this conversation would be given now, without writing it onto the segment.

    Args:
        site: The session the segment belongs to.
        segment: The referral segment.

    Returns:
        The block, built from a copy so nothing is written until it is wanted.
    """
    trial = dict(segment)
    apply_to_segment(site, trial, plan_booking(site, trial))
    return trial["appointment_booking"]


def why_it_is_not_its_own(booking: Dict[str, Any], wanted: Dict[str, Any],
                          key: Tuple[str, ...]) -> str:
    """What is stale about a booking, named for the report, or an empty string if nothing is.

    Args:
        booking: The stored block.
        wanted: The block the writer would produce now.
        key: (record, session, segment) the booking sits on.

    Returns:
        A short description, or `""`.
    """
    if booking == wanted:
        return ""
    if whose_booking_it_is(booking) != key:
        return "a booking belonging to another conversation"
    if booking.get("facility_tier") != wanted.get("facility_tier"):
        return "a booking at a facility the record no longer refers to"
    if str(booking.get("booking_ref")) != str(wanted.get("booking_ref")):
        return "a booking keyed to the day its conversation used to be held on"
    if booking.get("patient_constraints") != wanted.get("patient_constraints"):
        return "a booking quoting a week the patient's occupation does not give them"
    return "a booking whose slots are not the ones its clinic has free"


def the_bookings_rebuilt(patients: List[Dict[str, Any]], emr: Dict[str, Any],
                         seeds: Dict[str, Any], tally: Counter) -> int:
    """Rebuild every booking whose reference names a conversation other than its own.

    Args:
        patients: The cohort's patients, read for the facility and the constraints.
        emr: The cohort's EMR, read for the facility.
        seeds: The cohort's conversations, corrected in place.
        tally: Counter of what was rebuilt, updated in place.

    Returns:
        How many bookings changed.
    """
    held = {patient["mrn_no"]: patient for patient in patients}
    rebuilt = 0
    for mrn, record in seeds.items():
        patient = held.get(mrn)
        if patient is None:
            continue
        tier = facility_tier_for(patient, emr.get(mrn, []))
        for session in record.get("sessions") or ():
            site = BookingSite(patient, session, tier)
            for segment in session.get("segments") or ():
                booking = segment.get("appointment_booking")
                if not booking:
                    continue
                wanted = what_the_writer_would_produce(site, segment)
                why = why_it_is_not_its_own(
                    booking, wanted, (mrn, session["session_id"], segment["segment_id"]))
                if not why:
                    continue
                apply_to_segment(site, segment, plan_booking(site, segment))
                tally[why] += 1
                rebuilt += 1
    return rebuilt


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was rebuilt.
    """
    patient_file, emr_file, seed_file = COHORT_FILES[cohort]
    seed_path = DATA_DIR / seed_file
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads(seed_path.read_text(encoding="utf-8"))
    tally: Counter = Counter()
    if the_bookings_rebuilt(patients, emr, seeds, tally) and not dry_run:
        write(seed_path, seeds)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, args.dry_run)
        print(f"{cohort}: {sum(tally.values())} bookings rebuilt")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
