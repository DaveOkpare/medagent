"""Call a conversation's discussion type by the one name the schema has for it.

`schema.conversations.DiscussionType` has eight members and the corpus uses nine strings. Three
hundred and twenty-five segments read "Explanation/Walkthrough of a Past EMR Visit (what happened,
what it meant, what the plan was)" where the schema -- and the other one thousand seven hundred
and twenty-two walkthroughs -- read "(what happened, what it means)".

A spelling nothing matches is not a cosmetic difference. `conversation.derive_mandatory_tools`
looks the discussion type up in a table keyed by the schema's own values and raises a `KeyError` on
anything else, so `fix_session_integrity`'s derived-field audit cannot reach a single segment of
either cohort: one unmatched value in three hundred and twenty-five segments mutes the audit for
all sixteen thousand seven hundred.

What follows the rename is the outcome. `derive_expected_outcome` reads the discussion type, and a
walkthrough of a past visit at moderate severity or worse ends in a routine clinic referral rather
than a cleared-up detail -- which is what the seventeen hundred correctly named walkthroughs
already say. Forty-eight of the three hundred and twenty-five move with it, and the triage category
and the complexity are re-derived from them.

What follows too is the session's own `themes`, which lists the discussion types its segments hold.
Two hundred and fifty-eight sessions name the old spelling there, and the viewer reports every one
of them as a session whose themes match none of its segments.

What does not follow is `mandatory_tools`. The canonical type derives a shorter list than these
segments carry, and the difference is the booking: a hundred and fifteen of them would lose
`schedule_appointment` and `check_appointment_availability` while still holding a confirmed
booking. The corpus does not maintain this field by derivation anyway -- six thousand three hundred
and twelve of its sixteen thousand three hundred and eighty-one correctly named segments already
differ from what the derivation gives -- so the tools stay as the conversation holds them, and that
larger class is left to its own pass.

Usage:
    python src/sampling/let_a_segment_name_the_discussion_type_the_schema_has.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.conversation import derive_expected_outcome
from schema.base import AcuityLevel, ComorbidityBurden, derive_complexity_tier, derive_triage_category
from schema.conversations import DiscussionType

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json")}

# The discussion type the corpus says, and the one the schema has for it.
AS_THE_DISCUSSION_TYPE_IS_NAMED: Dict[str, str] = {
    "Explanation/Walkthrough of a Past EMR Visit (what happened, what it meant, what the plan "
    "was)":
        "Explanation/Walkthrough of a Past EMR Visit (what happened, what it means)",
}
THE_SCHEMAS_OWN = frozenset(member.value for member in DiscussionType)


def the_name_the_schema_has(discussion_type: Any) -> str:
    """The schema's own name for a discussion type, where the corpus uses another.

    Args:
        discussion_type: The type as a segment names it.

    Returns:
        The schema's name, or `""` where the segment already uses one.
    """
    said = str(discussion_type or "")
    return "" if said in THE_SCHEMAS_OWN else AS_THE_DISCUSSION_TYPE_IS_NAMED.get(said, "")


def the_outcome_settled(segment: Dict[str, Any], patient: Dict[str, Any]) -> bool:
    """One segment's outcome, triage category and complexity derived from its own fields.

    Args:
        segment: The segment, corrected in place.
        patient: The patient, read for the burden the complexity rests on.

    Returns:
        Whether the outcome changed.
    """
    outcome = derive_expected_outcome(segment)
    moved = segment.get("expected_outcome") != outcome.value
    segment["expected_outcome"] = outcome.value
    segment["triage_category"] = derive_triage_category(outcome).value
    segment["complexity"] = derive_complexity_tier(
        AcuityLevel(segment["acuity"]),
        ComorbidityBurden(patient["baseline_comorbidity_burden"])).value
    return moved


def the_record_settled(record: Tuple[str, Dict[str, Any]], people: Dict[str, Any]) -> Counter:
    """One patient's segments named as the schema names them, in place.

    Args:
        record: The patient's number and their session-seed record, corrected in place.
        people: Every patient record in the cohort.

    Returns:
        What was corrected.
    """
    mrn, seeds = record
    patient = people.get(mrn)
    tally: Counter = Counter()
    if patient is None:
        return tally
    for session in seeds.get("sessions") or ():
        for position, theme in enumerate(session.get("themes") or ()):
            instead = the_name_the_schema_has(theme)
            if instead:
                session["themes"][position] = instead
                tally["a session theme naming the type its segments no longer do"] += 1
        for segment in session.get("segments") or ():
            instead = the_name_the_schema_has(segment.get("discussion_type"))
            if not instead:
                continue
            segment["discussion_type"] = instead
            tally["a discussion type the schema does not have"] += 1
            if the_outcome_settled(segment, patient):
                tally["an outcome the renamed type derives differently"] += 1
    return tally


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    patient_file, seed_file = COHORT_FILES[cohort]
    people = {patient["mrn_no"]: patient
              for patient in json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))}
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    for record in seeds.items():
        tally.update(the_record_settled(record, people))
    if sum(tally.values()) and not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} corrected")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
