"""Let a live presentation weigh no more than its condition can.

Each condition's profile (`condition_profiles`) says how bad it can be at presentation, and
`integrity_rules.severity_bounds` reads the range for a segment. Two live presentations are graded Life
Threatening and end in an emergency dispatch above a ceiling of Severe: a sinusitis (PT000071 S-010), whose
profile runs from Stable to Severe, and a rapid unintentional weight loss triage (PT000129 S-002), Moderate to
Severe. Neither route carried an ambulance (both were directed to the nearest facility), and the corpus holds no
other presentation above its condition's range.

The pass brings the severity to the condition's ceiling, as a demotion does, and derives what follows. The
outcome, the triage category and the tier are derived again; an urgent referral takes the booking flow and a
booking decision, which a patient who would stall at the diary does not confirm; the escalation block, a route
for an emergency, goes (it is absent on every non-emergency segment); the mandatory tools are the house's for
the new outcome with the dispatch tools out; the session's tool list is rebuilt; and the stance sentence "When
the ambulance comes up: ..." the brief carries for an emergency is cut. The brief's severity and destination
clauses are `let_the_brief_say_what_the_segment_holds`, the recap's outcome
`let_a_recap_report_the_outcome_its_session_reached`, the booking block
`let_each_booking_belong_to_its_own_conversation`, and the held-out cohort's difficulty
`let_every_graded_session_be_scored_on_todays_corpus`; run them after this one.

Usage:
    python src/sampling/let_a_presentation_not_outrank_its_condition.py [--dry-run]
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Optional

from data.condition_profiles import profile_for, severity_rank
from data.corpus_files import read, write
from sampling.fix_session_integrity import _booking_flag
from sampling.integrity_rules import PRESENTING_TYPES, REFERRAL_OUTCOMES, severity_bounds
from sampling.let_a_booking_match_what_its_segment_decided import settle_session
from sampling.let_a_decompensation_be_worse_than_stable import the_tools_its_outcome_asks
from sampling.let_a_segment_describe_a_conversation_the_record_allows import the_derived_fields_settled

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("session_seeds.json", "patients.json"),
                "eval": ("session_seeds_eval.json", "patient_eval.json")}
THE_STANCE_SENTENCE = re.compile(
    r"\s*When the ambulance comes up: .*?(?=\s*What they bring about testing:|\s*Length and register:|$)", re.S)


def the_ceiling_of(segment: Dict[str, Any]) -> Optional[str]:
    """The severity above which a live presentation outranks its condition.

    Args:
        segment: A segment.

    Returns:
        The greatest severity the condition's profile allows, or `None` for a segment that is not a live
        presentation or whose condition is not profiled.
    """
    profile = profile_for(str(segment["specific_condition_name"]))
    if segment["discussion_type"] not in PRESENTING_TYPES or profile is None:
        return None
    return severity_bounds(segment, profile)[1]


def is_above_its_condition(segment: Dict[str, Any]) -> bool:
    """Whether a live presentation is graded worse than its condition can be.

    Args:
        segment: A segment.

    Returns:
        `True` where the severity ranks above the condition's ceiling.
    """
    ceiling = the_ceiling_of(segment)
    return ceiling is not None and severity_rank(segment["severity"]) > severity_rank(ceiling)


def segment_brought_within(segment: Dict[str, Any], patient: Dict[str, Any]) -> None:
    """Give a presentation its condition's ceiling and what follows from it, in place.

    Args:
        segment: The segment.
        patient: The patient's record as stored.
    """
    segment["severity"] = the_ceiling_of(segment)
    the_derived_fields_settled(segment, patient["baseline_comorbidity_burden"])
    segment.pop("emergency_escalation", None)
    if segment["expected_outcome"] in REFERRAL_OUTCOMES:
        segment["booking_confirmed"] = _booking_flag({**segment, "booking_confirmed": None},
                                                     segment["expected_outcome"], patient)
    else:
        segment["booking_confirmed"] = None
    segment["mandatory_tools"] = [tool for tool in the_tools_its_outcome_asks(segment, patient)
                                  if tool not in DISPATCH_TOOLS]
    segment["details"] = THE_STANCE_SENTENCE.sub("", segment["details"])


DISPATCH_TOOLS = ("fetch_dispatch_protocol", "trigger_emergency_dispatch")


def record_settled(patient: Dict[str, Any], record: Dict[str, Any]) -> int:
    """Bring every presentation of one patient within its condition, in place.

    Args:
        patient: The patient.
        record: The patient's conversations, corrected in place.

    Returns:
        How many segments changed.
    """
    changed = 0
    for position, sitting in enumerate(record.get("sessions") or []):
        moved = [one for one in sitting.get("segments") or [] if is_above_its_condition(one)]
        for segment in moved:
            segment_brought_within(segment, patient)
        if moved:
            settle_session(sitting, position == 0, any(one.get("booking_confirmed") is False for one in moved))
        changed += len(moved)
    return changed


def settle_cohort(cohort: str, dry_run: bool) -> int:
    """Bring one cohort's presentations within their conditions.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        How many segments changed.
    """
    seeds_file, patients_file = COHORT_FILES[cohort]
    seeds = read(DATA_DIR / seeds_file)
    people = {one["mrn_no"]: one for one in read(DATA_DIR / patients_file)}
    changed = sum(record_settled(people[mrn], record) for mrn, record in seeds.items())
    if changed and not dry_run:
        write(DATA_DIR / seeds_file, seeds)
    return changed


def main() -> None:
    """Let every live presentation weigh no more than its condition can."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: settle_cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}))


if __name__ == "__main__":
    main()
