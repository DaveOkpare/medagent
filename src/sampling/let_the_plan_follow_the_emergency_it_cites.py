"""
Writes a week-to-week plan for an emergency as the recovery from it, not as a life lived with it.

A hundred and twenty-four collaborative care plans across the two cohorts are built around
something that is over in minutes, ends in theatre, or runs its course and is finished: a choking,
a cardiac arrest, a status epilepticus, a ruptured ectopic pregnancy, a suspected appendicitis, an
intestinal obstruction, a cholera, a typhoid, a severe malaria. Seventy-six of them open by
treating the episode as a condition the patient has: "Mukamana and
the AI are collaboratively building an ongoing care/lifestyle plan for Choking / Foreign Body
Airway Obstruction", "working out together how to live with Suspected bacterial meningitis
(pediatric danger signs) week to week" -- forty-six turns of lifestyle planning for an airway that
was blocked for ninety seconds.

The corpus already writes these conversations the right way round, and the other eight prove it:
"working out together how to manage Intestinal obstruction now that the last emergency visit is
behind them". A hundred and sixty-two segments use that framing, and its shape -- subacute,
severe, a routine clinic referral -- is the shape all but one of these already carry. Every one of
them cites the visit it would be recovering from, so only the opening sentence is wrong. It is
written here in the generic form: which of the three kinds of visit the record says it was, and
whether the patient was still in it on the day of the chat, belong to
`let_the_convalescent_chat_hold_no_crisis` and `let_the_tense_match_the_day_the_chat_is_on`, which
run after this pass and already hold those two invariants for the hundred and sixty-two briefs
that were written this way to begin with.

An outbreak is not one of these. A cholera outbreak, a dengue outbreak, an anthrax cluster: that
is a situation a household prepares for over weeks, which is what the discussion type says it is,
and the twelve segments about one are left alone.

The twenty-fifth is PT000656: a thirteen-year-old querying for herself, no visit cited, the plan
marked chronic and stable, and the condition a suspected bacterial meningitis read off pediatric
danger signs -- which a carer reads off an infant, and which is a blue-light emergency rather than
anything stable. There is no visit for that plan to follow, so the condition is the half that
moves, to one a thirteen-year-old and an assistant can plan week to week and that the segment's
own persona is already asking about: she opens worrying whether a fast coming up is allowed.

Usage:
    python src/sampling/let_the_plan_follow_the_emergency_it_cites.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_convalescent_chat_hold_no_crisis import THE_ADMISSION_IS_BEHIND_THEM

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("emr.json", "session_seeds.json"),
                "eval": ("emr_eval.json", "session_seeds_eval.json")}

# The discussion type that builds a plan over weeks rather than answering a question once.
A_PLAN_BUILT_WEEK_TO_WEEK = "Collaborative Care/Lifestyle-Change Program Development"
# A single episode, not a condition: it is over in minutes, it ends in theatre, or it runs its
# course and is finished.
AN_EPISODE_NOT_A_CONDITION = re.compile(
    r"choking|cardiac arrest|status epilepticus|bacterial meningitis|poliomyelitis"
    r"|h(?:a)?emorrhagic stroke|massive gastrointestinal|septic shock|appendicitis"
    r"|acute abdomen|intestinal obstruction|ruptured ectopic"
    r"|rift valley|lassa|ebola|marburg|cholera|typhoid|rabies|tetanus|botulism|meningococcal"
    r"|severe malaria|cerebral malaria|measles|hypovolemic shock", re.I)
# An outbreak is not an episode one patient had and recovered from: it is a situation a household
# prepares for, which is a plan built week to week in the way the discussion type says. The same
# goes for a complication that follows an illness and is itself lived with.
IT_IS_NOT_AN_EPISODE = re.compile(r"outbreak|cluster|post-measles", re.I)
# How the corpus already writes a plan made after the event. A plan written while the admission is
# still running is a different fault and is not this pass's to fix.
IT_IS_ALREADY_AFTERCARE = re.compile(
    r"how to manage .+ (?:now that the last (?:emergency visit|admission|clinic visit) is behind"
    r" them|while that admission is still going on)")
# The opening sentence, in both the spellings that treat the event as a life lived with it. The
# speaker runs to the first " and the AI", which is how every one of these details begins.
A_PLAN_OPENS = re.compile(
    r"^(?P<speaker>.+?) and the AI are (?:collaboratively building an ongoing care/lifestyle plan"
    r" for|working out together how to live with) (?P<condition>.+?)(?: week to week)?\.")
# The condition a plan with no visit behind it is written for instead, and the segment it belongs
# to, as (patient, session, segment, condition, acuity, severity).
AS_THE_PLAN_SHOULD_READ = (("PT000656", "S-001", "SEG-01", "Iron-deficiency anemia (dietary)",
                            "Chronic - Stable / Routine Follow-up", "Mild"),)


def it_cites_a_visit(encounters: Any, cited: Any) -> bool:
    """Whether a plan cites a visit of this patient's that it could be the recovery from.

    Args:
        encounters: The patient's visits.
        cited: The event numbers the segment cites.

    Returns:
        Whether at least one cited event is in the record.
    """
    here = {encounter["metadata"].get("event_index") for encounter in encounters or ()}
    return bool(set(cited or ()) & here)


def the_opening_reframed(details: str) -> str:
    """One plan's opening sentence rewritten as the recovery from the event it cites.

    The sentence is written in the generic form, because which of the three kinds of visit it was
    and whether the patient is still in it are held by `let_the_convalescent_chat_hold_no_crisis`
    and `let_the_tense_match_the_day_the_chat_is_on`, which are run after this pass.

    Args:
        details: The segment's brief.

    Returns:
        The brief, opening on the plan the record can actually hold.
    """
    opens = A_PLAN_OPENS.match(details)
    if opens is None:
        return details
    instead = (f"{opens.group('speaker')} and the AI are working out together how to manage"
               f" {opens.group('condition')} {THE_ADMISSION_IS_BEHIND_THEM}.")
    return instead + details[opens.end():]


def the_plans_settled(mrn: str, encounters: Any, record: Dict[str, Any]) -> int:
    """Reframe every plan in one record that lives with an event instead of recovering from it.

    Args:
        mrn: The patient's record number.
        encounters: Their visits, read for the setting of the one a plan cites.
        record: Their conversations, corrected in place.

    Returns:
        How many plans were reframed.
    """
    reframed = 0
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            details = str(segment.get("details") or "")
            if not str(segment.get("discussion_type") or "").startswith(A_PLAN_BUILT_WEEK_TO_WEEK):
                continue
            condition = str(segment.get("specific_condition_name") or "")
            if not AN_EPISODE_NOT_A_CONDITION.search(condition) or IT_IS_NOT_AN_EPISODE.search(condition):
                continue
            if IT_IS_ALREADY_AFTERCARE.search(details):
                continue
            if not it_cites_a_visit(encounters, segment.get("linked_emr_event_indices")):
                continue
            settled = the_opening_reframed(details)
            if settled != details:
                segment["details"] = settled
                reframed += 1
    return reframed


def the_condition_settled(mrn: str, record: Dict[str, Any]) -> int:
    """Give a plan with no visit behind it a condition it can be a plan for, in place.

    Args:
        mrn: The patient's record number.
        record: Their conversations, corrected in place.

    Returns:
        How many segments changed.
    """
    changed = 0
    for who, session_id, segment_id, condition, acuity, severity in AS_THE_PLAN_SHOULD_READ:
        if who != mrn:
            continue
        for session in record.get("sessions") or []:
            if session.get("session_id") != session_id:
                continue
            for segment in session.get("segments") or []:
                was = str(segment.get("specific_condition_name") or "")
                if segment.get("segment_id") != segment_id or was == condition:
                    continue
                segment["specific_condition_name"] = condition
                segment["details"] = str(segment.get("details") or "").replace(was, condition)
                segment["acuity"], segment["severity"] = acuity, severity
                changed += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's care plans."""
    emr_file, seed_file = COHORT_FILES[cohort]
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    reframed = sum(the_plans_settled(mrn, emr.get(mrn), record) for mrn, record in seeds.items())
    renamed = sum(the_condition_settled(mrn, record) for mrn, record in seeds.items())
    counted = {"a plan written as the recovery from the emergency it cites": reframed,
               "a plan given a condition it can be a plan for": renamed}
    counted = {name: how_many for name, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Run the pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, args.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
