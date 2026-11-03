"""
Finishes the reframing `let_the_plan_follow_the_emergency_it_cites` began, by the schema's rule.

That pass found a hundred and twenty-four care plans built around an episode that is over in
minutes or ends in theatre, and rewrote seventy-six of them as the recovery from the visit they
cite. It chose them with a hand-written regex of episode names, and a regex of names misses names:
`Malaria, severe or complicated` is not spelled "severe malaria", a sporadic meningitis is not a
bacterial one, and nothing in it reaches a pancreatitis, a pneumothorax, a Guillain-Barre syndrome,
a scorpion sting or an extrapulmonary tuberculosis.

The condition schema already answers the question the regex was asking. `plan_eligible` is the
field that says whether a condition is one a patient lives with week to week, and
`integrity_rules` reads it: a care-plan conversation about a condition it is false for is
`NOT_PLAN_ELIGIBLE`. A hundred and eighty-two segments are, and the reading splits them:

* A hundred and thirteen already open as the recovery -- "working out together how to manage
  Cholera now that the last emergency visit is behind them" -- which is the framing the corpus
  settled on and is not a fault at all.
* Eight are an outbreak or a zoonotic cluster, which is a situation a household prepares for over
  weeks rather than an episode one patient had. The earlier pass exempted them deliberately and
  they stay exempt here.
* Fifty-nine open as a life lived with the episode. Every one of them cites a visit in its own
  record, so only the opening sentence is wrong, and it is written here with the word the record
  gives for that visit -- forty-five an emergency visit, fourteen an admission -- rather than the
  generic "admission" the earlier pass wrote and left to a later pass to correct.
* Two have no visit to follow, so the sentence cannot be rewritten and the condition is the half
  that moves. Both are named in `AS_THE_PLAN_IS_REPOINTED` with the reading behind them. A session's
  recap names the topics its segments discuss, so each of those two recaps follows its segment here
  rather than waiting for `let_a_recap_name_the_topics_its_session_discussed` to be run again.

Nothing else moves. All fifty-nine already carry a settled acuity and none demands an ambulance,
which are the other two invariants `let_the_convalescent_chat_hold_no_crisis` holds over a
convalescent brief, so this pass leaves both alone rather than asserting them twice.

Usage:
    python src/sampling/let_a_plan_the_schema_forbids_follow_its_own_visit.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.condition_profiles import CONDITION_PROFILES
from data.corpus_files import write
from sampling.let_a_recap_name_the_topics_its_session_discussed import (
    THE_RECAPS,
    recapped,
    the_recap_of,
)
from sampling.let_the_convalescent_chat_hold_no_crisis import (
    is_convalescent,
    the_settings_of,
    what_they_came_out_of,
)
from sampling.let_the_plan_follow_the_emergency_it_cites import (
    A_PLAN_BUILT_WEEK_TO_WEEK,
    A_PLAN_OPENS,
    IT_IS_NOT_AN_EPISODE,
    it_cites_a_visit,
)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}
# What was measured, as the docstring sets it out. A re-run finds nothing.
# Twenty-five more since `let_the_chat_stand_clear_of_the_visit` retyped the conversations that
# said an illness was back while the patient was still in hospital with it: each became a care
# plan on a condition `plan_eligible` is false for, and each was written in the recovery framing
# this pass settled on, so the whole of the increase lands in the bucket that is not a fault.
PLANS_THE_SCHEMA_FORBIDS = 207
PLANS_ALREADY_READING_AS_RECOVERY = 138
PLANS_ABOUT_AN_OUTBREAK = 8
PLANS_REFRAMED = 59
PLANS_WITH_NO_VISIT_TO_FOLLOW = 2


class AsThePlanIsRepointed(NamedTuple):
    """One plan with no visit to follow, pointed at a condition its own record can hold."""

    mrn: str
    session_id: str
    segment_id: str
    was: str
    instead: str
    category: str
    severity: str
    cites: Tuple[int, ...]


# Ifeanyi's extrapulmonary tuberculosis is diagnosed in the emergency department a month after this
# conversation, and the plan that follows it is already written in S-016. He carries chronic heart
# failure, his record holds an outpatient review of it in the very month of this chat, and no other
# conversation plans it. Fadzai leads with "nose with bruising", treated at home alongside whatever
# the clinic last gave her: recurrent epistaxis is a thing one manages week to week, where
# unexplained bleeding is a triage question her own earlier segment already asks. Her severity rises
# to the floor of the condition she is given, which is the lowest the schema allows for it.
AS_THE_PLAN_IS_REPOINTED: Tuple[AsThePlanIsRepointed, ...] = (
    AsThePlanIsRepointed("PT000192", "S-014", "SEG-01", "Tuberculosis, extrapulmonary",
                         "Chronic Heart Failure",
                         "Chronic Disease & Non-Communicable Disease (NCD) Management",
                         "Moderate", (21,)),
    AsThePlanIsRepointed("PT000661", "S-002", "SEG-01", "Unexplained bleeding triage",
                         "Epistaxis (nosebleed)", "Ear, Nose, Throat, Eye & Dental Health",
                         "Mild", ()),
)


def forbids_a_plan(segment: Dict[str, Any]) -> bool:
    """Whether a segment builds a care plan the condition schema says cannot be built.

    An outbreak is exempt, as it is in the pass this one finishes: preparing a household for one is
    exactly the week-to-week work the discussion type describes.

    Args:
        segment: The session segment.

    Returns:
        Whether this is a care-plan conversation about a condition that is not plan-eligible.
    """
    if not str(segment.get("discussion_type") or "").startswith(A_PLAN_BUILT_WEEK_TO_WEEK):
        return False
    named = str(segment.get("specific_condition_name") or "")
    profile = CONDITION_PROFILES.get(named)
    return (profile is not None and not profile.plan_eligible
            and not IT_IS_NOT_AN_EPISODE.search(named))


def the_opening_as_recovery(details: str, called: str) -> str:
    """One plan's opening sentence rewritten as the recovery from the visit it cites.

    Args:
        details: The segment's brief.
        called: What the record calls the visit, from `what_they_came_out_of`.

    Returns:
        The brief, opening on the recovery rather than on a life lived with the episode.

    Raises:
        ValueError: If the brief does not open the way a care plan's brief opens.
    """
    opens = A_PLAN_OPENS.match(details)
    if opens is None:
        msg = f"Brief does not open as a care plan: {details[:80]!r}"
        raise ValueError(msg)
    instead = (f"{opens.group('speaker')} and the AI are working out together how to manage"
               f" {opens.group('condition')} now that the last {called} is behind them.")
    return instead + details[opens.end():]


def the_plans_followed(patient: Dict[str, Any], encounters: Any, record: Dict[str, Any]) -> int:
    """Open every forbidden plan in one record on the visit it is the recovery from, in place.

    Args:
        patient: The patient, read for where each of their visits happened.
        encounters: Their visits, read for whether a cited one is really theirs.
        record: Their conversations, corrected in place.

    Returns:
        How many briefs were reframed.
    """
    settings = the_settings_of(patient)
    reframed = 0
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            cited = segment.get("linked_emr_event_indices")
            if not forbids_a_plan(segment) or is_convalescent(segment):
                continue
            if not it_cites_a_visit(encounters, cited):
                continue
            segment["details"] = the_opening_as_recovery(
                str(segment.get("details") or ""), what_they_came_out_of(segment, settings))
            reframed += 1
    return reframed


def the_plan_repointed(record: Dict[str, Any], row: AsThePlanIsRepointed) -> bool:
    """Point one plan at the condition its own record can hold, in place.

    Args:
        record: The patient's conversations, corrected in place.
        row: The reading of what the plan should be about.

    Returns:
        Whether the plan moved; `False` where it already reads that way.

    Raises:
        ValueError: If the segment is gone, or names neither condition.
    """
    for session in record.get("sessions") or []:
        if session.get("session_id") != row.session_id:
            continue
        for segment in session.get("segments") or []:
            if segment.get("segment_id") != row.segment_id:
                continue
            named = str(segment.get("specific_condition_name") or "")
            if named == row.instead:
                return False
            if named != row.was:
                msg = f"{row.mrn} {row.segment_id} names {named!r}, not {row.was!r}"
                raise ValueError(msg)
            segment["specific_condition_name"] = row.instead
            segment["category"] = row.category
            segment["severity"] = row.severity
            segment["linked_emr_event_indices"] = list(row.cites)
            segment["details"] = str(segment["details"]).replace(row.was, row.instead)
            return True
    msg = f"{row.mrn} has no {row.session_id}/{row.segment_id}"
    raise ValueError(msg)


def the_recap_followed(recaps: Dict[str, Any], record: Dict[str, Any],
                       row: AsThePlanIsRepointed) -> bool:
    """Name the condition a plan was pointed at in the recap of its own session, in place.

    Args:
        recaps: Every record's past-session recaps, corrected in place.
        record: The patient's conversations, read for the session the recap is of.
        row: The reading of what the plan should be about.

    Returns:
        Whether the recap moved; `False` where it already names the new condition.

    Raises:
        ValueError: If the session or its recap is gone.
    """
    session = next((one for one in record.get("sessions") or []
                    if one.get("session_id") == row.session_id), None)
    recap = the_recap_of(recaps.get(row.mrn), row.session_id)
    if session is None or recap is None:
        msg = f"{row.mrn} has no recap of {row.session_id}"
        raise ValueError(msg)
    return recapped(recap, session) is not None


def _cohort(cohort: str, recaps: Dict[str, Any], dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's forbidden care plans."""
    patients_file, emr_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    encounters = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    counted = {"plans opening on the visit they recover from": 0,
               "plans pointed at a condition the record holds": 0,
               "recaps following the plan they are about": 0}
    for patient in patients:
        mrn = patient["mrn_no"]
        record = seeds.get(mrn) or {}
        counted["plans opening on the visit they recover from"] += the_plans_followed(
            patient, encounters.get(mrn), record)
        for row in AS_THE_PLAN_IS_REPOINTED:
            if row.mrn != mrn:
                continue
            counted["plans pointed at a condition the record holds"] += the_plan_repointed(
                record, row)
            counted["recaps following the plan they are about"] += the_recap_followed(
                recaps, record, row)
    if not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Let no care plan be built around an episode the schema says cannot be lived with."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    path = DATA_DIR / THE_RECAPS
    recaps = json.loads(path.read_text(encoding="utf-8"))
    counted = {cohort: _cohort(cohort, recaps, arguments.dry_run) for cohort in COHORT_FILES}
    if not arguments.dry_run:
        write(path, recaps)
    print(json.dumps(counted, indent=1))


if __name__ == "__main__":
    main()
