"""Let an educational question name who it is about when the topic is not the asker's.

`integrity_rules._general_question_waivers` lets an adult ask an educational question about
anyone: a grandmother may ask about vitamin A for a toddler, a man about what a partner's pelvic
inflammatory disease means, a parent on a child's account about a vaccine or a diet for the
household. That waiver is right, and this leaves it whole.

What it leaves behind is a brief that says nothing about it. Of the educational segments whose
topic falls outside the asker's own age or sex, all but a handful open "brings up Vitamin A
supplementation schedule out of general curiosity", on a 34-year-old with no child anywhere in the
record. The conversation is plausible and the page gives no reason for it, so a model reading the
brief cannot tell a curious stranger from a mother, and an assistant that holds the patient's
record cannot tell that the answer is about somebody who is not the patient. A brief for a question
that is not about the asker should say whose question it is.

So the opening sentence of such a brief is rewritten to name who the question is for, in the
relation the asker's years and the topic's own window give: a child in their family for a child's
topic, a grandchild once the asker is past fifty-five, a young person for an adolescent's, an older
relative for an elder's, a younger one where the topic is for people younger than the asker, a woman or a man close to them where the topic belongs to the other sex.
Where a parent speaks on a child's account about a topic for adults, the question is somebody
else's in the household, not the child's. Whoever it is, the sentence says plainly that the answer is
not about the patient whose record the AI holds, which is what the corpus already tells the
assistant about a man asking after his partner's diagnosis.

Nothing in the record changes, and no relative is invented in it: the clause lives in the brief,
which is a scenario description for the conversation and not a fact about the patient. A brief that
already names whom it is asked for is left as it is.

Usage:
    python src/sampling/let_an_educational_question_name_who_it_is_about.py [--dry-run]
"""

import argparse
import copy
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, FrozenSet, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.condition_profiles import ConditionProfile, profile_for
from data.corpus_files import read, write
from sampling.integrity_rules import (
    IssueCode, PatientContext, build_patient_context, condition_age, condition_fit_issues,
    segment_scope)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "session_seeds.json", "emr.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json", "emr_eval.json")}

AN_EDUCATIONAL_INQUIRY = "Educational Inquiry (drug info, myths/beliefs, disease education)"
# Any type that the fit checks do not waive, so that the age and sex checks run in full.
A_TYPE_NOTHING_IS_WAIVED_FOR = (
    "Collaborative Care/Lifestyle-Change Program Development (e.g. a weight-management plan, a "
    "postpartum-depression support plan, a diabetes lifestyle plan)")
THE_MISFITS_THAT_NEED_A_REASON = frozenset({IssueCode.AGE_MISFIT, IssueCode.SEX_MISFIT})

CHILD_TOPIC_MAX_AGE = 12
YOUTH_TOPIC_MAX_AGE = 24
ELDER_TOPIC_MIN_AGE = 40
GRANDPARENT_MIN_AGE = 55
ADULT_AGE = 18

A_CHILD = "a child in their family"
A_GRANDCHILD = "a grandchild"
A_YOUNG_PERSON = "a young person in their family"
AN_OLDER_RELATIVE = "an older relative"
A_RELATIVE = "a relative"
A_WOMAN_CLOSE_TO_THEM = "a woman close to them"
A_MAN_CLOSE_TO_THEM = "a man close to them"
SOMEBODY_ELSE_AT_HOME = "somebody else in the household"
A_YOUNGER_RELATIVE = "a younger relative"
THE_SEX_A_TOPIC_BELONGS_TO = {"F": A_WOMAN_CLOSE_TO_THEM, "M": A_MAN_CLOSE_TO_THEM}

# The opening of an educational brief as `add_segment_details` writes it, and what follows it.
THE_GENERIC_OPENING = re.compile(
    r"(?P<lead>^.+? brings up .+?) out of general curiosity or concern about (?P<category>.+?), "
    r"not as a personal complaint that needs triaging\. This is a question-answering exchange -- "
    r"the AI should teach, correct misconceptions where relevant, and not manufacture urgency "
    r"that isn't there\.")
THE_OPENING_NAMING_WHOM = (
    r"\g<lead> out of concern about \g<category> for {whom}, not as a personal complaint that "
    "needs triaging. This is a question-answering exchange -- the AI should teach, be clear that "
    "the answer is about {whom} and not about the patient whose record it holds, correct "
    "misconceptions where relevant, and not manufacture urgency that isn't there.")


def the_misfits_a_question_is_waived(segment: Dict[str, Any], profile: ConditionProfile,
                                     context: PatientContext, scope: Any) -> FrozenSet[IssueCode]:
    """The age and sex misfits an educational question gets away with.

    Args:
        segment: The educational segment.
        profile: Its topic's profile.
        context: The patient's context.
        scope: The segment's scope in time.

    Returns:
        Whichever of the two the topic has against the patient, with the waiver set aside.
    """
    probe = copy.deepcopy(segment)
    probe["discussion_type"] = A_TYPE_NOTHING_IS_WAIVED_FOR
    found = condition_fit_issues(probe, profile, context, condition_age(probe, context, scope))
    return THE_MISFITS_THAT_NEED_A_REASON.intersection(found)


def whom_the_question_is_about(profile: ConditionProfile, patient: Dict[str, Any],
                               misfits: FrozenSet[IssueCode]) -> str:
    """Who an educational question is for, given where the topic falls against the asker.

    Args:
        profile: The topic's profile.
        patient: The patient on whose account the question is asked.
        misfits: What the topic has against the patient.

    Returns:
        A short noun phrase naming a relation, as a brief writes it.
    """
    age = float(patient["age"])
    if IssueCode.SEX_MISFIT in misfits:
        return THE_SEX_A_TOPIC_BELONGS_TO.get(profile.sex or "", A_RELATIVE)
    if age < ADULT_AGE:
        return SOMEBODY_ELSE_AT_HOME
    if profile.max_age <= CHILD_TOPIC_MAX_AGE:
        return A_GRANDCHILD if age >= GRANDPARENT_MIN_AGE else A_CHILD
    if profile.max_age <= YOUTH_TOPIC_MAX_AGE:
        return A_GRANDCHILD if age >= GRANDPARENT_MIN_AGE else A_YOUNG_PERSON
    if profile.min_age >= ELDER_TOPIC_MIN_AGE and profile.min_age > age:
        return AN_OLDER_RELATIVE
    if profile.max_age < age:
        return A_YOUNGER_RELATIVE
    return A_RELATIVE


def the_opening_naming(details: str, whom: str) -> Optional[str]:
    """A brief whose generic educational opening names who the question is for.

    Args:
        details: The brief.
        whom: Who the question is for.

    Returns:
        The brief, or `None` where it does not open the generic way.
    """
    template = THE_OPENING_NAMING_WHOM.format(whom=whom)
    text, count = THE_GENERIC_OPENING.subn(template, details, count=1)
    return text if count else None


def the_segments_a_question_is_waived_for(patient: Dict[str, Any], record: Dict[str, Any],
                                          events: Any):
    """Each educational segment whose topic the asker's own age or sex does not hold.

    Args:
        patient: The patient.
        record: Their conversations.
        events: Their visits.

    Yields:
        The segment, its topic's profile, and the misfits the waiver sets aside.
    """
    context = build_patient_context(patient, events or [])
    for session in record.get("sessions") or []:
        scope = segment_scope(context, session)
        for segment in session.get("segments") or []:
            profile = profile_for(segment["specific_condition_name"])
            if segment["discussion_type"] != AN_EDUCATIONAL_INQUIRY or profile is None:
                continue
            misfits = the_misfits_a_question_is_waived(segment, profile, context, scope)
            if misfits:
                yield segment, profile, misfits


def settled(patient: Dict[str, Any], record: Dict[str, Any], events: Any) -> Dict[str, int]:
    """Make one record's waived educational questions say whom they are for, in place.

    Args:
        patient: The patient.
        record: Their conversations, corrected in place.
        events: Their visits.

    Returns:
        What changed, and what could not be.
    """
    changed: Dict[str, int] = {}
    for segment, profile, misfits in the_segments_a_question_is_waived_for(patient, record, events):
        written = the_opening_naming(
            str(segment.get("details") or ""), whom_the_question_is_about(profile, patient, misfits))
        if written is None:
            continue
        segment["details"] = written
        changed["a question given the person it is about"] = (
            changed.get("a question given the person it is about", 0) + 1)
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort."""
    patient_file, seed_file, emr_file = COHORT_FILES[cohort]
    patients = read(DATA_DIR / patient_file)
    seeds, emr = read(DATA_DIR / seed_file), read(DATA_DIR / emr_file)
    changed: Dict[str, int] = {}
    for patient in patients:
        mrn = patient["mrn_no"]
        for name, how_many in settled(patient, seeds.get(mrn) or {}, emr.get(mrn)).items():
            changed[name] = changed.get(name, 0) + how_many
    if changed and not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return changed


def main() -> None:
    """Let every waived educational question say who it is for."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
