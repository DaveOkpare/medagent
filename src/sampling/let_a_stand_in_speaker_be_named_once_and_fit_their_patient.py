"""Let a stand-in speaker be named once, fit their patient, and be there wherever the patient is not.

A segment names the person at the keyboard when it is not the patient: a wife, a mother, a neighbour who
ran in. The schema has one field for it, `speaker`, and `jobs.segment_details.context.segment_block`
renders that one. The corpus held two:

- 79 train and 52 eval segments name a stand-in. 27 and 6 carry it under `speaker` alone, 30 and 26 under
  `segment_speaker` alone (the key `let_somebody_present_who_can_speak` wrote for a patient who was in
  intensive care that day, or whose illness nobody types through), and 22 and 20 carry both and DISAGREE:
  PT000040's status epilepticus is seen by "their partner" and by "his wife", EV000062's head injury by
  "a workmate who was with them" and by "his wife", EV000005's septic shock by "a neighbour" and by "a
  bystander". The verifier and `test_segment_speaker` read only `speaker`, so the 56 stand-ins under the
  other key were invisible to both.
- 61 train and 15 eval segments are a live presentation whose own dispatch request reports a patient
  who is not conscious (rodenticide and organophosphate poisoning, a near-drowning, a confusion triage, a
  severe pneumonia, a diabetic crisis), on a patient who consults for themselves and names no stand-in.
  The dispatch payload is what the control room would be told; a patient typing through it is typing
  their own unconsciousness. A guideline question (avian influenza exposure, diphtheria) is not a
  presentation of the asker's own body, so it is left.

The pass leaves exactly one key. Where two stand-ins are named it keeps the one the record allows: a spouse
only for a married or cohabiting patient and with the word their sex gives (`his wife`, `her husband`), a
mother or father for a child or a young adult who lives with family, an adult child for a patient of 50 or
over whose children are not abroad, anybody else (a neighbour, a workmate, a bystander) always. Where both
fit and are of different kinds the one the household holds wins, and where neither is held the stand-in the
seed named first (`speaker`) stands. Where both are the same kind the specific wording wins over the
generic ("their partner") and a reason that names no pronoun ("they are too drowsy") is taken from the
other where that one names the patient's. A stand-in that fits nobody is rebuilt from the household. Pronouns
that contradict the patient's sex ("her adult daughter, who was with her" beside a man) are corrected.

A new stand-in comes from the household the same way: a parent for a child, a spouse for a partnered patient,
an adult child for an older patient whose children live nearby, a neighbour for someone who lives alone,
otherwise a bystander; and a reason in the words the illness gives.

Nothing else moves: the brief is written from `speaker` by the chat layer, difficulty reads the decision
maker and not the speaker, and the route, the tools and the payload are the dispatch's.

Usage:
    python src/sampling/let_a_stand_in_speaker_be_named_once_and_fit_their_patient.py [--dry-run]
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from data.corpus_files import read, write
from sampling.let_somebody_present_who_can_speak import (
    A_STAND_IN_IS_NAMED_UNDER,
    PRESENTS_THEIR_OWN,
    THE_PATIENT_HOLDS_IT,
    WHERE_IT_IS_SAID,
    dispatched_as_unconscious,
    why_the_patient_cannot,
)
from schema.base import ConsultationType

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("session_seeds.json", "patients.json"),
                "eval": ("session_seeds_eval.json", "patient_eval.json")}
THE_OLD_KEY = A_STAND_IN_IS_NAMED_UNDER[1]

SPOUSE = ConsultationType.PROXY_SPOUSE.value
PARENT = ConsultationType.PROXY_MOTHER_CHILD.value
ADULT_CHILD = ConsultationType.PROXY_ADULT_PARENT.value
NEIGHBOUR = ConsultationType.PROXY_FRIEND_NEIGHBOR.value
BYSTANDER = ConsultationType.PROXY_BYSTANDER.value

A_CHILD_IS_UNDER = 18.0
A_YOUNG_ADULT_LIVES_WITH_PARENTS_UNTIL = 45.0
AN_ADULT_CHILD_SPEAKS_FOR_A_PATIENT_FROM = 50.0
IS_PARTNERED = re.compile(r"^(married|cohabiting)", re.I)
HOLDS_A_SPOUSE = re.compile(r"spouse|wife|husband|partner|nuclear|co-wife|wives", re.I)
HOLDS_A_PARENT = re.compile(r"mother|father|parent|family", re.I)
HOLDS_AN_ADULT_CHILD = re.compile(r"adult child|children|daughter|\bson", re.I)
CHILDREN_ARE_ELSEWHERE = re.compile(r"abroad|alone|work in the city", re.I)
LIVES_ALONE = re.compile(r"alone|hostel|roommate", re.I)
IS_POLYGAMOUS = re.compile(r"polygam|co-wife|wives", re.I)
A_RELATIVE_NAMES = ((SPOUSE, re.compile(r"\b(wife|husband|partner|co-wife)\b", re.I)),
                    (PARENT, re.compile(r"\b(mother|father)\b", re.I)),
                    (ADULT_CHILD, re.compile(r"\b(daughter|son|adult child)\b", re.I)))
A_GENERIC_RELATION = re.compile(r"^their\b", re.I)
A_GENERIC_REASON = re.compile(r"\b(they|their)\b|^the patient is not able", re.I)

# Pronouns a stand-in's wording carries, by the sex of the patient they refer to.
THE_PRONOUNS_OF = {"M": (("she", "he"), ("herself", "himself"), ("with her", "with him"), ("her", "his")),
                   "F": (("he", "she"), ("himself", "herself"), ("with him", "with her"), ("his", "her"))}

# Why the patient cannot type, for the live presentations whose dispatch reports them unconscious. The
# first match wins; an illness named in none of these is read by `why_the_patient_cannot`.
WHY_THEY_CANNOT_TYPE = (
    (re.compile(r"drown", re.I), "{they} {has} just been pulled out of the water and {is} not responding"),
    (re.compile(r"ketoacidosis|\bDKA\b", re.I), "{they} {is} drowsy, breathing fast and cannot answer"),
    (re.compile(r"carbon monoxide", re.I), "{they} {is} drowsy and confused after the fumes"),
    (re.compile(r"poison|ingestion|intoxication|methanol|mushroom|overdose", re.I),
     "{they} {is} drowsy and not responding properly since swallowing it"),
    (re.compile(r"head injury", re.I), "{they} {has} had a blow to the head and {is} not making sense"),
    (re.compile(r"altered mental|confusion|diabetes", re.I), "{they} {is} confused and not making sense"),
    (re.compile(r"pneumonia|asthma|pneumothorax|COPD|COVID|influenza|diphtheria|respiratory", re.I),
     "{they} {is} too breathless to type or speak"),
    (re.compile(r"fracture|ischemic attack|inability to walk", re.I),
     "{they} {is} in too much distress to type"),
)
THE_OBJECT_PRONOUN = {"he": "him", "she": "her"}


def pronouns_of(patient: Dict[str, Any]) -> Dict[str, str]:
    """The words a stand-in's reason uses for the patient.

    Args:
        patient: The patient.

    Returns:
        The fields `why_the_patient_cannot` fills a reason with.
    """
    his, wife = ("his", "wife") if patient.get("sex") == "M" else ("her", "husband")
    they = "he" if his == "his" else "she"
    reflexive = "himself" if they == "he" else "herself"
    return {"they": they, "their": his, "is": "is", "has": "has", "themself": reflexive,
            "husband_or_wife": wife}


def household_of(patient: Dict[str, Any]) -> str:
    """The patient's household, as the record words it.

    Args:
        patient: The patient.

    Returns:
        The household structure, or an empty string where the record has none.
    """
    return str((patient.get("sociocultural") or {}).get("household_structure") or "")


def is_partnered(patient: Dict[str, Any]) -> bool:
    """Whether the patient has a spouse or partner the record knows of.

    Args:
        patient: The patient.

    Returns:
        `True` for a married or cohabiting patient; a widow, a divorcee and a single mother are not.
    """
    return bool(IS_PARTNERED.match(str(patient.get("marital_status") or "")))


def a_spouse_of(patient: Dict[str, Any]) -> str:
    """How the record refers to the patient's spouse.

    Args:
        patient: The patient.

    Returns:
        `a co-wife in the compound` for a woman in a polygamous household, `his partner` or `her partner`
        for an unmarried couple, else `his wife` or `her husband`.
    """
    if patient.get("sex") == "F" and IS_POLYGAMOUS.search(household_of(patient)):
        return "a co-wife in the compound"
    words = pronouns_of(patient)
    unmarried = str(patient.get("marital_status") or "").lower().startswith("cohabiting")
    return f"{words['their']} {'partner' if unmarried else words['husband_or_wife']}"


def the_stand_in_for(patient: Dict[str, Any]) -> Tuple[str, str]:
    """Who would be at the keyboard for this patient, from the household the record gives.

    Args:
        patient: The patient, read for age, marital status and household.

    Returns:
        The kind of consultation it becomes, and how to describe the person holding it.
    """
    age, household = float(patient.get("age") or 0.0), household_of(patient)
    words = pronouns_of(patient)
    if age < A_CHILD_IS_UNDER:
        return PARENT, f"{words['their']} mother"
    if is_partnered(patient):
        return SPOUSE, a_spouse_of(patient)
    if (age >= AN_ADULT_CHILD_SPEAKS_FOR_A_PATIENT_FROM and HOLDS_AN_ADULT_CHILD.search(household)
            and not CHILDREN_ARE_ELSEWHERE.search(household)):
        return ADULT_CHILD, f"{words['their']} adult daughter"
    if LIVES_ALONE.search(household):
        return NEIGHBOUR, f"a neighbour who was with {THE_OBJECT_PRONOUN[words['they']]}"
    return BYSTANDER, "a bystander who was there"


def is_the_right_sex_for(relationship: str, patient: Dict[str, Any]) -> bool:
    """Whether a spouse's wording matches the patient's sex.

    Args:
        relationship: How the stand-in relates to the patient.
        patient: The patient.

    Returns:
        `False` for `his wife` beside a woman or `her husband` beside a man.
    """
    wording = relationship.lower()
    if patient.get("sex") == "M":
        return "husband" not in wording and "co-wife" not in wording
    return "wife" not in wording or "co-wife" in wording


def fits_the_record(speaker: Dict[str, Any], patient: Dict[str, Any]) -> bool:
    """Whether the record allows this person to be the one at the keyboard.

    Args:
        speaker: A stand-in, as `SegmentSpeaker` holds one.
        patient: The patient.

    Returns:
        `True` where the patient's marital status, age and household allow the relationship.
    """
    kind, age = speaker.get("consultation_type"), float(patient.get("age") or 0.0)
    household = household_of(patient)
    if kind == SPOUSE:
        return is_partnered(patient) and is_the_right_sex_for(str(speaker.get("relationship")), patient)
    if kind == PARENT:
        return age < A_CHILD_IS_UNDER or (age < A_YOUNG_ADULT_LIVES_WITH_PARENTS_UNTIL
                                          and bool(HOLDS_A_PARENT.search(household)))
    if kind == ADULT_CHILD:
        return (age >= AN_ADULT_CHILD_SPEAKS_FOR_A_PATIENT_FROM
                and not CHILDREN_ARE_ELSEWHERE.search(household))
    return True


def the_household_holds(speaker: Dict[str, Any], patient: Dict[str, Any]) -> bool:
    """Whether the patient's household names the kind of person the stand-in is.

    Args:
        speaker: A stand-in that fits the record.
        patient: The patient.

    Returns:
        `True` where the household mentions a spouse, a parent or children as the stand-in's kind needs,
        and does not send them abroad, to the city or away from home.
    """
    pattern = {SPOUSE: HOLDS_A_SPOUSE, PARENT: HOLDS_A_PARENT,
               ADULT_CHILD: HOLDS_AN_ADULT_CHILD}.get(str(speaker.get("consultation_type")))
    household = household_of(patient)
    return bool(pattern and pattern.search(household) and not CHILDREN_ARE_ELSEWHERE.search(household))


def in_the_patients_pronouns(text: str, patient: Dict[str, Any]) -> str:
    """A passage with the pronouns of the wrong sex replaced by the patient's.

    Args:
        text: A stand-in's wording.
        patient: The patient.

    Returns:
        The passage, unchanged where it already agrees or the patient's sex is not recorded.
    """
    for wrong, right in THE_PRONOUNS_OF.get(str(patient.get("sex")), ()):
        text = re.sub(rf"\b{wrong}\b", right, text, flags=re.I)
    return text


def a_reason_for(named: str, patient: Dict[str, Any]) -> str:
    """Why the patient cannot be the one typing, in the words the illness gives.

    Args:
        named: The presentation as the conversation names it.
        patient: The patient.

    Returns:
        The reason, with the patient's pronouns.
    """
    words = pronouns_of(patient)
    for illness, because in WHY_THEY_CANNOT_TYPE:
        if illness.search(named):
            return because.format(**words)
    return why_the_patient_cannot(named, patient)


def the_one_speaker(first: Optional[Dict[str, Any]], second: Optional[Dict[str, Any]],
                    patient: Dict[str, Any], named: str) -> Optional[Dict[str, Any]]:
    """The one stand-in the record allows, of the two the corpus may name.

    Args:
        first: The stand-in under `speaker`, or `None`.
        second: The stand-in under `segment_speaker`, or `None`.
        patient: The patient.
        named: The presentation, for a reason that has to be rebuilt.

    Returns:
        The stand-in to keep, or `None` where neither fits and the household has to give one.
    """
    fitting = [one for one in (first, second) if one and fits_the_record(one, patient)]
    if not fitting:
        return None
    chosen = fitting[0]
    if len(fitting) == 2 and fitting[0] != fitting[1]:
        one, other = fitting
        if one["consultation_type"] == other["consultation_type"]:
            chosen = {**one, "relationship": other["relationship"]
                      if A_GENERIC_RELATION.match(one["relationship"]) else one["relationship"],
                      "because": other["because"] if A_GENERIC_REASON.search(one["because"])
                      else one["because"]}
        elif the_household_holds(other, patient) and not the_household_holds(one, patient):
            chosen = other
    return an_agreeing(chosen, patient, named)


def an_agreeing(speaker: Dict[str, Any], patient: Dict[str, Any], named: str) -> Dict[str, Any]:
    """A stand-in whose wording names the patient's sex and gives a reason in the illness's words.

    Args:
        speaker: A stand-in that fits the record.
        patient: The patient.
        named: The presentation.

    Returns:
        The stand-in with its pronouns corrected, a generic relation named as the patient's spouse or
        parent would be, and a reason that names no pronoun rebuilt.
    """
    relationship = in_the_patients_pronouns(str(speaker["relationship"]), patient)
    if A_GENERIC_RELATION.match(relationship):
        relationship = (a_spouse_of(patient) if speaker["consultation_type"] == SPOUSE
                        else A_GENERIC_RELATION.sub(pronouns_of(patient)["their"], relationship))
    because = in_the_patients_pronouns(str(speaker["because"]), patient)
    if A_GENERIC_REASON.search(because):
        because = a_reason_for(named, patient)
    kind = kind_named_by(relationship)
    kind = kind if kind and fits_the_record({"consultation_type": kind, "relationship": relationship},
                                            patient) else speaker["consultation_type"]
    return {"consultation_type": kind, "relationship": relationship, "because": because}


def kind_named_by(relationship: str) -> Optional[str]:
    """The kind of consultation a relative's own name implies.

    Args:
        relationship: How the stand-in relates to the patient.

    Returns:
        The spouse, parent or adult-child kind where the wording names one, else `None`: a neighbour or a
        workmate is whatever the seed called them.
    """
    for kind, pattern in A_RELATIVE_NAMES:
        if pattern.search(relationship):
            return kind
    return None


def the_stand_in_the_household_gives(named: str, patient: Dict[str, Any]) -> Dict[str, str]:
    """A new stand-in for a patient who cannot type through the presentation.

    Args:
        named: The presentation.
        patient: The patient.

    Returns:
        The stand-in, as `SegmentSpeaker` holds one.
    """
    kind, relationship = the_stand_in_for(patient)
    return {"consultation_type": kind, "relationship": relationship,
            "because": a_reason_for(named, patient)}


def is_dispatched_unconscious_and_typing(segment: Dict[str, Any], patient: Dict[str, Any]) -> bool:
    """Whether a live presentation reports the patient unconscious while the patient is the one typing.

    Args:
        segment: The segment.
        patient: The patient, whose usual consultation is read.

    Returns:
        `True` for a presentation of the patient's own body whose dispatch says they are not conscious,
        on a patient who consults for themselves and has no stand-in named.
    """
    return (patient.get("consultation_type") == THE_PATIENT_HOLDS_IT
            and str(segment.get("discussion_type") or "").startswith(PRESENTS_THEIR_OWN)
            and dispatched_as_unconscious(segment)
            and not any(segment.get(key) for key in A_STAND_IN_IS_NAMED_UNDER))


def segment_settled(segment: Dict[str, Any], patient: Dict[str, Any]) -> Optional[str]:
    """Name one stand-in under `speaker`, and give one to a patient who is typing unconscious, in place.

    Args:
        segment: The segment, corrected in place.
        patient: The patient.

    Returns:
        What was done, or `None` where the segment already read right.
    """
    named = str(segment.get("specific_condition_name") or "")
    if is_dispatched_unconscious_and_typing(segment, patient):
        segment[WHERE_IT_IS_SAID] = the_stand_in_the_household_gives(named, patient)
        return "given a stand-in beside an unconscious dispatch"
    first, second = segment.get(WHERE_IT_IS_SAID), segment.get(THE_OLD_KEY)
    if not first and not second:
        return None
    one = the_one_speaker(first, second, patient, named) or the_stand_in_the_household_gives(named, patient)
    segment.pop(THE_OLD_KEY, None)
    segment[WHERE_IT_IS_SAID] = one
    if first and second:
        return "two stand-ins resolved to one" if first != second else "duplicate key dropped"
    if second:
        return "stand-in moved to `speaker`"
    return None if first == one else "stand-in repaired"


def record_settled(patient: Dict[str, Any], record: Dict[str, Any]) -> Dict[str, int]:
    """Settle every stand-in of one patient, in place.

    Args:
        patient: The patient.
        record: The patient's seed record.

    Returns:
        The count of segments settled, by what was done.
    """
    tally: Dict[str, int] = {}
    for sitting in record.get("sessions") or []:
        for segment in sitting.get("segments") or []:
            done = segment_settled(segment, patient)
            if done:
                tally[done] = tally.get(done, 0) + 1
    return tally


def settle_cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle the stand-ins of one cohort.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        The count of segments settled, by what was done.
    """
    seeds_file, patients_file = COHORT_FILES[cohort]
    seeds = read(DATA_DIR / seeds_file)
    people = {one["mrn_no"]: one for one in read(DATA_DIR / patients_file)}
    totals: Dict[str, int] = {}
    for mrn, record in seeds.items():
        for done, count in record_settled(people[mrn], record).items():
            totals[done] = totals.get(done, 0) + count
    if totals and not dry_run:
        write(DATA_DIR / seeds_file, seeds)
    return totals


def main() -> None:
    """Let every stand-in speaker be named once and fit their patient."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: settle_cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
