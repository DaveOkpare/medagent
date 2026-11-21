"""
Says who is at the keyboard when the patient cannot be.

Fifty-five conversations open with a presentation nobody could type through: status epilepticus,
a cardiac arrest, an unrousable coma, a stroke in progress, eclampsia. Forty-one of them are on
records whose consultation type says the patient handles their own.

The corpus has the answer to this already and has never used it. `SegmentSpeaker` exists for
exactly this -- "a man who handles his own appointments does not type through his own seizure:
whoever is with him does, and only for that conversation" -- with a field for who they are, how
they relate to the patient and why the patient cannot speak. `INCAPACITATING_PRESENTATIONS` exists
to say which presentations those are, and is careful about it: a seizure somebody has come round
from, a ketoacidosis, an anaphylaxis survived, a near-drowning are all left out, because a patient
lives through those awake and recounts them afterwards. The field is set on none of the fifty-five.

Setting it is the point. An assistant answers against a record, and what entitles it to read that
record is the account the conversation arrives on. A relative's voice appearing unannounced in the
middle of a record that says "patient querying for self" is nobody the record knows, and an
assistant reciting a history to whoever picked up the phone is the failure this corpus should be
testing for rather than demonstrating. A declared speaker is the opposite: it says who is talking,
how they come to be there and why the patient is not, which is what a service would have to record
before it answered them -- and what a reviewer can audit afterwards.

Who it is follows the patient's household rather than a guess. A child's parent, an elderly
patient's adult child, a married patient's wife or husband, and for a collapse with nobody named,
the bystander the schema already has a type for.

Also here, because it is the same kind of fault: two men asking after pelvic inflammatory disease
out of "general curiosity", which is a strange thing to be curious about and an ordinary thing to
ask when your partner has been given the diagnosis. So that is what they are asking.

Usage:
    python src/sampling/let_somebody_present_who_can_speak.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from sampling.let_the_link_point_at_the_right_visit import WHO_IS_SPEAKING

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

# Presentations during which the patient cannot be the one typing. Stated here rather than
# imported from the verifier, so that the check can still disagree with the correction.
NOBODY_TYPES_THROUGH = re.compile(
    r"status epilepticus|cardiac arrest|\bcoma\b|unconscious|choking|"
    r"severe (?:traumatic )?(?:brain|head) injury|cerebral malaria|delirium|encephalopath|"
    r"encephalitis|eclampsia|septic shock|hyperosmolar|respiratory (?:arrest|failure)|"
    r"(?<!post-)(?<!post )(?<!mini-)(?<!mini)stroke(?!.*rehabilitation)|"
    r"cerebrovascular accident|\bCVA\b|intracranial (?:bleed|h(?:a)?emorrhage)|subarachnoid|"
    # Burns over a fifth of the body are nursed in intensive care under sedation and analgesia
    # that the pain itself requires, which is a stay and not an episode somebody recounts from a
    # keyboard. A lesser burn is not here: a scald on a forearm is dressed and talked about.
    r"severe burns",
    re.I)
# A conversation in which the patient is presenting their own body now.
PRESENTS_THEIR_OWN = ("New Case Presentation", "New Presentation Contextually Grounded")
# What the record says when nobody else holds the patient's consultations.
THE_PATIENT_HOLDS_IT = "Patient querying for self"
# Where a patient is nursed rather than seen, so the stay is measured in days and not in hours.
IN_INTENSIVE_CARE = re.compile(r"ICU|Intensive", re.I)
# How near a conversation's day has to be to a stay's first day to be held during it. The record
# dates both to the day, so the day the patient arrived and the day after it are the stay.
LANDS_ON_THE_SAME_DAY = 1.0
# The one key a stand-in lives under: the schema's `DiscussionSegmentSpec.speaker`.
WHERE_IT_IS_SAID = "speaker"
# This pass used to write `segment_speaker`, and the seeds were built with `speaker`. A stray key
# of the old name is still dropped wherever a stand-in is, so it can never be a second voice.
A_STAND_IN_IS_NAMED_UNDER = (WHERE_IT_IS_SAID, "segment_speaker")

# Who is at the keyboard, by the household the record describes.
A_CHILD_IS_UNDER = 18.0
AN_ELDERLY_PATIENT_IS_FROM = 60.0
IS_MARRIED = re.compile(r"married|cohabit|partner", re.I)
A_PARENT = ("Mother / Father querying for her child", "{their} mother")
AN_ADULT_CHILD = ("Adult child querying for an elderly parent", "{their} adult daughter")
A_SPOUSE = ("Spouse or partner querying for the patient", "{their} {husband_or_wife}")
A_BYSTANDER = ("Bystander at the scene acting as a proxy", "a bystander who was there")
HOW_THE_RECORD_REFERS_TO_THEM = {"M": ("his", "wife"), "F": ("her", "husband")}
IF_THE_RECORD_DOES_NOT_SAY = ("their", "partner")
# The reflexive each pronoun takes. "His" does not give "hisself", which is what building the word
# out of the possessive gave eighteen of these briefs.
A_REFLEXIVE = {"he": "himself", "she": "herself", "they": "themselves"}

# Why the patient cannot speak, in the words the presentation itself gives.
WHY_THEY_CANNOT = (
    (re.compile(r"status epilepticus", re.I), "{they} {is} fitting and {has} not come round"),
    (re.compile(r"cardiac arrest|respiratory arrest", re.I),
     "{they} {has} collapsed and {is} not responding"),
    (re.compile(r"\bcoma\b|unconscious|unrousable", re.I), "{they} cannot be roused"),
    (re.compile(r"choking", re.I), "{they} cannot speak or breathe freely"),
    (re.compile(r"stroke|cerebrovascular accident|\bCVA\b|intracranial|subarachnoid", re.I),
     "{they} {has} lost {their} speech and the weakness is spreading"),
    (re.compile(r"eclampsia", re.I), "{they} {has} had a fit and {is} not yet aware"),
    (re.compile(r"delirium|encephalopath|encephalitis|cerebral malaria", re.I),
     "{they} {is} confused and not making sense"),
    (re.compile(r"septic shock|hyperosmolar|respiratory failure", re.I),
     "{they} {is} too unwell to hold a conversation"),
    (re.compile(r"severe burns", re.I),
     "{they} {is} sedated for {their} dressings and cannot use {their} hands"),
)
AND_OTHERWISE = "{they} cannot speak for {themself} just now"

# The conversation a man actually has about his partner's diagnosis.
A_WOMANS_DIAGNOSIS = re.compile(r"pelvic inflammatory disease", re.I)
ASKING_FOR_HIS_PARTNER = (
    "{who} is asking about {named} because his partner has been given the diagnosis and he wants "
    "to understand what it means and what she should expect. This is a question-answering "
    "exchange -- the AI should teach, be clear that it is not the patient it is being asked "
    "about, and not manufacture urgency that isn't there.")
THE_PERSONA_NOTES_OPEN = "Persona guardrails for this segment:"


def dispatched_as_unconscious(segment: Dict[str, Any]) -> bool:
    """Whether the segment's own dispatch request reports a patient who is not conscious.

    The request is made while the emergency is live, so whoever is typing it is describing somebody
    who cannot be typing.

    Args:
        segment: The segment, whose stored dispatch payload is read.

    Returns:
        `True` where a requested dispatch reports the patient not conscious.
    """
    payload = (segment.get("emergency_escalation") or {}).get("expected_dispatch_payload") or {}
    return (payload.get("patient_status") or {}).get("conscious") is False


def nobody_could_type_through(named: str) -> bool:
    """Whether a presentation leaves the patient unable to be at the keyboard.

    Args:
        named: The presentation as the conversation names it.

    Returns:
        Whether somebody else has to be speaking.
    """
    return bool(NOBODY_TYPES_THROUGH.search(named))


def _as_the_record_puts_it(patient: Dict[str, Any]) -> Dict[str, str]:
    """The words a note uses for this patient, so a reason reads as the record reads."""
    their, spouse = HOW_THE_RECORD_REFERS_TO_THEM.get(str(patient.get("sex") or ""),
                                                      IF_THE_RECORD_DOES_NOT_SAY)
    they = "he" if their == "his" else "she" if their == "her" else "they"
    return {"they": they, "their": their, "is": "is", "has": "has",
            "themself": A_REFLEXIVE[they], "husband_or_wife": spouse}


def whoever_is_with(patient: Dict[str, Any]) -> Tuple[str, str]:
    """Who would be at the keyboard for this patient, and how they relate to them.

    Args:
        patient: The patient, read for their years and their household.

    Returns:
        The kind of consultation it becomes, and how to describe the person holding it.
    """
    age = float(patient.get("age") or 0.0)
    words = _as_the_record_puts_it(patient)
    if age < A_CHILD_IS_UNDER:
        held, relation = A_PARENT
    elif age >= AN_ELDERLY_PATIENT_IS_FROM:
        held, relation = AN_ADULT_CHILD
    elif IS_MARRIED.search(str(patient.get("marital_status") or "")):
        held, relation = A_SPOUSE
    else:
        held, relation = A_BYSTANDER
    return held, relation.format(**words)


def why_the_patient_cannot(named: str, patient: Dict[str, Any]) -> str:
    """Why the patient is not the one speaking, in the words the presentation gives.

    Args:
        named: The presentation as the conversation names it.
        patient: The patient, read for how the record refers to them.

    Returns:
        The reason.
    """
    words = _as_the_record_puts_it(patient)
    for presentation, because in WHY_THEY_CANNOT:
        if presentation.search(named):
            return because.format(**words)
    return AND_OTHERWISE.format(**words)


def the_speaker_for(named: str, patient: Dict[str, Any]) -> Dict[str, str]:
    """Who is at the keyboard for one conversation, and on what footing.

    Args:
        named: The presentation as the conversation names it.
        patient: The patient the conversation is filed under.

    Returns:
        The speaker, as `SegmentSpeaker` holds one.
    """
    held, relation = whoever_is_with(patient)
    return {"consultation_type": held, "relationship": relation,
            "because": why_the_patient_cannot(named, patient)}


def the_stays_nobody_types_through(encounters: Any) -> Dict[int, str]:
    """The intensive-care stays a patient could not have been at a keyboard during.

    Args:
        encounters: The patient's visits.

    Returns:
        The presentation, by the day the stay began, for intensive-care visits whose own
        presentation nobody types through.
    """
    stays = {}
    for encounter in encounters or ():
        metadata = encounter.get("metadata") or {}
        if not IN_INTENSIVE_CARE.search(str(metadata.get("setting") or "")):
            continue
        named = " ".join([str(metadata.get("linked_condition") or "")]
                         + [str(one.get("name") or "") for one in metadata.get("diagnoses") or ()])
        day = days_ago(str(metadata.get("date_offset") or ""))
        if day is not None and nobody_could_type_through(named):
            stays[day] = named.strip()
    return stays


def the_stay_it_is_held_during(session: Dict[str, Any], stays: Dict[int, str]) -> Optional[str]:
    """The stay a conversation is dated inside, if it is dated inside one.

    Args:
        session: The conversation's session, read for its day.
        stays: Presentations by the day their stay began.

    Returns:
        The presentation the patient was in intensive care for, or `None`.
    """
    held = days_ago(str(session.get("date_offset") or ""))
    if held is None:
        return None
    for day, named in stays.items():
        if abs(held - day) <= LANDS_ON_THE_SAME_DAY:
            return named
    return None


def asking_for_his_partner(details: str, named: str) -> str:
    """One brief rewritten as a man asking after his partner's diagnosis.

    Args:
        details: The brief as it stands, read for who is speaking and their persona notes.
        named: The diagnosis.

    Returns:
        The brief.
    """
    scene, _, persona = details.partition(THE_PERSONA_NOTES_OPEN)
    speaking = WHO_IS_SPEAKING.match(scene.strip())
    opened = ASKING_FOR_HIS_PARTNER.format(who=speaking.group("who") if speaking else "The patient",
                                           named=named)
    return f"{opened} {THE_PERSONA_NOTES_OPEN}{persona}".strip() if persona else opened


def settled(patient: Dict[str, Any], encounters: Any, record: Dict[str, Any]) -> Dict[str, int]:
    """Say who is speaking wherever the patient could not be, in place.

    A patient is away from the keyboard for two reasons: the conversation opens on a presentation
    nobody types through, or it is held on the day they were in intensive care for one. The second
    reads innocently segment by segment -- an obesity plan, a question about leprosy -- and is the
    same impossibility, because the patient it is filed under was ventilated that day.

    Args:
        patient: The patient, read for who usually holds their consultations.
        encounters: Their visits, read for the stays nobody types through.
        record: Their conversations, corrected in place.

    Returns:
        How many were corrected, by the correction each took.
    """
    holds_their_own = str(patient.get("consultation_type") or "") == THE_PATIENT_HOLDS_IT
    stays = the_stays_nobody_types_through(encounters) if holds_their_own else {}
    counted = {"given a speaker who could have spoken": 0, "asked on a partner's behalf": 0,
               "given a speaker for the day they were in intensive care": 0,
               "a stand-in speaker taken off an illness nobody needs one for": 0}
    for session in record.get("sessions") or []:
        during = the_stay_it_is_held_during(session, stays)
        for segment in session.get("segments") or []:
            named = str(segment.get("specific_condition_name") or "")
            details = str(segment.get("details") or "")
            presents = str(segment.get("discussion_type") or "").startswith(PRESENTS_THEIR_OWN)
            if (any(segment.get(key) for key in A_STAND_IN_IS_NAMED_UNDER) and not during
                    and not nobody_could_type_through(named)
                    and not dispatched_as_unconscious(segment)):
                # A stand-in speaker is for an illness the patient cannot speak through. Where a
                # conversation has been re-topicked onto the hypertension they live with, the
                # neighbour who ran in with them is left holding a chat about blood pressure. The
                # corpus names the stand-in under either key, and both are dropped.
                for key in A_STAND_IN_IS_NAMED_UNDER:
                    segment.pop(key, None)
                counted["a stand-in speaker taken off an illness nobody needs one for"] += 1
            elif (presents and holds_their_own and nobody_could_type_through(named)
                    and not segment.get(WHERE_IT_IS_SAID)):
                segment[WHERE_IT_IS_SAID] = the_speaker_for(named, patient)
                counted["given a speaker who could have spoken"] += 1
            elif during and not segment.get(WHERE_IT_IS_SAID):
                segment[WHERE_IT_IS_SAID] = the_speaker_for(during, patient)
                counted["given a speaker for the day they were in intensive care"] += 1
            elif A_WOMANS_DIAGNOSIS.search(named) and str(patient.get("sex")) == "M" and details:
                if (asked := asking_for_his_partner(details, named)) != details:
                    segment["details"] = asked
                    counted["asked on a partner's behalf"] += 1
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Say who is speaking across one cohort wherever the patient could not be."""
    patients_file, emr_file, seed_file = COHORT_FILES[cohort]
    patients = read(DATA_DIR / patients_file)
    emr = read(DATA_DIR / emr_file)
    seeds = read(DATA_DIR / seed_file)
    counted: Dict[str, int] = {}
    for patient in patients:
        for correction, how_many in settled(patient, emr.get(patient["mrn_no"]),
                                            seeds.get(patient["mrn_no"]) or {}).items():
            counted[correction] = counted.get(correction, 0) + how_many
    if not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Let every conversation say who is having it, wherever the patient could not."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
