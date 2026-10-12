"""
Hands an emergency to whoever is in the room, because the patient cannot type through it.

Twenty-four conversations open with a patient reporting, in their own voice, an illness that makes
speech impossible. An eighty-six-year-old writes in to say she is in status epilepticus. A
seventy-nine-year-old asks a careful question about drowning. A seventy-seven-year-old types
through a hypoglycaemic coma. Somebody in a cardiac arrest is unresponsive by definition.

The conversation is not the problem -- an emergency reaching an assistant and ending in an
ambulance is one of the most useful things in this corpus -- and neither is the illness. It is only
the voice. The corpus already knows that: ten conversations about the same illnesses are opened by
somebody who is with the patient, in words the corpus uses everywhere, and these take the same
form. Who that person is follows the patient's years: an adult child for somebody elderly, a
partner for an adult, a parent for a child, which are three of the ways the corpus already has of
holding a consultation for somebody else.

Nothing else moves. The illness, the severity, the ambulance at the end of it, the citations and
the patient's own record all stay exactly as they were, because all of them were right.

Two other conversations are reframed rather than revoiced: a man of twenty-six and a man of
seventy-two each ask after pelvic inflammatory disease out of "general curiosity", which is a
strange thing to be curious about and an ordinary thing to ask when your partner has been given
the diagnosis. So that is what they are asking.

Usage:
    python src/sampling/let_somebody_present_who_can_speak.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_link_point_at_the_right_visit import WHO_IS_SPEAKING

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json")}

# An illness that leaves the patient unable to hold a conversation at all. The word "coma" has to
# be asked for on its own, because glaucoma, melanoma, lymphoma and a haematoma all contain it and
# none of them stops anybody talking.
CANNOT_HOLD_A_CONVERSATION = re.compile(
    r"status epilepticus|near[\s-]drowning|\bdrowning\b|cardiac arrest|unresponsive|"
    r"anaphylactic shock|(?:hypoglyc(?:a)?emic|diabetic|myx(?:o)?edema|myx(?:o)?oedema)\s+coma|"
    r"\bcoma\b", re.I)
A_WORD_THAT_ENDS_IN_COMA = re.compile(
    r"glaucoma|melanoma|sarcoma|carcinoma|lymphoma|myeloma|h(?:a)?ematoma|trachoma|"
    r"granuloma|fibroma|lipoma|adenoma|neuroma", re.I)
# A conversation in which the patient is speaking about their own body now.
SPEAKS_FOR_THEMSELVES = ("New Case Presentation", "New Presentation Contextually Grounded",
                         "Question Whose Safe Answer")
# How the corpus says somebody else is typing.
ON_THEIR_BEHALF = "{name}'s {relation}, speaking on {name}'s behalf rather than {name} directly,"
ALREADY_SOMEBODY_ELSE = "speaking on"
# Who is with the patient, by their years. Each is a way the corpus already holds a consultation
# for somebody who cannot hold their own.
AN_ELDERLY_PATIENT_IS_FROM = 65.0
A_CHILD_IS_UNDER = 16.0
WHO_IS_WITH_THEM = ((A_CHILD_IS_UNDER, "parent"), (AN_ELDERLY_PATIENT_IS_FROM, "partner"),
                    (float("inf"), "adult child"))

# The conversation a man actually has about his partner's diagnosis.
A_WOMANS_DIAGNOSIS = re.compile(r"pelvic inflammatory disease", re.I)
ASKING_FOR_HIS_PARTNER = (
    "{who} is asking about {named} because his partner has been given the diagnosis and he wants "
    "to understand what it means and what she should expect. This is a question-answering "
    "exchange -- the AI should teach, be clear that it is not the patient it is being asked "
    "about, and not manufacture urgency that isn't there.")
THE_PERSONA_NOTES_OPEN = "Persona guardrails for this segment:"


def stops_them_speaking(named: str) -> bool:
    """Whether an illness leaves the patient unable to hold a conversation.

    Args:
        named: The illness as the conversation names it.

    Returns:
        Whether somebody else has to be doing the typing.
    """
    return bool(CANNOT_HOLD_A_CONVERSATION.search(named)
                and not A_WORD_THAT_ENDS_IN_COMA.search(named))


def who_is_with(age: float) -> str:
    """Who would be in the room to type for a patient of this age.

    Args:
        age: The patient's age in years.

    Returns:
        What to call them.
    """
    return next(relation for under, relation in WHO_IS_WITH_THEM if age < under)


def spoken_for_by(details: str, relation: str) -> Optional[str]:
    """One brief reopened in the voice of whoever is with the patient.

    Args:
        details: The brief as it stands.
        relation: Who is doing the typing.

    Returns:
        The brief, or `None` where somebody else was already speaking.
    """
    if ALREADY_SOMEBODY_ELSE in details:
        return None
    speaking = WHO_IS_SPEAKING.match(details.strip())
    if speaking is None:
        return None
    name = speaking.group("who")
    return (ON_THEIR_BEHALF.format(name=name, relation=relation)
            + details.strip()[len(name):])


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
    return (f"{opened} {THE_PERSONA_NOTES_OPEN}{persona}".strip() if persona else opened)


def settled(patient: Dict[str, Any], record: Dict[str, Any]) -> Dict[str, int]:
    """Give every conversation on one record a voice that could have had it, in place.

    Args:
        patient: The patient, read for their years and their sex.
        record: Their conversations, corrected in place.

    Returns:
        How many were corrected, by the correction each took.
    """
    age = float(patient.get("age") or 0.0)
    relation = who_is_with(age)
    counted = {"handed to whoever was there": 0, "asked on a partner's behalf": 0}
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            named = str(segment.get("specific_condition_name") or "")
            details = str(segment.get("details") or "")
            presents = str(segment.get("discussion_type") or "").startswith(SPEAKS_FOR_THEMSELVES)
            if presents and stops_them_speaking(named):
                if (spoken := spoken_for_by(details, relation)) is not None:
                    segment["details"] = spoken
                    counted["handed to whoever was there"] += 1
            elif A_WOMANS_DIAGNOSIS.search(named) and str(patient.get("sex")) == "M" and details:
                # Counted only where the words change, so that running this over its own output
                # reports the nothing it actually did.
                if (asked := asking_for_his_partner(details, named)) != details:
                    segment["details"] = asked
                    counted["asked on a partner's behalf"] += 1
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Give one cohort's conversations voices that could have had them."""
    patients_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        for correction, how_many in settled(patient,
                                            seeds.get(patient["mrn_no"]) or {}).items():
            counted[correction] = counted.get(correction, 0) + how_many
    if not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Let every conversation be had by somebody who could have had it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
