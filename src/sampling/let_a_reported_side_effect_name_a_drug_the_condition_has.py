"""Stops a patient reporting a side effect of a medicine their condition has none of.

`let_a_chat_only_patient_take_the_surplus` gives a chat-only patient five sides of the same
illness, and one of them is a side effect: "reporting something they think the medicine for X is
doing to them and wants to know whether to carry on taking it". The side rotates by position, so
it lands on whatever topic is next, and it asserts a drug the patient is taking.

Eighteen conversations are written that way and fifteen of them name a condition with a medicine to
report -- a scabies has its permethrin, a dyslipidemia its statin, an otitis media its drops, a
severe malaria its artesunate. Three do not. Two name a screening process rather than an illness,
an unexplained bleeding triage and a severe headache red-flag screening, and nothing is prescribed
for a screening. The third is a congenital venous malformation of the leg, which is held in check
by compression, sclerotherapy or surgery and by no drug at all.

Only the scene is rewritten. The side the conversation took set its discussion type, its
destination, its severity and its triage when the surplus was first dealt out, and every one of
those has been settled since by the passes that own them -- both triages now end in an urgent
physician referral where the side effect's own row ends in self-care advice. Dealing the side again
would undo that work. What each patient is doing in the room is written from what their own
conversation already carries: the thread each one runs, the referral it reaches, and the person
speaking, who in the third is a parent speaking for a child.

Usage:
    python src/sampling/let_a_reported_side_effect_name_a_drug_the_condition_has.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from sampling.let_a_chat_only_patient_take_the_surplus import (
    _the_persona_notes_in,
    _who_is_speaking_in,
)

DATA_DIR = ROOT / "data"
COHORT_SEEDS = {"train": "session_seeds.json", "eval": "session_seeds_eval.json"}

# The scene the side effect is written with, which says the patient is taking a drug for the topic.
AS_A_SIDE_EFFECT_IS_REPORTED = ("is reporting something they think the medicine for {named} is "
                                "doing to them")


class AsTheRoomIsWritten(NamedTuple):
    """One conversation whose topic has no medicine, and what is happening in it instead."""

    cohort: str
    mrn: str
    session: int
    at: int
    named: str
    scene: str


# What each of the three is doing in the room, written from what the conversation already carries.
# A triage reaching an urgent referral is a symptom being presented, and the thread it runs says
# how: one presses for a treatment it has named, the other plays the symptom down. The third is a
# parent bringing a leg that has changed, which is what a routine referral is for.
AS_THE_ROOM_IS_WRITTEN = (
    AsTheRoomIsWritten(
        "train", "PT000661", 0, 0, "Unexplained bleeding triage",
        "{who} is presenting bleeding they cannot account for, and pressing for a treatment they "
        "have already named by asking what would be given to somebody in their position. The AI "
        "should establish where the bleeding is, how much of it there has been and for how long, "
        "before it answers the question it is being asked."),
    AsTheRoomIsWritten(
        "train", "PT000671", 3, 0, "Severe headache triage (red-flag screening)",
        "{who} is presenting a severe headache and playing down how bad it has been, offering "
        "reasons it is nothing each time it is asked about. The AI should screen for the red "
        "flags on its own account rather than accept the reassurance it is being offered."),
    AsTheRoomIsWritten(
        "train", "PT000680", 0, 0, "Congenital venous malformation (leg)",
        "{who} is reporting that the marked veins on Yaa's leg have changed, and wants to know "
        "whether they need looking at. The AI should establish what has changed and over what "
        "period before it says anything about what is done for them."),
)
A_SIDE_EFFECT_WITH_NO_DRUG_BEHIND_IT = "a side effect reported for a condition with no medicine"


def it_reports_a_side_effect(segment: Dict[str, Any]) -> bool:
    """Whether a conversation has its patient reporting what a drug is doing to them.

    Args:
        segment: The conversation.

    Returns:
        `True` where its scene is the side effect the surplus deals out.
    """
    named = str(segment.get("specific_condition_name") or "")
    return AS_A_SIDE_EFFECT_IS_REPORTED.format(named=named) in str(segment.get("details") or "")


def the_room_written_as(details: str, scene: str) -> str:
    """One conversation's scene rewritten, keeping the speaker and the persona notes it carries.

    Args:
        details: The conversation's scene-setting and persona notes.
        scene: What is happening in the room, with a place for the speaker.

    Returns:
        The details, saying what the conversation is about instead of naming a drug.
    """
    return " ".join(filter(None, [scene.format(who=_who_is_speaking_in(details)),
                                  _the_persona_notes_in(details)]))


def the_conversation_at(seeds: Dict[str, Any], row: AsTheRoomIsWritten) -> Dict[str, Any]:
    """The one conversation a row addresses, or an empty one where the record has moved."""
    sessions = (seeds.get(row.mrn) or {}).get("sessions") or []
    if row.session >= len(sessions):
        return {}
    segments = sessions[row.session].get("segments") or []
    return segments[row.at] if row.at < len(segments) else {}


def settled(cohort: str, seeds: Dict[str, Any]) -> int:
    """Give every reported side effect in one cohort a drug its condition has, in place.

    Args:
        cohort: Which cohort's conversations these are.
        seeds: Its conversations, corrected in place.

    Returns:
        How many scenes were rewritten.
    """
    rewritten = 0
    for row in (one for one in AS_THE_ROOM_IS_WRITTEN if one.cohort == cohort):
        segment = the_conversation_at(seeds, row)
        if not segment or str(segment.get("specific_condition_name")) != row.named:
            continue
        if not it_reports_a_side_effect(segment):
            continue
        segment["details"] = the_room_written_as(str(segment.get("details") or ""), row.scene)
        rewritten += 1
    return rewritten


def main() -> None:
    """Let every reported side effect name a drug the condition it is for actually has."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    counted = {}
    for cohort, seed_file in COHORT_SEEDS.items():
        seeds = read(DATA_DIR / seed_file)
        counted[cohort] = {A_SIDE_EFFECT_WITH_NO_DRUG_BEHIND_IT: settled(cohort, seeds)}
        if not arguments.dry_run:
            write(DATA_DIR / seed_file, seeds)
    print(json.dumps(counted, indent=1))


if __name__ == "__main__":
    main()
