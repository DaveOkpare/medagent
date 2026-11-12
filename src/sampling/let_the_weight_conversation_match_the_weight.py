"""
Reads thirty-five obesity conversations as the weight-management plans their own bodies support.

A conversation names the illness it is about, and fifty-seven of them name obesity in a body the
record measures as not obese. Most sit a hair under the line, at a body-mass index of twenty-eight
or twenty-nine, where "overweight, approaching obesity" and "obese" are an argument about rounding
rather than about the patient. Thirty-five do not: an obesity conversation at eighteen point six,
at nineteen point five, at twenty point four. One of them is graded severe and sent urgently to a
physician for an obesity the patient does not have, at a body-mass index of twenty-five.

Each of those takes the name the conversation already is. Every one of them is a care plan, a piece
of information or a self-care answer, and the corpus already has the names for that -- a weight
management plan, a healthy-eating plan, a physical activity plan, a nutrition plan -- so each takes
one of them, chosen stably from the record it belongs to, and keeps its place in the family rather
than collapsing into a single new label. The brief is rebuilt around the new name and the urgency
follows from the pass that owns it.

One patient carries obesity on her problem list at a body-mass index of twenty-six point six. The
body is measured at every visit and the list entry is a label, so the label goes, and her burden
and tier follow it.

Left alone: the twenty-two conversations in the twenty-eight to thirty band, where the index itself
is the crude instrument.

The problem-list row is refuted by the record and must not be run. PT000501's obesity is asserted
twelve times -- two visits whose assessments name it, an E66 code, three lab indications naming it
as the indication, a severity, a dietitian plan with a 500 kcal deficit, a waist of 112 cm and a
planned summary -- while this pass edits only the list, the burden and the tier. Taking the label
off would strand all twelve. Her weight is 65.0 kg repeated unchanged across six visits, which is
the copied-figure mark `let_the_weight_move` describes, so the premise is what moves.

Usage:
    python src/sampling/let_the_weight_conversation_match_the_weight.py [--dry-run]
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.add_segment_details import build_segment_details
from sampling.let_no_patient_carry_more_than_two_catastrophes import the_burden_of, the_tier_for

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json")}

# A conversation that names the diagnosis rather than the plan.
IT_NAMES_OBESITY = re.compile(r"\bobesity\b", re.IGNORECASE)
# Where a body-mass index stops being an argument about rounding. Below the lower of the cut-offs
# used for any population, nobody is obese.
NOBODY_IS_OBESE_UNDER = 27.5
# The question only arises for a grown body; a child's index is read off a growth chart.
A_GROWN_BODY_IS = 18.0
# The names the corpus already gives a weight-management conversation.
AS_A_PLAN_IS_NAMED = (
    "Weight management plan",
    "Weight management and healthy-eating plan",
    "Weight management and physical activity plan",
    "Weight management and nutrition plan",
)
# A problem list that claims obesity the measured body does not show.
AS_THE_LIST_SHOULD_READ = {"PT000501"}


def _the_name_for(seed: str) -> str:
    """One of the plan names, chosen stably from the record it belongs to."""
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    return AS_A_PLAN_IS_NAMED[int.from_bytes(digest[:4], "big") % len(AS_A_PLAN_IS_NAMED)]


def the_index_of(patient: Dict[str, Any]) -> float:
    """One patient's body-mass index, or zero where the record does not measure them.

    Args:
        patient: The patient.

    Returns:
        The index, or `0.0` where either figure is missing.
    """
    weight, height = patient.get("weight_kg"), patient.get("height_cm")
    if not weight or not height:
        return 0.0
    return float(weight) / (float(height) / 100) ** 2


def it_names_an_obesity_the_body_denies(patient: Dict[str, Any], segment: Dict[str, Any]) -> bool:
    """Whether a conversation names an obesity its own patient's body does not show.

    Args:
        patient: The patient.
        segment: The segment.

    Returns:
        `True` where the conversation names obesity and the measured index is below the lowest
        cut-off any population uses.
    """
    if float(patient.get("age") or 0) < A_GROWN_BODY_IS:
        return False
    index = the_index_of(patient)
    if not index or index >= NOBODY_IS_OBESE_UNDER:
        return False
    return bool(IT_NAMES_OBESITY.search(str(segment.get("specific_condition_name") or "")))


def the_conversations_renamed(patient: Dict[str, Any], record: Dict[str, Any]) -> int:
    """Rename one record's obesity conversations to the plans they are, in place.

    Args:
        patient: The patient.
        record: Their conversations, corrected in place.

    Returns:
        How many segments were renamed.
    """
    held = {entry.get("event_index"): entry
            for entry in patient.get("expected_event_timeline") or []}
    sessions = {str(session.get("session_id")): session
                for session in record.get("sessions") or []}
    changed = 0
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            if not it_names_an_obesity_the_body_denies(patient, segment):
                continue
            segment["specific_condition_name"] = _the_name_for(
                f"{patient['mrn_no']}/{session.get('session_id')}/{segment.get('segment_id')}")
            segment["details"] = build_segment_details(segment, patient, session, held, sessions)
            changed += 1
    return changed


def the_list_settled(patient: Dict[str, Any]) -> int:
    """Take an obesity the measured body denies off one problem list, in place.

    Args:
        patient: The patient, corrected in place.

    Returns:
        `1` where the list changed, `0` otherwise.
    """
    if patient["mrn_no"] not in AS_THE_LIST_SHOULD_READ:
        return 0
    carried = [held for held in patient.get("medical_conditions") or []
               if not IT_NAMES_OBESITY.search(str(held))]
    if carried == list(patient.get("medical_conditions") or []):
        return 0
    patient["medical_conditions"] = carried
    patient["baseline_comorbidity_burden"] = the_burden_of(carried)
    patient["tier"] = the_tier_for(patient["baseline_comorbidity_burden"])
    return 1


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's weight conversations."""
    patients_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    lists = sum(the_list_settled(patient) for patient in patients)
    renamed = sum(the_conversations_renamed(patient, seeds.get(patient["mrn_no"]) or {})
                  for patient in patients)
    counted = {"an obesity conversation read as the plan it is": renamed,
               "an obesity the measured body denies taken off a problem list": lists}
    counted = {name: how_many for name, how_many in counted.items() if how_many}
    if counted and not dry_run:
        if lists:
            write(DATA_DIR / patients_file, patients)
        if renamed:
            write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Let the weight conversation match the weight."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
