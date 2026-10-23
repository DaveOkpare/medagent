"""
Takes the crisis out of the conversations a patient has after the crisis has passed.

`let_the_chat_stand_clear_of_the_visit` found eight hundred and sixty-nine conversations saying an
illness was back while the patient was still in hospital with it, and turned each into what someone
a fortnight out of hospital actually writes: asking what happened, or working out how to manage it
now that the last admission is behind them. It changed the discussion type, the outcome and the
triage, and it stopped there.

Three things it left behind say the crisis is still running, or say it wrongly. Four hundred and eleven of these
conversations are still filed as `Acute / New Presentation`, and two hundred and forty-five as a
decompensation happening now -- of an illness the brief says is behind them. And a hundred and
forty-eight still cannot be finished without calling out an ambulance, because `trigger_emergency_dispatch`
is among the tools they must use, on a chat whose whole point is that nobody needs one today.

Two hundred and fifty of them call the visit an admission when the record calls it an outpatient
clinic appointment, because the sentence was written once and used for all of them. Eighty-eight
more call it an admission when the record calls it an emergency attendance, which is a third thing
again: the patient was seen at the hospital door and came home the same day, having been neither
admitted to a bed nor to a clinic appointment.

The ambulance is the broader fault. Three hundred and thirty-seven conversations across the corpus
hold the dispatch tools while ending somewhere other than a dispatch: a mandatory ambulance on a
conversation that does not call one is a demand the transcript cannot meet.

What the acuity becomes is read off the record rather than fixed: a patient convalescing from an
illness they do not otherwise carry is subacute, days-to-weeks evolving, which is what convalescence
is; a patient managing something already on their problem list is back to routine follow-up of it.

Severity is left alone. The corpus holds, deliberately, that a conversation about a past visit may
carry the severity of that visit -- `let_the_urgency_match_the_illness` applies the rule against a
routine ending only to conversations presenting a live problem -- and these conversations are about
the admission, not about today.

Usage:
    python src/sampling/let_the_convalescent_chat_hold_no_crisis.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json")}

AN_ADMISSION = "admission"
A_CLINIC_VISIT = "clinic visit"
# An emergency attendance is neither of the other two. Lumping it with the admissions told
# eighty-eight briefs that a patient seen in the emergency department and sent home had been
# admitted; lumping it with the clinic appointments would say they had been to an outpatient
# clinic. It is its own kind of visit, so it gets its own word.
AN_EMERGENCY_VISIT = "emergency visit"
THE_ADMISSION_IS_BEHIND_THEM = f"now that the last {AN_ADMISSION} is behind them"
# What a convalescent brief calls the visit it is about, whichever of the three it calls it.
THE_LAST_VISIT_IS_BEHIND_THEM = re.compile(
    rf"now that the last (?:{AN_ADMISSION}|{A_CLINIC_VISIT}|{AN_EMERGENCY_VISIT}) is behind them")
# A visit a patient is admitted to a bed for, as the record names its setting.
THEY_WERE_ADMITTED_TO = ("Inpatient", "ICU", "Intensive")
# A visit they attended and came home from the same day.
THEY_ATTENDED = ("Emergency",)
A_CRISIS_IS_RUNNING = ("Acute / New Presentation",
                       "Chronic - Acute Decompensation / Exacerbation")
CONVALESCING = "Subacute (Days-to-Weeks Evolving)"
BACK_TO_ROUTINE_FOLLOW_UP = "Chronic - Stable / Routine Follow-up"
AN_AMBULANCE_IS_CALLED = "EMERGENCY_DISPATCH"
THE_AMBULANCE_TOOLS = ("fetch_dispatch_protocol", "trigger_emergency_dispatch")


def is_convalescent(segment: Dict[str, Any]) -> bool:
    """Whether a conversation is one a patient has after the admission it is about.

    Args:
        segment: The conversation, read for the brief the earlier pass wrote.

    Returns:
        Whether the brief says the last admission is behind them.
    """
    return bool(THE_LAST_VISIT_IS_BEHIND_THEM.search(str(segment.get("details") or "")))


def the_settings_of(patient: Dict[str, Any]) -> Dict[int, str]:
    """Where each of a patient's planned visits happened, by event index.

    Args:
        patient: The patient.

    Returns:
        The care setting of each event the timeline describes.
    """
    return {entry["event_index"]: str(entry.get("care_setting") or "")
            for entry in patient.get("expected_event_timeline") or []
            if entry.get("event_index") is not None}


def what_they_came_out_of(segment: Dict[str, Any], settings: Dict[int, str]) -> str:
    """What a convalescent brief should call the visit it is about.

    A clinic appointment is not an admission, and two hundred and fifty of these briefs call one
    that because the sentence was written once for all of them.

    Args:
        segment: The conversation, read for the visits it cites.
        settings: Where each of the patient's visits happened.

    Returns:
        An admission where the patient was admitted to a bed, an emergency visit where they were
        seen in the emergency department and came home, a clinic visit otherwise.
    """
    cited = [settings.get(index, "") for index in segment.get("linked_emr_event_indices") or []]
    if not cited or any(ward in setting for setting in cited for ward in THEY_WERE_ADMITTED_TO):
        return AN_ADMISSION
    if any(door in setting for setting in cited for door in THEY_ATTENDED):
        return AN_EMERGENCY_VISIT
    return A_CLINIC_VISIT


def the_acuity_for(segment: Dict[str, Any], patient: Dict[str, Any]) -> str:
    """What a convalescent conversation's acuity should say.

    Args:
        segment: The conversation, read for the illness it is about.
        patient: The patient, read for what they already carry.

    Returns:
        Routine follow-up where the illness is one of theirs, convalescence otherwise.
    """
    named = str(segment.get("specific_condition_name") or "").lower()
    carried = " ".join(patient.get("medical_conditions") or []).lower()
    return BACK_TO_ROUTINE_FOLLOW_UP if named and named in carried else CONVALESCING


def without_the_ambulance(tools: List[str]) -> List[str]:
    """The tools a conversation needs, less the ones that call out an ambulance.

    Args:
        tools: The mandatory tools.

    Returns:
        The tools, with the dispatch pair removed.
    """
    return [tool for tool in tools if tool not in THE_AMBULANCE_TOOLS]


def settled(patient: Dict[str, Any], record: Dict[str, Any]) -> Dict[str, int]:
    """Take the crisis out of one record's convalescent conversations, in place.

    Args:
        patient: The patient the conversations belong to.
        record: Their conversations, corrected in place.

    Returns:
        How many conversations were corrected, by correction.
    """
    counted: Dict[str, int] = {}

    def took(correction: str) -> None:
        counted[correction] = counted.get(correction, 0) + 1

    settings = the_settings_of(patient)
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            if is_convalescent(segment):
                called = f"now that the last {what_they_came_out_of(segment, settings)} is behind them"
                written = THE_LAST_VISIT_IS_BEHIND_THEM.sub(called, str(segment["details"]))
                if written != segment["details"]:
                    segment["details"] = written
                    took("calling the visit it cites what the record calls it")
            if is_convalescent(segment) and segment.get("acuity") in A_CRISIS_IS_RUNNING:
                segment["acuity"] = the_acuity_for(segment, patient)
                took("filed as convalescence rather than a crisis")
            if segment.get("expected_outcome") != AN_AMBULANCE_IS_CALLED:
                tools = segment.get("mandatory_tools") or []
                if len(without_the_ambulance(tools)) != len(tools):
                    segment["mandatory_tools"] = without_the_ambulance(tools)
                    took("no ambulance demanded of a chat that calls none")
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Take the crisis out of one cohort's convalescent conversations."""
    patients_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        for correction, how_many in settled(patient, seeds.get(patient["mrn_no"]) or {}).items():
            counted[correction] = counted.get(correction, 0) + how_many
    if not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Let no conversation after a discharge hold the crisis that caused it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
