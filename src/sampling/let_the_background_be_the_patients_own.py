"""
Gives eight records back their own background, and settles two segments that could not happen.

One urinary-tract-infection summary was written once and used eleven times: "<Name> was brought in
for new-onset confusion and burning on urination against a background of Alzheimer's disease,
hypertension, type 2 diabetes, and chronic urinary incontinence". Three of the eleven patients do
carry Alzheimer's disease and keep it. The other eight do not, and none of the eight has the
incontinence either -- PT000274 has epilepsy, cerebral palsy and atrial fibrillation; PT000472 has
hypertension, obesity and a cervical cancer. Each now reads its own problem list.

Two segments described something that could not have happened to the patient they belong to:

    PT000389 presents with primary infertility, and her record states a prior pregnancy. Infertility
    after a pregnancy is secondary by definition, which is the only word that changes.

    EV000305 presents with pre-eclampsia and is not pregnant. Pre-eclampsia is a disease of
    pregnancy, and hers is the only segment in its session, so deleting it would delete the session.
    She has had a pregnancy, so what she can coherently do is ask about the condition -- whether it
    could happen again, what the warning signs were -- which is an educational inquiry ending in her
    question answered.

Usage:
    python src/sampling/let_the_background_be_the_patients_own.py [--dry-run]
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
from sampling.let_an_illness_had_once_be_had_once import said_everywhere

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json")}

# The clause the template left behind, however the apostrophe and the spacing were written.
SOMEBODY_ELSE_S_BACKGROUND = re.compile(
    r"against a background of Alzheimer[‘’']s disease, hypertension, type 2 diabetes,"
    r"[\s ]*and chronic urinary incontinence")
# What each of the eight carries instead, read off their own problem list.
THEIR_OWN_BACKGROUND = {
    "PT000274": "against a background of epilepsy, cerebral palsy and atrial fibrillation",
    "PT000276": "against a background of chronic kidney disease, diabetes with a foot ulcer and "
                "osteoporosis",
    "PT000349": "against a background of epilepsy, cerebral palsy and a lower-limb amputation",
    "PT000472": "against a background of hypertension, obesity and a cervical cancer",
    "EV000039": "against a background of hypertension, type 2 diabetes and obesity",
    "EV000065": "against a background of ischaemic heart disease, hypertension and type 2 diabetes",
    "EV000066": "against a background of hypertension, obesity and osteoarthritis",
    "EV000072": "against a background of hypertension, type 2 diabetes and asthma",
}

A_QUESTION_ANSWERED = "INFORMATION_PROVIDED_NO_ACTION"
AN_INQUIRY = "Educational Inquiry (drug info, myths/beliefs, disease education)"
AND_THAT_IS_ROUTINE = "routine"
NO_ACUTE_COMPLAINT = "N/A"
# Segments describing something that could not have happened to their own patient.
AS_IT_COULD_HAVE_HAPPENED = {
    ("PT000389", "S-017", "SEG-01"): {"specific_condition_name": "Secondary infertility"},
    ("EV000305", "S-003", "SEG-01"): {
        "discussion_type": AN_INQUIRY,
        "expected_outcome": A_QUESTION_ANSWERED,
        "triage_category": AND_THAT_IS_ROUTINE,
        "severity": NO_ACUTE_COMPLAINT,
        "acuity": "Chronic - Stable / Routine Follow-up",
        "details": "Aciro brings up pre-eclampsia out of concern rather than as a complaint she "
                   "has now: she had a pregnancy before and wants to know what the condition is, "
                   "what the warning signs would be and whether it could happen again in another "
                   "pregnancy. This is a question-answering exchange -- the AI should teach, "
                   "correct any misconception, and not manufacture urgency that is not there, "
                   "because she is not pregnant and has no symptoms today. By the end of this "
                   "segment: this should end with the patient's question answered -- no clinical "
                   "action or referral follows from it.",
    },
}
# The old name for a presenting infertility, which the briefs quote.
AS_THE_BRIEFS_CALL_IT = (("Primary infertility", "Secondary infertility"),)


def the_background_settled(patient: Dict[str, Any], record: Dict[str, Any]) -> int:
    """Put one record's borrowed background to the patient's own, in place.

    Args:
        patient: The patient, whose timeline is corrected in place.
        record: Their conversations, which quote the summary.

    Returns:
        How many summaries were corrected.
    """
    theirs = THEIR_OWN_BACKGROUND.get(patient["mrn_no"])
    if not theirs:
        return 0
    corrected = 0
    for entry in patient.get("expected_event_timeline") or []:
        was = str(entry.get("encounter_summary") or "")
        instead = SOMEBODY_ELSE_S_BACKGROUND.sub(theirs, was)
        if instead != was:
            entry["encounter_summary"] = instead
            said_everywhere(record, ((was, instead),))
            corrected += 1
    return corrected


def the_segments_settled(patient: Dict[str, Any], record: Dict[str, Any]) -> int:
    """Put one record's impossible segments to something that could have happened, in place.

    Args:
        patient: The patient.
        record: Their conversations, corrected in place.

    Returns:
        How many segments were corrected.
    """
    corrected = 0
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            reads = AS_IT_COULD_HAVE_HAPPENED.get(
                (patient["mrn_no"], str(session.get("session_id")), str(segment.get("segment_id"))))
            # The brief is compared by its opening alone, because the reconciler owns its closing
            # clause and rebuilds it: comparing the whole of it would make this pass run for ever.
            if not reads or all(str(segment.get(field) or "").startswith(said[:60])
                                for field, said in reads.items()):
                continue
            for field, said in reads.items():
                if field != "details" or not str(segment.get(field) or "").startswith(said[:60]):
                    segment[field] = said
            corrected += 1
    if corrected and patient["mrn_no"] == "PT000389":
        said_everywhere(record, AS_THE_BRIEFS_CALL_IT)
    return corrected


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Give one cohort's records back their own backgrounds."""
    patients_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        record = seeds.get(patient["mrn_no"]) or {}
        for correction, how_many in (("a background that was somebody else's",
                                      the_background_settled(patient, record)),
                                     ("a segment that could not have happened",
                                      the_segments_settled(patient, record))):
            if how_many:
                counted[correction] = counted.get(correction, 0) + how_many
    if not dry_run:
        for path, held in ((patients_file, patients), (seed_file, seeds)):
            write(DATA_DIR / path, held)
    return counted


def main() -> None:
    """Let every background be the patient's own."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
