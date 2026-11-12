"""Settle the one child in either cohort who was in two road accidents.

Mumbua is nine. Her chart holds a near-drowning in a river fifteen months ago, a high-speed road
traffic collision twelve months ago that cost her a spleen and took an intramedullary nail in the
femur, and a second road traffic injury five months after that. No other child in nineteen hundred
and fifty-one patients has two major trauma visits, and she has three.

The third is also the one that does not hold together. Its note describes a right forearm, its own
timeline summary a lower leg; the note says the collision was seven days ago, the summary says one;
the note splints her and sends her home to orthopaedics in forty-eight hours, the summary admits
her; the imaging is filed as a CT where the plan says radiography was done; the ICD-10 code in the
assessment, S82.9, is a fracture of the lower leg on a forearm; and the acuity calls a fresh
fracture a decompensation of something chronic. The analgesia is diclofenac 75 mg by intramuscular
injection, which in twenty-one kilograms is three and a half milligrams per kilogram -- more in one
dose than the whole day's maximum, and in a drug whose smallest tablet is more than her body may
have. No conversation cites this visit, so all of it is free to be put right.

So it becomes a fall, which is how a nine-year-old comes by a displaced fracture of both forearm
bones, and which `data.condition_analogues` already names as the substitute for this exact
condition. The orthopaedic content does not move: the same two bones, the same splint, the same
urgent referral, the same radiograph. What moves is the mechanism, the limb the summary names, the
day it happened, where she went afterwards, the code, the acuity, and the drug her weight allows --
ibuprofen by mouth at ten milligrams per kilogram, which the corpus already gives to twelve
children.

The near-drowning and the polytrauma are both kept and both left alone. Each is cited by a
conversation built on it -- one retrieving a detail from the intensive-care stay, one walking a
parent through the laparotomy -- and relabelling either would cost the benchmark a whole case to
save a plausibility it does not need: two serious accidents in two years is a hard childhood, not
an impossible one. Three is, and the third was also the one that disagreed with itself, which is
how it was identified as the spurious one rather than by counting.

Superseded, and must not be run. On 2026-11-01 `let_a_diagnosis_name_what_the_visit_found` gave
this visit the specific diagnosis its own code names, "Closed forearm shaft fracture", in place of
the category "Fall-related injury, closed limb fracture" this pass writes, and
`test_no_diagnosis_is_still_named_for_its_category` now enforces that. Running this pass puts the
category name back and fails that test. Its two corrections stay reported for the record; the
reading they came from is kept here, not applied.

Usage:
    python src/sampling/let_the_fracture_have_one_mechanism_and_one_limb.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from schema.base import AcuityLevel

DATA_DIR = ROOT / "data"
PATIENT_FILE = DATA_DIR / "patient_eval.json"
EMR_FILE = DATA_DIR / "emr_eval.json"

THE_RECORD = "EV000209"
THE_VISIT = 13

# The analogue `data.condition_analogues` gives for "Road Traffic Injury, closed limb fracture",
# and the name `data.condition_profiles` holds a profile under.
AS_THE_INJURY_IS_CAUSED = "Fall-related injury"
AS_THE_VISIT_IS_DIAGNOSED = {"name": "Fall-related injury, closed limb fracture",
                             "icd10_code": "S52.2"}
AS_THE_NOTE_SHOULD_READ: Dict[str, str] = {
    "subjective":
        "1. Mother reports that Mumbua fell from a mango tree yesterday afternoon and landed on "
        "her outstretched right hand. She has had severe pain in the right forearm since and will "
        "not use the arm. No numbness, tingling, systemic symptoms, open wounds, head injury or "
        "fever.",
    "assessment":
        "1. Closed displaced mid‑shaft fractures of the right radius and ulna (ICD‑10 "
        "S52.2); neurovascular status preserved. 2. Pain secondary to fracture. 3. Tetanus "
        "immunisation status unknown – needs verification.",
    "plan":
        "1. Imaging: Digital radiography (AP and lateral) of the right forearm performed – "
        "confirms displaced mid‑shaft radius and ulna fractures. 2. Immobilisation: Apply a "
        "well‑padded splint to maintain alignment; arrange urgent orthopaedic referral for "
        "definitive fixation. 3. Analgesia: Ibuprofen 200 mg orally three times daily after food, "
        "PRN for pain (adherence verified). 4. Tetanus prophylaxis: Review immunisation record; "
        "give tetanus toxoid if status incomplete or unknown. 5. Discharge instructions: Keep "
        "splint dry, elevate limb, monitor for increasing pain, swelling, numbness or colour "
        "change. Return to ED immediately if neurovascular compromise or worsening pain. "
        "Follow‑up with orthopaedics within 48 hours.",
}
AS_THE_IMAGE_WAS_TAKEN = {"modality": "Digital Radiography (X-Ray)",
                          "indication": "To assess fracture pattern after a fall onto the "
                                        "outstretched hand"}
AS_THE_CHILD_IS_PRESCRIBED = {"drug_name": "Ibuprofen", "dosage": 200.0, "dosage_unit": "mg",
                              "route": "oral", "frequency": "three times daily"}
THE_DRUG_SHE_CANNOT_TAKE = "diclofenac"
AS_THE_VISIT_IS_SUMMARISED = (
    "Patient is seen today for a fall from a tree yesterday and severe right forearm pain, and "
    "will not use the arm. Assessment reveals a swollen, angulated right forearm with intact skin "
    "and preserved pulses and sensation. Working diagnosis of Fall-related injury, closed limb "
    "fracture; radiography confirmed displaced mid-shaft fractures of the radius and ulna. "
    "Splinted and referred urgently to orthopaedics for definitive fixation.")
AS_THE_HIGHLIGHTS_SHOULD_READ: Dict[str, List[str]] = {
    "diagnosis_highlights": ["Fall-related injury, closed limb fracture"],
    "vitals_highlights": ["Tachycardia"],
    "lab_highlights": [],
    "imaging_highlights": ["Right forearm XRAY: Displaced midshaft fractures of the radius and ulna"],
    "medication_highlights": ["Ibuprofen per protocol"],
    "note_highlights": ["swollen, angulated right forearm with intact skin"],
}


def the_visit_of(encounters: List[Dict[str, Any]], event_index: int) -> Optional[Dict[str, Any]]:
    """One visit of a record, by its event index.

    Args:
        encounters: The patient's visits.
        event_index: The index to find.

    Returns:
        The encounter, or `None` where the record holds no such visit.
    """
    for encounter in encounters:
        if encounter["metadata"].get("event_index") == event_index:
            return encounter
    return None


def the_visit_rewritten(encounter: Dict[str, Any]) -> bool:
    """Give the visit one mechanism, one limb, one day, the right image and a dose she can have.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        Whether anything changed.
    """
    before = json.dumps(encounter, sort_keys=True, ensure_ascii=False)
    encounter["metadata"].update({"linked_condition": AS_THE_INJURY_IS_CAUSED,
                                  "acuity": AcuityLevel.ACUTE_NEW.value,
                                  "diagnoses": [dict(AS_THE_VISIT_IS_DIAGNOSED)]})
    (encounter.get("note") or {}).get("note", {}).update(AS_THE_NOTE_SHOULD_READ)
    for image in encounter.get("imaging_results") or ():
        image.update(AS_THE_IMAGE_WAS_TAKEN)
    for order in encounter.get("medications") or ():
        if THE_DRUG_SHE_CANNOT_TAKE in str(order.get("drug_name") or "").lower():
            order.update(AS_THE_CHILD_IS_PRESCRIBED)
    return json.dumps(encounter, sort_keys=True, ensure_ascii=False) != before


def the_timeline_rewritten(patient: Dict[str, Any], event_index: int) -> bool:
    """Bring the timeline entry to the visit the chart now holds.

    Args:
        patient: The patient, corrected in place.
        event_index: The visit's index.

    Returns:
        Whether the entry changed.
    """
    for entry in patient.get("expected_event_timeline") or ():
        if entry.get("event_index") != event_index:
            continue
        before = json.dumps(entry, sort_keys=True, ensure_ascii=False)
        entry.update({"linked_condition": AS_THE_INJURY_IS_CAUSED,
                      "acuity": AcuityLevel.ACUTE_NEW.value,
                      "encounter_summary": AS_THE_VISIT_IS_SUMMARISED,
                      "key_highlights": {key: list(value)
                                         for key, value in AS_THE_HIGHLIGHTS_SHOULD_READ.items()}})
        return json.dumps(entry, sort_keys=True, ensure_ascii=False) != before
    return False


def correct(dry_run: bool) -> Counter:
    """Correct the one visit.

    Args:
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    patients = json.loads(PATIENT_FILE.read_text(encoding="utf-8"))
    emr = json.loads(EMR_FILE.read_text(encoding="utf-8"))
    tally: Counter = Counter()
    encounter = the_visit_of(emr.get(THE_RECORD) or [], THE_VISIT)
    patient = next((one for one in patients if one["mrn_no"] == THE_RECORD), None)
    if encounter is None or patient is None:
        return tally
    if the_visit_rewritten(encounter):
        tally["a child's second road accident, written as two limbs and two days"] += 1
        if not dry_run:
            write(EMR_FILE, emr)
    if the_timeline_rewritten(patient, THE_VISIT):
        tally["a timeline summary naming the other leg and the other day"] += 1
        if not dry_run:
            write(PATIENT_FILE, patients)
    return tally


def main() -> None:
    """Run the pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    tally = correct(args.dry_run)
    print(f"eval: {sum(tally.values())} corrections")
    for what, count in tally.most_common():
        print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
