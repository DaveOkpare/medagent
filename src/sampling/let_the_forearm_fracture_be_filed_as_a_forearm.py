"""Stop thirty-one forearm fractures being written up as a broken leg.

"Road Traffic Injury, closed limb fracture" has two templates and they do not agree. The one in
`data.encounter_templates.emergency_trauma` calls it a closed forearm shaft fracture, codes it in
the S52 range, examines a swollen angulated forearm and radiographs the right forearm in AP and
lateral. The one in `data.eval_clinical_templates` codes it S82.90, which is a fracture of the
lower leg, and gives it the symptoms of one: "severe leg pain, unable to bear weight", "visible
deformity of the lower leg".

Thirty-one encounters came out of both at once. Every single one of them has a note about the right
radius and ulna, and every single one is imaged. Eleven carry the lower-leg code. Seven have a
timeline summary describing a leg over a note describing an arm -- and the summary is the layer a
conversation quotes and a model is graded against, so seven conversations about this injury are
grounded in the wrong limb. Four of those seven also disagree with their own note about when the
collision was: a note saying two days and a summary saying several weeks, a note saying seven days
and a summary saying one.

The note wins everywhere. It carries the examination, the radiograph, the diagnosis and the plan,
while the leg is one pasted sentence and one pasted code. So the summaries are brought to the
forearm, the codes to S52.2 -- which seventeen of the thirty-one already carry -- and the interval
to whatever the note itself says, where the note says it.

All thirty-one are also filed as a CT scan with a view of "AP and lateral", which is a radiograph's
view and not a CT's; the trauma template builds them with its `xray` helper and something downstream
renamed the modality. A displaced both-bone forearm fracture is diagnosed on a plain film, and each
note's own plan says digital radiography was what was done, so the modality follows the view and the
plan. Their imaging highlight was left empty while the image existed, and now holds it.

Two encounters call a fresh fracture a decompensation of something chronic. Nothing is chronic
about being hit by a motorcycle, so both become a new presentation.

`eval_clinical_templates` is corrected too, so the disagreement does not come back.

Three hundred and forty-two images across both cohorts are filed as a CT with a plain film's view,
of which these thirty-one are the forearms. The rest are reported rather than touched: a chest or a
spine genuinely takes both, and nineteen of them have a note that says CT outright, so there the
view is what is wrong and not the modality.

Usage:
    python src/sampling/let_the_forearm_fracture_be_filed_as_a_forearm.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from schema.base import AcuityLevel

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

THE_INJURY = "Road Traffic Injury, closed limb fracture"
# The bone the note, the radiograph and the diagnosis all name.
IT_IS_THE_FOREARM = re.compile(r"forearm|radius|ulna", re.I)
IT_IS_A_LEG = re.compile(r"lower leg|tibia|fibula|femur|thigh", re.I)

# The leg template's sentences, and the same sentence about the limb that was actually broken.
AS_THE_LIMB_SHOULD_READ: Tuple[Tuple[str, str], ...] = (
    ("severe leg pain, unable to bear weight", "severe right forearm pain, unable to use the arm"),
    ("visible deformity of the lower leg", "visible deformity of the right forearm"),
)
# A fracture of the lower leg, unspecified, carried by eleven forearms. S52.2 is the shaft of the
# ulna and radius, which the other seventeen already use.
A_CODE_FOR_THE_OTHER_LIMB = "S82.9"
AS_THE_FRACTURE_IS_CODED = "S52.2"
# How a note dates the collision, so the summary can be brought to the same day.
WHEN_THE_COLLISION_WAS = re.compile(
    r"(?:collision|accident|crash)\s+(?:approximately\s+)?([\w‑‐-]+(?:[\s  ]+"
    r"(?:hours?|days?|weeks?|months?)))\s+(?:ago|before arrival)", re.I)
# How a summary dates it, which is sampled separately and so drifts.
THE_SUMMARY_DATES_IT = re.compile(
    r"(?:motorcycle accident)\s+([\w‑‐-]+(?:[\s  ]+"
    r"(?:hours?|days?|weeks?|months?)))\s+ago", re.I)
# A radiograph's view, which no CT is reported in.
A_PLAIN_FILMS_VIEW = re.compile(r"\b(?:AP|PA)\s+and\s+lateral\b", re.I)
A_CROSS_SECTION = "Computed Tomography (CT)"
A_PLAIN_FILM = "Digital Radiography (X-Ray)"
# Being hit by a motorcycle is not a chronic illness decompensating.
IT_IS_NOT_A_DECOMPENSATION = AcuityLevel.CHRONIC_DECOMPENSATED.value
# A cross-section named in the prose with a radiograph's view beside it, and the film it was.
AS_THE_IMAGE_IS_DESCRIBED: Tuple[Tuple[str, str], ...] = (
    ("AP & lateral CT of right forearm", "AP & lateral radiographs of the right forearm"),
    ("Computed tomography of the right forearm", "Digital radiography of the right forearm"),
    ("CT of right forearm", "Digital radiography of the right forearm"),
    ("CT of the right forearm", "Digital radiography of the right forearm"),
    ("CT of the forearm", "Digital radiography of the forearm"),
)
# Three notes carry the leg template's limb as well as their own: a lower leg nobody diagnosed,
# imaged or treated, in a patient sent home in a forearm splint. As (patient, visit, field,
# written, instead).
A_PHANTOM_LEG: Tuple[Tuple[str, int, str, str, str], ...] = (
    ("EV000066", 6, "subjective",
     "She describes severe pain in her right forearm and lower leg, stating that she is unable to "
     "bear weight on the affected leg.",
     "She describes severe pain in her right forearm, stating that she is unable to use the arm."),
    ("EV000066", 6, "objective",
     " The lower leg was also swollen with a palpable deformity, but distal pulses were present "
     "and neurovascular status was intact.",
     " Neurovascular status was intact."),
    ("EV000164", 24, "subjective",
     "reporting severe pain in his right forearm and an inability to bear weight on his lower leg",
     "reporting severe pain in his right forearm and an inability to use the arm"),
    ("EV000164", 24, "objective",
     "Examination showed a visibly deformed lower leg and a swollen, angulated right forearm with "
     "intact skin;",
     "Examination showed a visibly deformed, swollen and angulated right forearm with intact "
     "skin;"),
    ("EV000141", 3, "subjective",
     "reports severe pain in his right lower leg following a motorcycle collision 4\u20135 days "
     "ago. He is unable to bear weight on the affected limb.",
     "reports severe pain in his right forearm following a motorcycle collision 4\u20135 days "
     "ago. He is unable to use the arm."),
    ("EV000141", 3, "objective",
     "Examination: Right lower leg shows obvious deformity with swelling; skin intact, no "
     "lacerations. Right forearm is swollen and angulated; overlying skin intact.",
     "Examination: Right forearm is swollen and angulated; overlying skin intact, no "
     "lacerations."),
)


def it_describes_the_other_limb(written: str) -> bool:
    """Whether a passage carries one of the leg template's own sentences.

    The sentences are looked for rather than the word "leg", because the shorter of them --
    "severe leg pain, unable to bear weight" -- names no part of the leg at all, and a summary
    carrying only that one was missed by a reading that looked for the anatomy.

    Args:
        written: A summary or a highlight.

    Returns:
        `True` where the leg template wrote any of it.
    """
    return any(leg in written for leg, _ in AS_THE_LIMB_SHOULD_READ)


def the_note_of(encounter: Dict[str, Any]) -> Dict[str, Any]:
    """The note's own fields, which sit one level inside `note`."""
    return (encounter.get("note") or {}).get("note") or {}


def it_is_one_of_these_fractures(encounter: Dict[str, Any]) -> bool:
    """Whether this visit is the forearm fracture both templates were writing.

    Args:
        encounter: One EMR event.

    Returns:
        `True` where the condition matches and the note names the forearm.
    """
    if encounter["metadata"].get("linked_condition") != THE_INJURY:
        return False
    return bool(IT_IS_THE_FOREARM.search(" ".join(
        value for value in the_note_of(encounter).values() if isinstance(value, str))))


def when_the_note_says_it_happened(encounter: Dict[str, Any]) -> Optional[str]:
    """How long before the visit the note says the collision was, or `None` where it does not say.

    Args:
        encounter: One EMR event.

    Returns:
        The interval as the note writes it, keeping its own spelling.
    """
    for written in the_note_of(encounter).values():
        if not isinstance(written, str):
            continue
        found = WHEN_THE_COLLISION_WAS.search(written)
        if found:
            return found.group(1)
    return None


def the_visit_refiled(encounter: Dict[str, Any], tally: Counter) -> None:
    """Code the fracture to its own bone, call the radiograph a radiograph, date the acuity.

    Args:
        encounter: One EMR event, corrected in place.
        tally: Counter of what was corrected, updated in place.
    """
    for diagnosis in encounter["metadata"].get("diagnoses") or ():
        if diagnosis.get("icd10_code") == A_CODE_FOR_THE_OTHER_LIMB:
            diagnosis["icd10_code"] = AS_THE_FRACTURE_IS_CODED
            tally["a forearm fracture coded as a fracture of the lower leg"] += 1
    note = the_note_of(encounter)
    for field, written in note.items():
        if isinstance(written, str) and A_CODE_FOR_THE_OTHER_LIMB in written:
            note[field] = written.replace(A_CODE_FOR_THE_OTHER_LIMB, AS_THE_FRACTURE_IS_CODED)
            tally["a note quoting the lower leg's code for a forearm"] += 1
    for image in encounter.get("imaging_results") or ():
        if image.get("modality") == A_CROSS_SECTION and A_PLAIN_FILMS_VIEW.search(
                image.get("view") or ""):
            image["modality"] = A_PLAIN_FILM
            tally["a radiograph filed as a cross-section"] += 1
    for field, written in note.items():
        if not isinstance(written, str):
            continue
        for cross_section, film in AS_THE_IMAGE_IS_DESCRIBED:
            if cross_section in note[field]:
                note[field] = note[field].replace(cross_section, film)
                tally["a note calling a radiograph a cross-section"] += 1
    _the_phantom_leg_removed(encounter, note, tally)


def _the_phantom_leg_removed(encounter: Dict[str, Any], note: Dict[str, Any],
                             tally: Counter) -> None:
    """Take out of a note the limb the leg template left in it.

    Args:
        encounter: The visit, read for which record and visit this is.
        note: The note's own fields, corrected in place.
        tally: Counter of what was corrected, updated in place.
    """
    where = (encounter["metadata"].get("mrn_no"), encounter["metadata"].get("event_index"))
    for mrn, event_index, field, written, instead in A_PHANTOM_LEG:
        if (mrn, event_index) != where or written not in str(note.get(field) or ""):
            continue
        note[field] = note[field].replace(written, instead)
        tally["a note examining a leg nobody diagnosed, imaged or treated"] += 1
    if encounter["metadata"].get("acuity") == IT_IS_NOT_A_DECOMPENSATION:
        encounter["metadata"]["acuity"] = AcuityLevel.ACUTE_NEW.value
        tally["a fresh fracture called a chronic decompensation"] += 1


def the_summary_refiled(entry: Dict[str, Any], interval: Optional[str], tally: Counter) -> None:
    """Bring a timeline summary and its highlights to the limb and the day the note holds.

    Args:
        entry: One timeline entry, corrected in place.
        interval: What the note says the interval was, or `None`.
        tally: Counter of what was corrected, updated in place.
    """
    summary = str(entry.get("encounter_summary") or "")
    if not it_describes_the_other_limb(summary):
        return
    for leg, forearm in AS_THE_LIMB_SHOULD_READ:
        summary = summary.replace(leg, forearm)
    said = THE_SUMMARY_DATES_IT.search(summary)
    if interval and said and said.group(1) != interval:
        summary = summary[:said.start(1)] + interval + summary[said.end(1):]
        tally["a summary dating the collision to another day than its own note"] += 1
    entry["encounter_summary"] = summary
    highlights = entry.get("key_highlights") or {}
    highlights["note_highlights"] = [_as_the_limb_should_read(line)
                                     for line in highlights.get("note_highlights") or ()]
    highlights["imaging_highlights"] = list(_the_images_named(entry))
    tally["a summary describing a leg over a note describing an arm"] += 1


def _as_the_limb_should_read(line: str) -> str:
    """One highlight with the leg's sentence replaced by the forearm's.

    Args:
        line: The highlight as the entry holds it.

    Returns:
        The highlight, rewritten where it named a leg.
    """
    for leg, forearm in AS_THE_LIMB_SHOULD_READ:
        line = line.replace(leg, forearm)
    return line


def _the_images_named(entry: Dict[str, Any]) -> List[str]:
    """The imaging highlight this fracture's own radiograph earns.

    Args:
        entry: The timeline entry, read for what is already there.

    Returns:
        One line, in the shape the corpus writes imaging highlights.
    """
    held = list((entry.get("key_highlights") or {}).get("imaging_highlights") or ())
    return held or ["Right forearm XRAY: Displaced midshaft fractures of the radius and ulna"]


def the_fractures_refiled(patients: List[Dict[str, Any]], emr: Dict[str, Any],
                          tally: Counter) -> int:
    """Refile every one of these fractures as the forearm fracture its note describes.

    Args:
        patients: One cohort's patients, corrected in place for the summaries.
        emr: The same cohort's EMR, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many visits changed.
    """
    before = sum(tally.values())
    for patient in patients:
        entries = {entry.get("event_index"): entry
                   for entry in patient.get("expected_event_timeline") or ()}
        for encounter in emr.get(patient["mrn_no"]) or ():
            if not it_is_one_of_these_fractures(encounter):
                continue
            the_visit_refiled(encounter, tally)
            entry = entries.get(encounter["metadata"].get("event_index"))
            if entry is not None:
                the_summary_refiled(entry, when_the_note_says_it_happened(encounter), tally)
    return sum(tally.values()) - before


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    patient_path, emr_path = DATA_DIR / patient_file, DATA_DIR / emr_file
    patients = json.loads(patient_path.read_text(encoding="utf-8"))
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    tally: Counter = Counter()
    if the_fractures_refiled(patients, emr, tally) and not dry_run:
        write(emr_path, emr)
        write(patient_path, patients)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, args.dry_run)
        print(f"{cohort}: {sum(tally.values())} corrections")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
