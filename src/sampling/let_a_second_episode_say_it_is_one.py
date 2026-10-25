"""
Makes a second episode of an illness read as a second episode.

The corpus records a handful of illnesses twice in one patient without ever saying so, and it
records six strokes twice in the same artery with the same radiograph. Both read as the record
having forgotten the first one.

**Illnesses that happen once.** A typhoid, a cholera, a tuberculosis or a herpes encephalitis that
appears twice in a record is not impossible -- typhoid immunity is partial, cholera comes back with
the next outbreak, tuberculosis relapses in about one patient in twelve, and herpes encephalitis
relapses in about one in twenty -- but the second visit has to say that is what it is, because a
second untreated first episode is not a thing. Thirty-three of the forty-three the corpus holds
already say it: "Recurrent cholera with severe dehydration", "Stump appendicitis after previous
appendicectomy", "Compared with the episode six months ago". Seven did not, and now do.

**Strokes in the same artery.** Six patients have a second stroke between four and thirteen months
after the first, and in every one of them the second event is in the same vascular territory as
the first, carrying the same sentence of computed tomography -- "Extensive left MCA territory
infarct with mass effect and 4 mm midline shift" on both. A recurrence happens in a different
vessel, which is why the second event is now named and imaged as one: a posterior cerebral
territory infarct where the first was a large middle cerebral one, a lacunar infarct of the
internal capsule where the deficit the note records is moderate and the patient is fully conscious,
and the other thalamus where the first was a basal ganglia haemorrhage. Each stays on the side the
note's own neurological examination describes, so no deficit is rewritten.

Three of those six also label the *first* of the two "Recurrent large-territory ischaemic stroke",
which puts the recurrence before the thing it recurs from. The word moves to the second one.

Usage:
    python src/sampling/let_a_second_episode_say_it_is_one.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.integrity_rules import repeated_one_off_events

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": "emr.json", "eval": "emr_eval.json"}


# What each unnamed second episode is, read by hand from the visit and the one before it. The
# diagnosis is renamed, and a sentence is added to the assessment saying what makes it a second
# episode, because that is the part a reader needs and the record did not have.
AS_A_SECOND_EPISODE_READS: Dict[Tuple[str, int], Tuple[str, str, str]] = {
    ("PT000043", 13): (
        "Complicated enteric fever with suspected perforation",
        "Typhoid fever, reinfection, complicated by suspected perforation",
        " This is a second infection, not a relapse of the episode fourteen months ago, which was "
        "treated to cure: natural typhoid immunity is partial and short, and the household still "
        "draws its water from the same source."),
    ("PT000136", 24): (
        "Cholera with some dehydration",
        "Cholera, reinfection in a further outbreak wave, with some dehydration",
        " This is her third infection in fourteen months. Cholera immunity after infection lasts "
        "only months, and the camp has had three waves in that time."),
    ("PT000280", 12): (
        "Complicated enteric fever with suspected perforation",
        "Typhoid fever, reinfection, complicated by suspected perforation",
        " This is a second infection rather than a relapse of the earlier episode, which "
        "completed its treatment; the water supply has not changed."),
    ("PT000500", 7): (
        "Acute viral (suspected herpes simplex) encephalitis",
        "Herpes simplex encephalitis, relapse",
        " This is a relapse of the episode treated earlier rather than a new infection: relapse "
        "follows about one in twenty treated herpes encephalitides, usually within three months, "
        "and the aciclovir course is extended accordingly."),
    ("EV000090", 8): (
        "Pulmonary tuberculosis, drug-susceptible, ongoing treatment",
        "Pulmonary tuberculosis, relapse after previous treatment",
        " This is a relapse after the course completed over a year ago, not a continuation of it, "
        "so drug-susceptibility testing is repeated before the retreatment regimen is settled."),
    ("EV000110", 16): (
        "Complicated enteric fever with suspected perforation",
        "Typhoid fever, reinfection, complicated by suspected perforation",
        " This is a second infection, the first having been treated to cure over two years ago."),
}
# One visit whose hepatitis B is chronic and was filed under the acute condition.
AS_THE_CONDITION_SHOULD_BE_LINKED = {("PT000298", 12): "Chronic Hepatitis B"}

# The strokes recorded twice in one artery. Each later event takes a vessel of its own, chosen to
# match the deficit its own note records and to stay on the side that note describes.
AS_A_RECURRENCE_READS: Dict[Tuple[str, int], Tuple[str, str, str]] = {
    ("PT000118", 28): (
        "Recurrent intracerebral haemorrhage, left thalamus",
        "2.6 cm hyperdense haematoma in the left thalamus with intraventricular extension and no "
        "midline shift",
        "Acute left thalamic haemorrhage, a second hypertensive bleed in a different site"),
    ("PT000159", 6): (
        "Recurrent large-territory ischaemic stroke, left posterior cerebral artery territory",
        "Extensive left posterior cerebral artery territory infarct involving the occipital lobe "
        "and thalamus, with mass effect and 3 mm midline shift",
        "Acute left posterior cerebral artery territory infarction, recurrent stroke in a "
        "different vessel"),
    ("PT000205", 11): (
        "Recurrent ischaemic stroke, left internal capsule lacunar infarct",
        "Small (13 mm) hypodensity in the left internal capsule with no mass effect and no "
        "haemorrhage",
        "Acute left internal capsule lacunar infarct, recurrent stroke in a different vessel"),
    ("PT000250", 23): (
        "Recurrent ischaemic stroke, left internal capsule lacunar infarct",
        "Small (11 mm) hypodensity in the left internal capsule with no mass effect and no "
        "haemorrhage",
        "Acute left internal capsule lacunar infarct, recurrent stroke in a different vessel"),
    ("PT000281", 13): (
        "Recurrent large-territory ischaemic stroke, left posterior cerebral artery territory",
        "Extensive left posterior cerebral artery territory infarct involving the occipital lobe "
        "and thalamus, with mass effect and 3 mm midline shift",
        "Acute left posterior cerebral artery territory infarction, recurrent stroke in a "
        "different vessel"),
    ("PT000281", 19): (
        "Recurrent ischaemic stroke, left internal capsule lacunar infarct",
        "Small (14 mm) hypodensity in the left internal capsule with no mass effect and no "
        "haemorrhage",
        "Acute left internal capsule lacunar infarct, a third stroke in a third vessel"),
    ("PT000267", 3): (
        "Recurrent ischaemic stroke, left internal capsule lacunar infarct",
        "Small (12 mm) hypodensity in the left internal capsule with no mass effect and no "
        "haemorrhage",
        "Acute left internal capsule lacunar infarct, recurrent stroke in a different vessel"),
}
# The first of two strokes, which three records call the recurrence.
AS_THE_FIRST_OF_TWO_READS: Dict[Tuple[str, int], Tuple[str, str]] = {
    ("PT000159", 3): ("Recurrent large-territory ischaemic stroke with cerebral oedema",
                      "Large-territory ischaemic stroke with cerebral oedema"),
    ("PT000205", 6): ("Recurrent large-territory ischaemic stroke with cerebral oedema",
                      "Large-territory ischaemic stroke with cerebral oedema"),
    ("PT000281", 8): ("Recurrent large-territory ischaemic stroke with cerebral oedema",
                      "Large-territory ischaemic stroke with cerebral oedema"),
}


def the_diagnosis_renamed(encounter: Dict[str, Any], was: str, instead: str) -> int:
    """Rename one visit's diagnosis, and its linked condition where it carries the same name.

    Args:
        encounter: The visit, corrected in place.
        was: The name it carries.
        instead: The name it should carry.

    Returns:
        1 if anything changed, 0 otherwise.
    """
    changed = 0
    for diagnosis in encounter["metadata"].get("diagnoses") or []:
        if diagnosis.get("name") == was:
            diagnosis["name"] = instead
            changed = 1
    if encounter["metadata"].get("linked_condition") == was:
        encounter["metadata"]["linked_condition"] = instead
        changed = 1
    return changed


def the_assessment_extended(encounter: Dict[str, Any], said: str) -> int:
    """Add the sentence that says why this is a second episode, in place.

    Args:
        encounter: The visit, corrected in place.
        said: The sentence.

    Returns:
        1 if it was added, 0 if it already stood.
    """
    note = (encounter.get("note") or {}).get("note") or {}
    field = next((name for name in ("assessment", "reason") if note.get(name)), None)
    if field is None or said.strip() in str(note[field]):
        return 0
    note[field] = str(note[field]).rstrip() + said
    return 1


def the_film_renamed(encounter: Dict[str, Any], described: str, impression: str) -> int:
    """Put one visit's head film onto the vessel the recurrence is in, in place.

    Args:
        encounter: The visit, corrected in place.
        described: What the film shows.
        impression: What it means.

    Returns:
        How many films changed.
    """
    changed = 0
    for film in encounter.get("imaging_results") or []:
        if str(film.get("anatomical_site")) != "Head" or film.get("description") == described:
            continue
        film["description"] = described
        film["clinical_impression"] = impression
        changed += 1
    return changed


A_CEREBROVASCULAR_EVENT = re.compile(
    r"(?i)\b(stroke|infarct|infarction|h(?:a)?emorrhage|haematoma)\b")


def the_recurrence_renamed(encounter: Dict[str, Any], named: str) -> int:
    """Name this visit's cerebrovascular event, in place, and leave its other diagnoses alone.

    A stroke admission carries diagnoses that are not the stroke -- a cirrhosis, a hypertension --
    so the one to rename is found by what it names rather than by where it sits in the list. A
    visit whose stroke already reads `named` has nothing to do, which is what keeps a second run
    from writing the recurrence over the diagnosis beside it.

    Args:
        encounter: The visit, corrected in place.
        named: What this visit's cerebrovascular event should read.

    Returns:
        1 if a diagnosis changed, 0 if one already read `named` or none names a stroke.
    """
    diagnoses = encounter["metadata"].get("diagnoses") or []
    if any(diagnosis.get("name") == named for diagnosis in diagnoses):
        return 0
    for diagnosis in diagnoses:
        if A_CEREBROVASCULAR_EVENT.search(str(diagnosis.get("name") or "")):
            diagnosis["name"] = named
            return 1
    return 0


def the_record_settled(mrn: str, encounters: List[Dict[str, Any]]) -> Dict[str, int]:
    """Make one record's second episodes say they are second episodes, in place.

    Args:
        mrn: The patient's number.
        encounters: Their visits, corrected in place.

    Returns:
        A tally of what changed, by what it was.
    """
    counted: Dict[str, int] = {}

    def tally(what: str, how_many: int) -> None:
        if how_many:
            counted[what] = counted.get(what, 0) + how_many

    for encounter in encounters:
        where = (mrn, encounter["metadata"]["event_index"])
        episode = AS_A_SECOND_EPISODE_READS.get(where)
        if episode:
            was, instead, said = episode
            tally("a second episode that now says it is one",
                  max(the_diagnosis_renamed(encounter, was, instead),
                      the_assessment_extended(encounter, said)))
        linked = AS_THE_CONDITION_SHOULD_BE_LINKED.get(where)
        if linked and encounter["metadata"].get("linked_condition") != linked:
            encounter["metadata"]["linked_condition"] = linked
            tally("a chronic illness filed under the acute one", 1)
        recurrence = AS_A_RECURRENCE_READS.get(where)
        if recurrence:
            named, described, impression = recurrence
            tally("a stroke in the artery the first one was in",
                  max(the_recurrence_renamed(encounter, named),
                      the_film_renamed(encounter, described, impression)))
        first = AS_THE_FIRST_OF_TWO_READS.get(where)
        if first:
            tally("a first stroke that called itself the recurrence",
                  the_diagnosis_renamed(encounter, *first))
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Make one cohort's second episodes say they are second episodes."""
    emr_file = COHORT_FILES[cohort]
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for mrn, encounters in emr.items():
        for name, how_many in the_record_settled(mrn, encounters).items():
            counted[name] = counted.get(name, 0) + how_many
    left = sum(len(repeated_one_off_events(encounters)) for encounters in emr.values())
    if left:
        counted["a second episode the record still does not name"] = left
    if counted and not dry_run:
        write(DATA_DIR / emr_file, emr)
    return counted


def main() -> None:
    """Let a second episode say it is one."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
