"""
Stops five records diagnosing, for a second and a third time, an illness a person has once.

A man has one appendix. PT000269's record takes it out -- "an urgent laparoscopic appendicectomy
was placed on the emergency operating list", with post-operative advice following it -- and then
two years later diagnoses him with acute appendicitis again, in a visit whose summary is the
earlier one word for word.

Four women have a squamous cell carcinoma of the cervix newly diagnosed twice, and one of them
three times, each visit reporting the same 2 cm friable exophytic lesion with free parametria and
each ending in the same first referral to gynaecological oncology. A cancer is diagnosed once.

The clinical notes underneath those visits are not wrong, which is what makes this cheap to put
right. They already read as the course of a known cancer: ev9's assessment says the lesion
"remains stable in size and morphology", ev2's says "stable size, no parametrial invasion". Only
the planned timeline's `encounter_summary` was copied from the first visit onto every later one,
and it is the summary the briefs quote. So each later summary is rewritten from the note already
sitting beneath it -- a correction towards the record rather than an invention on top of it.

The appendix is the one that needed a diagnosis rather than a summary, and it has a true one.
Inflammation of the retained stump after an appendicectomy is a recognised entity, and it presents
exactly as this visit records: central pain migrating to the right lower quadrant, anorexia, nausea,
tenderness at McBurney's point with rebound. The findings stay; the name of the thing changes, and
with it the operation, which is a completion of the first rather than a repeat of it.

Usage:
    python src/sampling/let_an_illness_had_once_be_had_once.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_record_name_the_patient_it_belongs_to import every_string_about_the_patient

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json")}


class AsItShouldRead(NamedTuple):
    """What one visit should say, and what its note should stop saying.

    Attributes:
        summary: The visit's summary, rewritten from the note beneath it.
        instead_of: Phrases in the note that name a first diagnosis, and what they should read.
    """

    summary: str
    instead_of: Tuple[Tuple[str, str], ...] = ()


A_KNOWN_CANCER_REVIEWED = {
    ("PT000086", 10): AsItShouldRead(
        "Adama was reviewed in clinic with known squamous cell carcinoma of the cervix, the "
        "bleeding after intercourse and between periods continuing for 3 months. The cervical "
        "lesion is unchanged at 2 cm with the parametria free on rectovaginal examination, and "
        "haemoglobin has improved to 10.4 g/dL on iron. The gynaecological oncology referral was "
        "reissued urgently, not yet having been taken up, and her antihypertensive and diabetes "
        "treatment reinforced."),
    ("PT000472", 13): AsItShouldRead(
        "Ifeyinwa was reviewed in clinic with known squamous cell carcinoma of the cervix, the "
        "bleeding and watery discharge continuing. The lesion measures 2.1 cm on MRI with no "
        "parametrial spread and the iron-deficiency anaemia has returned to 9.0 g/dL. The "
        "gynaecological oncology referral was escalated for an appointment within two weeks and "
        "iron restarted."),
    ("PT000495", 9): AsItShouldRead(
        "Ijeoma was reviewed in clinic with known early squamous cell carcinoma of the cervix. The "
        "lesion is stable in size and morphology with no parametrial spread and the mild anaemia "
        "is multifactorial. An urgent referral to gynaecological oncology was arranged for "
        "definitive staging and a decision between radical hysterectomy and chemoradiation, and "
        "she was counselled on the warning signs that should bring her back sooner."),
    ("PT000495", 13): AsItShouldRead(
        "Ijeoma was reviewed again with known early squamous cell carcinoma of the cervix, the "
        "tumour still 2 cm and the parametria free. Iron-deficiency anaemia from chronic cervical "
        "bleeding was treated and her epilepsy remained stable on treatment. The oncology referral "
        "was pressed again, CT of the chest, abdomen and pelvis requested for distant staging, and "
        "the biopsy report left to be reviewed at the next visit."),
    ("PT000725", 2): AsItShouldRead(
        "Chantal was reviewed in clinic with known squamous cell carcinoma of the cervix, the "
        "lesion stable in size with the parametria free. Haemoglobin was 8.2 g/dL from continued "
        "bleeding and her chronic kidney disease was stable. Bloods, renal function and an HIV "
        "test were taken ahead of chemoradiation and the pelvic MRI repeated."),
    ("PT000269", 19): AsItShouldRead(
        "Abdullahi was brought to the emergency department with central abdominal pain moving to "
        "the right lower abdomen, loss of appetite, nausea and low-grade fever for 2 days, two "
        "years after a laparoscopic appendicectomy. Low-grade fever, tenderness at McBurney's "
        "point with rebound, positive Rovsing's sign. Diagnosed with stump appendicitis in the "
        "retained appendiceal stump; nil by mouth, IV fluids and antibiotics, analgesia, and "
        "laparoscopic completion appendicectomy on the emergency list.",
        (("Acute appendicitis (ICD‑10 K35.8)",
          "Stump appendicitis of the retained appendiceal stump (ICD‑10 K35.8), two years "
          "after laparoscopic appendicectomy"),
         ("Acute appendicitis", "Stump appendicitis after previous appendicectomy"),
         ("laparoscopic appendicectomy on the emergency",
          "laparoscopic completion appendicectomy on the emergency"))),
}


def the_event_index_of(encounter: Dict[str, Any]) -> Any:
    """Which planned event an encounter is, however deeply its metadata is nested."""
    for holder in (encounter, encounter.get("note") or {}):
        index = (holder.get("metadata") or {}).get("event_index")
        if index is not None:
            return index
    return None


def the_entry_for(patient: Dict[str, Any], event_index: Any) -> Dict[str, Any]:
    """One patient's planned timeline entry for an event, or an empty one."""
    for entry in patient.get("expected_event_timeline") or []:
        if entry.get("event_index") == event_index:
            return entry
    return {}


def said_everywhere(held: Any, sentences: Tuple[Tuple[str, str], ...]) -> int:
    """Writes each phrase for another everywhere inside a record.

    Args:
        held: The record, changed in place.
        sentences: What each phrase should read instead.

    Returns:
        How many pieces of prose changed.
    """
    changed = 0
    for container, key, written in list(every_string_about_the_patient(held)):
        corrected = written
        for was, instead in sentences:
            if was in instead and instead in corrected:
                continue
            corrected = corrected.replace(was, instead)
        if corrected != written:
            container[key] = corrected
            changed += 1
    return changed


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]],
            record: Dict[str, Any]) -> Dict[str, int]:
    """Let one record have each once-only illness once, in place.

    Args:
        patient: The patient, whose timeline is corrected in place.
        encounters: Their visits, corrected in place.
        record: Their conversations, which quote the summaries.

    Returns:
        How many corrections were made, by correction.
    """
    counted: Dict[str, int] = {}
    for encounter in encounters:
        reads = A_KNOWN_CANCER_REVIEWED.get((patient["mrn_no"], the_event_index_of(encounter)))
        if not reads:
            continue
        entry = the_entry_for(patient, the_event_index_of(encounter))
        was = str(entry.get("encounter_summary") or "")
        if was and was != reads.summary:
            entry["encounter_summary"] = reads.summary
            # The briefs quote the summary, so the old wording has to leave the conversations too.
            said_everywhere(record, ((was, reads.summary),))
            counted["a visit that re-diagnosed what was already known"] = counted.get(
                "a visit that re-diagnosed what was already known", 0) + 1
        if reads.instead_of:
            said = said_everywhere(encounter, reads.instead_of)
            said += said_everywhere(record, reads.instead_of)
            if said:
                counted["a note naming a first diagnosis for a second time"] = counted.get(
                    "a note naming a first diagnosis for a second time", 0) + said
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's once-only illnesses be had once."""
    patients_file, emr_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        mrn = patient["mrn_no"]
        for correction, how_many in settled(patient, emr.get(mrn) or [],
                                            seeds.get(mrn) or {}).items():
            counted[correction] = counted.get(correction, 0) + how_many
    if not dry_run:
        for path, held in ((patients_file, patients), (emr_file, emr), (seed_file, seeds)):
            write(DATA_DIR / path, held)
    return counted


def main() -> None:
    """Let an illness a person has once be had once."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
