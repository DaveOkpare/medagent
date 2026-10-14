"""
Stops five clinic visits saying the patient was brought to the emergency department.

Each of these five records has an emergency attendance and, days or months later, the outpatient
review of it -- and the review's summary is the attendance's summary, copied. So PT000421's
outpatient visit, filed as stable, gives an account of a cluster of seizures with a GCS of 12, and
EV000207's clinic review opens by saying the patient was brought in with a severe headache a few
hours ago, nine months after it started.

Nothing had to be decided about any of them, because the clinical note underneath each one is
already the follow-up note it should be:

    PT000025 ev9  "presents for follow-up after his first witnessed generalised seizure
                   evaluated in the Emergency Department three months ago"
    PT000238 ev3  "returns for review after the emergency department ordered troponin assays"
    PT000421 ev8  "presents for review of recent laboratory and imaging results... no further
                   seizures since the last emergency visit"
    EV000046 ev5  "reports persistent deep bone pain... since discharge two days ago"
    EV000207 ev6  "returns for review of her severe headache that was first noted nine months ago"

So each summary is written from the note beneath it and the briefs that quote the summary follow.
The emergency attendances keep their own account, which was always theirs.

Three hundred and seventy-six other visits share a summary with another visit of the same patient.
Those are recurrences written identically rather than visits in the wrong place -- a second episode
of tinea pedis, a third asthma review -- and the notes beneath all of them differ, so none of them
states anything false. Seventy of the groups have two visits that a conversation quotes, which is
where it costs the benchmark something, and that is a prose job rather than a correction.

Usage:
    python src/sampling/let_the_summary_say_where_the_visit_happened.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_an_illness_had_once_be_had_once import (
    said_everywhere,
    the_entry_for,
    the_event_index_of,
)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

AS_THE_NOTE_BENEATH_READS = {
    ("PT000025", 9):
        "Eric was seen in clinic for follow-up three months after his first witnessed generalised "
        "seizure was evaluated in the emergency department, with no further episodes since. The "
        "acute work-up -- electrolytes, glucose, full blood count, malaria test and CT head -- was "
        "unremarkable, so no antiseizure drug was started; he and his grandmother were counselled "
        "on what to do if another seizure happens and on safety around water, fire and heights.",
    ("PT000238", 3):
        "Katleho returned to clinic for review after the emergency department's troponin assays "
        "and chest radiograph. The left-sided ache persists but is milder, the troponin I is "
        "normal and the radiograph clear, which rules out an acute coronary syndrome and leaves a "
        "musculoskeletal costochondral cause. Ibuprofen was continued for 5 days with food, with "
        "rest and avoidance of heavy lifting.",
    ("PT000421", 8):
        "Aliyu was seen in clinic to review the laboratory and imaging results from his recent "
        "emergency attendance. He has had no further seizures, his weight and appetite are steady, "
        "and the bloods and CT head are unremarkable, the mild fatigue being likely anxiety. "
        "Carbamazepine 200 mg twice daily was continued long-term, rescue diazepam kept for a "
        "seizure lasting over 5 minutes, and his seizure diary reviewed.",
    ("EV000046", 5):
        "Karabo was seen in clinic two days after discharge with persistent deep bone pain in the "
        "back, chest wall and limbs, able to stand only for short periods. The picture is a "
        "continuing vaso-occlusive crisis of her HbSS disease, with the pregnancy ongoing and "
        "fetal movements reassuring. Parenteral analgesia and fluids were given in the day unit "
        "and the electrolytes rechecked.",
    ("EV000207", 6):
        "Awino was seen in clinic for review of the severe headache first noted nine months ago. "
        "Regular paracetamol has reduced the intensity though occasional throbbing remains, and "
        "the examination is stable with no red-flag features, so a primary headache is likely, "
        "with dysmenorrhoea also causing intermittent school absence. Paracetamol was continued "
        "for up to 3 days at regular intervals, with metoclopramide for the nausea.",
}


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]],
            record: Dict[str, Any]) -> Dict[str, int]:
    """Let one record's clinic visits say they happened in clinic, in place.

    Args:
        patient: The patient, whose timeline is corrected in place.
        encounters: Their visits, read for which event each one is.
        record: Their conversations, which quote the summaries.

    Returns:
        How many summaries were corrected.
    """
    counted: Dict[str, int] = {}
    for encounter in encounters:
        reads = AS_THE_NOTE_BENEATH_READS.get((patient["mrn_no"], the_event_index_of(encounter)))
        if not reads:
            continue
        entry = the_entry_for(patient, the_event_index_of(encounter))
        was = str(entry.get("encounter_summary") or "")
        if not was or was == reads:
            continue
        entry["encounter_summary"] = reads
        said_everywhere(record, ((was, reads),))
        counted["a clinic visit that said it was an emergency"] = counted.get(
            "a clinic visit that said it was an emergency", 0) + 1
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's clinic visits say where they happened."""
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
        for path, held in ((patients_file, patients), (seed_file, seeds)):
            write(DATA_DIR / path, held)
    return counted


def main() -> None:
    """Let every summary say where its visit happened."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
