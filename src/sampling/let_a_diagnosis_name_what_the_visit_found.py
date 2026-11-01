"""Let a diagnosis name what the visit found, not the category it was drawn from.

Seventy-one coded diagnoses in this corpus carry a V, W, X or Y code -- an external cause -- as
the diagnosis of a trauma presentation: a road traffic collision coded V89.2, a pedestrian injury V03.1,
a dog bite W54.0, a fall W19. When this pass was written they were left alone, because recoding half
of them would have left the corpus coding trauma two different ways.
`let_an_injury_be_coded_for_the_injury` has since read all seventy-one and settled every one whose
record describes an injury, which is the complete fix that reasoning was waiting for. That census
lives there now.

One of the seventy-one is not that convention. PT000284's visit 4 names an "Open traumatic amputation of
left lower limb due to landmine explosion" and codes it W79.0, which is inhalation of food causing
obstruction of the respiratory tract. It is the wrong code by any reading, and the comminuted femoral
fracture recorded beside the amputation puts the level between hip and knee, which is S78.1. The code
moves, and the one passage that quotes it in parentheses follows.

Fourteen diagnoses, all in the eval cohort, take their visit's *category* as the diagnosis name:
thirteen read "Road Traffic Injury, closed limb fracture" and one "Fall-related injury, closed limb
fracture". Every one of the fourteen is coded S52.2 and every one describes a radius and ulna in its
own note. The corpus already has the right name for exactly this code, in the same cohort:
EV000116's visit 12 is coded S52.2, named "Closed forearm shaft fracture", highlighted as "Closed
forearm shaft fracture", and linked to the category "Road Traffic Injury, closed limb fracture". That
is the shape the other fourteen should have, so the diagnosis name and the diagnosis highlight follow
the injury while the linked condition keeps the category it is there to hold.

Four diagnoses carry a care approach inside the name -- "Decompensating liver cirrhosis with chronic
kidney disease, symptom-focused care" and two like it. They were left here because the phrase sits
identically in the diagnosis, the linked condition and the highlight, so renaming one field would
have made those four records disagree with themselves.
`let_a_diagnosis_label_agree_with_its_code` has since moved all three fields together, using the
shape this pass established for the forearm fractures: the linked condition keeps the category and
the diagnosis and its highlight name what was diagnosed.

Finally, fourteen silicoses sit in ten records whose current occupation has no silica in it -- a
pharmacist, a bank supervisor, a boda-boda rider, a nurse aide. Thirteen of the fourteen are already
answered by their own notes, which say in the corpus's own phrasing that the patient spent "the years
he spent quarrying and crushing stone without respiratory protection" before the trade they are
listed under. The fourteenth is PT000098's visit 22, and the reason it says nothing is its shape: a
discharge summary has no history section for the sentence to sit in, so the exposure is written into
the opening of its course narrative instead.

Usage:
    python src/sampling/let_a_diagnosis_name_what_the_visit_found.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_epilepsy_record_be_epilepsy_throughout import the_one_span

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, Tuple[str, str]] = {"main": ("patients.json", "emr.json"),
                                            "eval": ("patient_eval.json", "emr_eval.json")}

A_FRACTURE_OF_THE_FOREARM_SHAFT = "S52.2"
THE_INJURY_THAT_CODE_IS = "Closed forearm shaft fracture"
AS_A_CATEGORY_WAS_TAKEN_FOR_A_DIAGNOSIS: Tuple[str, ...] = (
    "Road Traffic Injury, closed limb fracture",
    "Fall-related injury, closed limb fracture",
)
DIAGNOSES_NAMED_FOR_THEIR_CATEGORY = 14


class AsTheCodeReads(NamedTuple):
    """One code that is wrong by any reading of its own diagnosis name."""

    cohort: str
    mrn: str
    at: int
    name: str
    was: str
    instead: str


AS_THE_CODE_READS: Tuple[AsTheCodeReads, ...] = (
    AsTheCodeReads("main", "PT000284", 4,
                   "Open traumatic amputation of left lower limb due to landmine explosion",
                   "W79.0", "S78.1"),
)


class AsThePassageReads(NamedTuple):
    """One passage quoting a code, or owing the exposure its diagnosis needs."""

    cohort: str
    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_PASSAGE_READS: Tuple[AsThePassageReads, ...] = (
    AsThePassageReads(
        "main", "PT000284", 4, "assessment",
        "1. Open traumatic amputation of left lower limb secondary to landmine explosion (W79.0)",
        "1. Open traumatic amputation of left lower limb secondary to landmine explosion (S78.1)"),
    AsThePassageReads(
        "main", "PT000098", 22, "hospital_course_narrative",
        "Day 1 – Margaret presented with severe exertional dyspnoea, dry cough and resting "
        "hypoxaemia",
        "Day 1 – Margaret, who spent years quarrying and crushing stone without respiratory "
        "protection before she joined the civil service, presented with severe exertional "
        "dyspnoea, dry cough and resting hypoxaemia"),
)


def it_is_a_category_rather_than_a_diagnosis(diagnosis: Dict[str, Any]) -> bool:
    """Whether a coded diagnosis took its visit's category as its name.

    Args:
        diagnosis: One entry of a visit's `diagnoses`.

    Returns:
        `True` for the fourteen forearm fractures named for their category.
    """
    return (str(diagnosis.get("name") or "") in AS_A_CATEGORY_WAS_TAKEN_FOR_A_DIAGNOSIS
            and str(diagnosis.get("icd10_code") or "") == A_FRACTURE_OF_THE_FOREARM_SHAFT)


def the_diagnoses_settled(encounter: Dict[str, Any]) -> int:
    """Name each category-named diagnosis for the injury its code is.

    Args:
        encounter: One visit, edited in place.

    Returns:
        How many diagnoses were renamed.
    """
    settled = 0
    for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ():
        if it_is_a_category_rather_than_a_diagnosis(diagnosis):
            diagnosis["name"] = THE_INJURY_THAT_CODE_IS
            settled += 1
    return settled


def the_highlights_settled(planned: Dict[str, Any]) -> int:
    """Let the diagnosis highlight name the injury, as the correctly named visit's does.

    Args:
        planned: The visit's entry in `expected_event_timeline`, edited in place.

    Returns:
        How many highlights were renamed.
    """
    highlights = (planned.get("key_highlights") or {}).get("diagnosis_highlights")
    if not isinstance(highlights, list):
        return 0
    settled = 0
    for where, written in enumerate(highlights):
        if written in AS_A_CATEGORY_WAS_TAKEN_FOR_A_DIAGNOSIS:
            highlights[where] = THE_INJURY_THAT_CODE_IS
            settled += 1
    return settled


def the_code_settled(encounters: Sequence[Dict[str, Any]], row: AsTheCodeReads) -> int:
    """Move one code that its own diagnosis name denies.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The diagnosis, its code as it reads and as it should.

    Returns:
        1 if it moved, 0 if it already reads that way.
    """
    encounter = _the_visit(encounters, row.at)
    for diagnosis in (encounter or {}).get("metadata", {}).get("diagnoses") or ():
        if str(diagnosis.get("name") or "") != row.name:
            continue
        if str(diagnosis.get("icd10_code") or "") != row.was:
            return 0
        diagnosis["icd10_code"] = row.instead
        return 1
    return 0


def the_passage_settled(encounters: Sequence[Dict[str, Any]], row: AsThePassageReads) -> int:
    """Rewrite one passage.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The passage as it reads and as it should.

    Returns:
        1 if it moved, 0 if it already reads that way.
    """
    encounter = _the_visit(encounters, row.at)
    body = (encounter.get("note") or {}).get("note") or {} if encounter else {}
    written = body.get(row.field)
    if not isinstance(written, str) or row.instead in written:
        return 0
    start, end = the_one_span(written, row.was, f"{row.mrn} visit {row.at}")
    body[row.field] = written[:start] + row.instead + written[end:]
    return 1


def _the_visit(encounters: Sequence[Dict[str, Any]], at: int):
    """The encounter at one event index.

    Args:
        encounters: The record's whole chart.
        at: The event index.

    Returns:
        The encounter, or `None` when the record does not hold it.
    """
    return next((one for one in encounters
                 if (one.get("metadata") or {}).get("event_index") == at), None)


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort.

    Args:
        cohort: "main" or "eval".
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    patients_file, emr_file = COHORT_FILES[cohort]
    patients_path, emr_path = DATA_DIR / patients_file, DATA_DIR / emr_file
    patients = json.loads(patients_path.read_text())
    emr = json.loads(emr_path.read_text())
    counted: Dict[str, int] = {}

    def tally(reason: str, how_many: int) -> None:
        counted[reason] = counted.get(reason, 0) + how_many

    for patient in patients:
        encounters = emr.get(str(patient["mrn_no"])) or []
        for encounter in encounters:
            moved = the_diagnoses_settled(encounter)
            if not moved:
                continue
            tally("a diagnosis named for its own category", moved)
            planned = next((one for one in patient.get("expected_event_timeline") or ()
                            if one.get("event_index") == encounter["metadata"]["event_index"]),
                           None)
            if planned:
                tally("a highlight named for its own category", the_highlights_settled(planned))
    for row in AS_THE_CODE_READS:
        if row.cohort == cohort and row.mrn in emr:
            tally("a code its diagnosis name denies", the_code_settled(emr[row.mrn], row))
    for row in AS_THE_PASSAGE_READS:
        if row.cohort == cohort and row.mrn in emr:
            tally("a passage quoting a code or owing an exposure",
                  the_passage_settled(emr[row.mrn], row))
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(patients_path, patients)
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let a diagnosis name what the visit found."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
