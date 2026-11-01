"""Let a second fracture of the same bone know the nail the first one left in it.

PT000942 holds two visits and nothing else. At eleven months a pedestrian-vehicle collision breaks
the left tibial shaft and causes a compartment syndrome; the operative note records a
four-compartment fasciotomy and a reamed intramedullary tibial nailing, and the day-3 film reports
the "intramedullary nail well seated, fracture alignment satisfactory, no hardware loosening". At
seven months he is struck again -- his own note says "four months after a previous pedestrian
injury" and the planned summary says "struck by a vehicle a second time", and the two date offsets
are exactly four months apart, so the dates and the narrative agree and neither needs moving.

What does not agree is the orthopaedics. The second visit examines the leg without finding the
healed fasciotomy scars, reports a radiograph of the tibia without mentioning the nail inside it,
assesses a fracture of a bone it treats as untouched, and refers him for "emergent fasciotomy and
intramedullary nailing of the left tibia" -- a first nailing of a tibia that already holds one. A
refracture at the level of an existing nail is a real injury with a real operation, and that
operation is an exchange, not an insertion. Four passages follow the implant the record already
says is there.

The first visit's one coded diagnosis is also the wrong half of its own name. It is named "Tibial
fracture with compartment syndrome" and coded T79.6, traumatic ischaemia of muscle, which is the
compartment syndrome and not the fracture the name leads with. The second visit codes the pair as
S82.2 and T79.1, so the first takes S82.2 and the name stays as it reads.

What this pass leaves alone. Three other records name an intramedullary nailing at more than one
visit and none of them is this fault: PT001360's two surgical encounters are one polytrauma
admission narrated across a damage-control laparotomy and the definitive fixation; PT001370's
second visit opens by saying the first admission "is the background to this consultation"; and
EV000122's two pedestrian injuries a year apart break different bones, a tibia and then a femur.

Usage:
    python src/sampling/let_a_second_fracture_know_the_nail_already_there.py [--dry-run]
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

THE_RECORD = "PT000942"
THE_FIRST_INJURY = 1
THE_SECOND_INJURY = 2
A_FRACTURE_OF_THE_TIBIAL_SHAFT = "S82.2"
TRAUMATIC_ISCHAEMIA_OF_MUSCLE = "T79.6"


class AsTheCodeReads(NamedTuple):
    """A coded diagnosis carrying the wrong half of its own name."""

    mrn: str
    at: int
    name: str
    was: str
    instead: str


AS_THE_CODE_READS: Tuple[AsTheCodeReads, ...] = (
    AsTheCodeReads(THE_RECORD, THE_FIRST_INJURY, "Tibial fracture with compartment syndrome",
                   TRAUMATIC_ISCHAEMIA_OF_MUSCLE, A_FRACTURE_OF_THE_TIBIAL_SHAFT),
)


class AsThePassageReads(NamedTuple):
    """One passage of the second visit that treats the tibia as untouched."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_PASSAGE_READS: Tuple[AsThePassageReads, ...] = (
    AsThePassageReads(
        THE_RECORD, THE_SECOND_INJURY, "objective",
        "Orthopedic: Left lower leg is tense, swollen, with a 3 cm laceration over the anterior "
        "tibia exposing bone.",
        "Orthopedic: Left lower leg is tense, swollen, with a 3 cm laceration over the anterior "
        "tibia exposing bone. The fasciotomy scars from the injury four months ago are well "
        "healed over both compartments and the entry scar of the tibial nail placed then is "
        "intact below the knee."),
    AsThePassageReads(
        THE_RECORD, THE_SECOND_INJURY, "assessment",
        "1. Open displaced transverse fracture of the left tibial shaft with associated "
        "compartment syndrome",
        "1. Open displaced transverse fracture of the left tibial shaft at the level of the "
        "intramedullary nail placed four months ago, with associated compartment syndrome"),
    AsThePassageReads(
        THE_RECORD, THE_SECOND_INJURY, "plan",
        "Orthopedic management: Urgent transfer to surgical ward for emergent fasciotomy and "
        "intramedullary nailing of the left tibia.",
        "Orthopedic management: Urgent transfer to surgical ward for emergent fasciotomy and "
        "exchange nailing of the left tibia, the existing nail having been placed four months "
        "ago."),
)


class AsTheStudyReads(NamedTuple):
    """A film of the fractured bone that does not report the implant in it."""

    mrn: str
    at: int
    site: str
    was: str
    instead: str


AS_THE_STUDY_READS: Tuple[AsTheStudyReads, ...] = (
    AsTheStudyReads(
        THE_RECORD, THE_SECOND_INJURY, "Left tibia/fibula",
        "Displaced transverse fracture of the mid‑shaft of the left tibia with associated "
        "comminution of the fibula;",
        "Displaced transverse fracture of the mid‑shaft of the left tibia at the level of "
        "the intramedullary nail, which remains seated and unbroken, with associated comminution "
        "of the fibula;"),
)


def the_code_settled(encounters: Sequence[Dict[str, Any]], row: AsTheCodeReads) -> int:
    """Code the fracture the diagnosis name leads with.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The diagnosis, its code as it reads and as it should.

    Returns:
        1 if it moved, 0 if it already reads that way.
    """
    for diagnosis in _the_diagnoses(encounters, row.at):
        if str(diagnosis.get("name") or "") != row.name:
            continue
        if str(diagnosis.get("icd10_code") or "") != row.was:
            return 0
        diagnosis["icd10_code"] = row.instead
        return 1
    return 0


def the_passage_settled(encounters: Sequence[Dict[str, Any]], row: AsThePassageReads) -> int:
    """Let one passage of the second visit know the implant.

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


def the_study_settled(encounters: Sequence[Dict[str, Any]], row: AsTheStudyReads) -> int:
    """Report the implant on the film of the bone that holds it.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The study, its description as it reads and as it should.

    Returns:
        1 if it moved, 0 if it already reads that way.
    """
    encounter = _the_visit(encounters, row.at)
    for study in (encounter or {}).get("imaging_results") or ():
        if str(study.get("anatomical_site") or "") != row.site:
            continue
        written = str(study.get("description") or "")
        if row.instead in written or row.was not in written:
            return 0
        study["description"] = written.replace(row.was, row.instead)
        return 1
    return 0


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


def _the_diagnoses(encounters: Sequence[Dict[str, Any]], at: int):
    """The diagnoses coded at one visit.

    Args:
        encounters: The record's whole chart.
        at: The event index.

    Returns:
        The visit's diagnoses, empty when the visit is absent.
    """
    encounter = _the_visit(encounters, at)
    if not encounter:
        return []
    return (encounter.get("metadata") or {}).get("diagnoses") or []


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort.

    Args:
        cohort: "main" or "eval".
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    _, emr_file = COHORT_FILES[cohort]
    emr_path = DATA_DIR / emr_file
    emr = json.loads(emr_path.read_text())
    counted: Dict[str, int] = {}

    def tally(reason: str, how_many: int) -> None:
        counted[reason] = counted.get(reason, 0) + how_many

    for row in AS_THE_CODE_READS:
        if row.mrn in emr:
            tally("a fracture coded as its own complication",
                  the_code_settled(emr[row.mrn], row))
    for row in AS_THE_PASSAGE_READS:
        if row.mrn in emr:
            tally("a passage treating the tibia as untouched",
                  the_passage_settled(emr[row.mrn], row))
    for row in AS_THE_STUDY_READS:
        if row.mrn in emr:
            tally("a film not reporting the implant in the bone",
                  the_study_settled(emr[row.mrn], row))
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let a second fracture of the same bone know the nail already there."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
