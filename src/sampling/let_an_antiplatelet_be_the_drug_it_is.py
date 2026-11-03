"""Let the antiplatelet an arterial event is treated with be the drug the corpus names.

Seventeen orders across fourteen records give paracetamol to a patient having a heart attack, an
unstable angina or an ischaemic stroke, and none of those seventeen visits orders an antiplatelet at
all. The drug name is the only thing wrong with them. Each order already carries the schedule of the
drug it should be: nine read "once only" for a "loading dose then 75 mg daily", which is how this
corpus writes a loading dose of aspirin twenty times over, and eight read "once daily" for
"14 days then clopidogrel 75 mg long-term", which is how it writes the fortnight of aspirin after a
stroke fifty-three times over. A loading dose followed by 75 mg a day is not a paracetamol schedule
in any indication, and 75 mg of paracetamol is not a dose of anything.

What the orders kept is paracetamol's dose. Every one of the seventeen is 500 or 1000 mg, and both
of the house rows the schedules come from are 300 mg, so the dose moves with the name.

The corpus states the answer itself in the sentence its stroke summaries are built from. Twenty-seven
timeline entries and fifteen segment briefs read "swallow screen before oral intake, aspirin 300 mg
once haemorrhage excluded"; six read paracetamol in the same sentence, and all six belong to visits
in this class. Nothing is being decided here that the corpus has not already decided forty-two times.

The name is quoted in four places per visit: the order, the plan or daily-notes sentence that
prescribes it, the planned timeline's medication highlight, and -- for one stroke -- the segment
brief that recites the summary. The paracetamol a record gives for a fever or a sprain is left
exactly where it is: the rule is the schedule, not the drug name, so an order for four times daily
is never touched.

Usage:
    python src/sampling/let_an_antiplatelet_be_the_drug_it_is.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_moved_note_read_as_one_record import the_passage_settled

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, Tuple[str, str, str]] = {
    "main": ("emr.json", "patients.json", "session_seeds.json"),
    "eval": ("emr_eval.json", "patient_eval.json", "session_seeds_eval.json"),
}

THE_DRUG_AN_ARTERIAL_EVENT_NEEDS = "aspirin"
THE_DRUG_THE_ORDERS_NAME = "paracetamol"
# The dose both house rows are written at, in milligrams.
THE_DOSE_THE_CORPUS_WRITES = 300.0
# The two schedules that belong to an antiplatelet and to no analgesic.
THE_SCHEDULES_AN_ANTIPLATELET_RUNS_ON = (
    "loading dose then 75 mg daily",
    "14 days then clopidogrel 75 mg long-term",
)
ORDERS_NAMING_THE_WRONG_DRUG = 17
THE_CORPUS_OWN_CORRECT_ORDERS = 73


def is_an_antiplatelets_schedule(order: Dict[str, Any]) -> bool:
    """Whether an order carries a schedule only an antiplatelet is given on.

    Args:
        order: One row of a visit's `medications`.

    Returns:
        `True` for a paracetamol order written on a loading-then-maintenance or
        fortnight-then-clopidogrel course.
    """
    if THE_DRUG_THE_ORDERS_NAME not in (order.get("drug_name") or "").lower():
        return False
    return (order.get("duration") or "") in THE_SCHEDULES_AN_ANTIPLATELET_RUNS_ON


def the_wrong_drug_is_ordered(encounters: Sequence[Dict[str, Any]]) -> Iterator[Tuple[int, float]]:
    """Every visit in one chart ordering paracetamol on an antiplatelet's schedule.

    Args:
        encounters: The record's whole chart.

    Yields:
        The visit's `event_index` and the dose the order was written at.
    """
    for encounter in encounters:
        for order in encounter.get("medications") or []:
            if is_an_antiplatelets_schedule(order):
                yield encounter["metadata"]["event_index"], float(order["dosage"])


def the_order_settled(encounters: Sequence[Dict[str, Any]], at: int) -> int:
    """Let one visit's order name the antiplatelet and carry its dose.

    Args:
        encounters: The record's whole chart, edited in place.
        at: The visit's `event_index`.

    Returns:
        The number of orders corrected.
    """
    corrected = 0
    for encounter in encounters:
        if encounter["metadata"]["event_index"] != at:
            continue
        for order in encounter.get("medications") or []:
            if not is_an_antiplatelets_schedule(order):
                continue
            order["drug_name"] = THE_DRUG_AN_ARTERIAL_EVENT_NEEDS
            order["dosage"] = THE_DOSE_THE_CORPUS_WRITES
            corrected += 1
    return corrected


def _as_the_drug_is_written(was_dose: float) -> Tuple[str, str]:
    """The passage a visit's prose names the drug in, and what it should read.

    Args:
        was_dose: The dose the order was written at.

    Returns:
        The passage as written and the reading the record supports.
    """
    return (f"{THE_DRUG_THE_ORDERS_NAME} {was_dose:g} mg",
            f"{THE_DRUG_AN_ARTERIAL_EVENT_NEEDS} {THE_DOSE_THE_CORPUS_WRITES:g} mg")


def the_prose_settled(fields: Dict[str, Any], was_dose: float) -> int:
    """Let every string in one block name the drug its order gives.

    Args:
        fields: A note body, a timeline entry or any dict of strings and lists of strings,
            edited in place.
        was_dose: The dose the order was written at.

    Returns:
        The number of strings rewritten.
    """
    was, instead = _as_the_drug_is_written(was_dose)
    rewritten = 0
    for key, written in fields.items():
        if isinstance(written, str):
            settled = the_passage_settled(written, was, instead)
            if settled != written:
                fields[key] = settled
                rewritten += 1
        elif isinstance(written, list):
            for position, entry in enumerate(written):
                if not isinstance(entry, str):
                    continue
                settled = the_passage_settled(entry, was, instead)
                if settled != entry:
                    written[position] = settled
                    rewritten += 1
        elif isinstance(written, dict):
            rewritten += the_prose_settled(written, was_dose)
    return rewritten


def the_notes_settled(encounters: Sequence[Dict[str, Any]], at: int, was_dose: float) -> int:
    """Let one visit's note name the drug its order gives.

    Args:
        encounters: The record's whole chart, edited in place.
        at: The visit's `event_index`.
        was_dose: The dose the order was written at.

    Returns:
        The number of note fields rewritten.
    """
    for encounter in encounters:
        if encounter["metadata"]["event_index"] != at:
            continue
        body = (encounter.get("note") or {}).get("note")
        if isinstance(body, dict):
            return the_prose_settled(body, was_dose)
    return 0


def the_timeline_settled(patient: Dict[str, Any], at: int, was_dose: float) -> int:
    """Let the planned entry for one visit name the drug the chart orders.

    Args:
        patient: The patient's header, edited in place.
        at: The visit's `event_index`.
        was_dose: The dose the order was written at.

    Returns:
        The number of planned fields rewritten.
    """
    rewritten = 0
    for entry in patient.get("expected_event_timeline") or []:
        if entry.get("event_index") == at:
            rewritten += the_prose_settled(entry, was_dose)
    return rewritten


def the_briefs_settled(seed: Dict[str, Any], at: int, was_dose: float) -> int:
    """Let a brief reciting one visit's summary name the drug that visit orders.

    Only a brief whose segment cites the visit is touched, so the paracetamol a record is given
    for a sprain or a migraine in another conversation stays where it is.

    Args:
        seed: The patient's session seeds, edited in place.
        at: The visit's `event_index`.
        was_dose: The dose the order was written at.

    Returns:
        The number of briefs rewritten.
    """
    was, instead = _as_the_drug_is_written(was_dose)
    rewritten = 0
    for session in seed.get("sessions") or []:
        for segment in session.get("segments") or []:
            if at not in (segment.get("linked_emr_event_indices") or []):
                continue
            written = segment.get("details")
            if not isinstance(written, str):
                continue
            settled = the_passage_settled(written, was, instead)
            if settled != written:
                segment["details"] = settled
                rewritten += 1
    return rewritten


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let every arterial event in one cohort be treated with the drug it needs.

    Args:
        cohort: "main" or "eval".
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    emr_name, patients_name, seeds_name = COHORT_FILES[cohort]
    emr_path, patients_path, seeds_path = (DATA_DIR / emr_name, DATA_DIR / patients_name,
                                           DATA_DIR / seeds_name)
    emr = json.loads(emr_path.read_text())
    patients = json.loads(patients_path.read_text())
    seeds = json.loads(seeds_path.read_text())
    by_mrn = {patient["mrn_no"]: patient for patient in patients}
    counted: Dict[str, int] = {}

    def tally(reason: str, how_many: int) -> None:
        counted[reason] = counted.get(reason, 0) + how_many

    for mrn, encounters in emr.items():
        for at, was_dose in list(the_wrong_drug_is_ordered(encounters)):
            tally("an arterial event given an analgesic for an antiplatelet",
                  the_order_settled(encounters, at))
            tally("a note prescribing the drug the order no longer gives",
                  the_notes_settled(encounters, at, was_dose))
            if mrn in by_mrn:
                tally("a planned highlight naming it",
                      the_timeline_settled(by_mrn[mrn], at, was_dose))
            if mrn in seeds:
                tally("a brief reciting it", the_briefs_settled(seeds[mrn], at, was_dose))

    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(emr_path, emr)
        write(patients_path, patients)
        write(seeds_path, seeds)
    return counted


def main() -> None:
    """Let the antiplatelet an arterial event needs be the drug its record names."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
