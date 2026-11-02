"""Let a regimen hold the course the record started it on.

Secondary prevention after a stroke is one antiplatelet and one statin, taken indefinitely. A
record that alternates between two antiplatelets, or drops a statin dose its own plans said to
raise, is not documenting a clinical decision -- no note anywhere gives a reason for the change --
it is losing track of what it prescribed.

PT000456 runs eleven visits of post-stroke care and switches antiplatelet four times: aspirin at
visits 1, 2, 3, 7 and 10, clopidogrel at 4, 6 and 11. Aspirin is both the drug the record starts
on and the one the majority of its visits order, so the three clopidogrel visits are the
stragglers. Its statin does the same thing backwards: atorvastatin 20 mg at visits 2 and 3, raised
to 40 at visit 4 and held there through visits 6 and 10 -- whose plans both say to consider raising
it further if the targets are unmet -- and then back to 20 at visit 11, whose own assessment calls
the latest LDL "borderline elevated". The dose that moves is visit 11's.

PT000441 takes atorvastatin 20 mg from visit 5 to visit 30, with visit 28 seven weeks before the
end saying to "continue atorvastatin 20 mg orally once daily (long-term)" and visit 30 three weeks
after it ordering atorvastatin again. Visit 29, between them, orders simvastatin instead and names
it in its plan, with nothing anywhere saying why.

PT000456's second cholera is the other half of the same thing: a culture-positive episode a month
after the first, treated with oral rehydration alone because its plan reads the first episode's
single dose of doxycycline as covering this one too. A second episode is dosed again.

Usage:
    python src/sampling/let_a_regimen_hold_the_course_it_started.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, str] = {"main": "emr.json", "eval": "emr_eval.json"}

VISITS_ON_THE_COURSE_THE_RECORD_STARTED = 5
VISITS_THAT_STRAYED = 4


class AsTheOrderReads(NamedTuple):
    """One order that strayed from the course its record started on."""

    cohort: str
    mrn: str
    at: int
    was: str
    instead: str
    dosage: Optional[float]


AS_THE_ORDER_READS: Tuple[AsTheOrderReads, ...] = (
    AsTheOrderReads("main", "PT000456", 4, "clopidogrel", "aspirin", 81.0),
    AsTheOrderReads("main", "PT000456", 6, "clopidogrel", "aspirin", 81.0),
    AsTheOrderReads("main", "PT000456", 11, "clopidogrel", "aspirin", 81.0),
    AsTheOrderReads("main", "PT000456", 11, "atorvastatin", "atorvastatin", 40.0),
    AsTheOrderReads("main", "PT000441", 29, "simvastatin", "atorvastatin", 20.0),
)


class AsThePlanNamesIt(NamedTuple):
    """One plan sentence naming the drug or dose its visit no longer orders."""

    cohort: str
    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_PLAN_NAMES_IT: Tuple[AsThePlanNamesIt, ...] = (
    AsThePlanNamesIt(
        "main", "PT000456", 4, "plan",
        "His current medication regimen of clopidogrel, atorvastatin, amlodipine and baclofen",
        "His current medication regimen of aspirin, atorvastatin, amlodipine and baclofen"),
    AsThePlanNamesIt(
        "main", "PT000456", 6, "plan",
        "I will continue clopidogrel 75 mg once daily",
        "I will continue aspirin 81 mg once daily"),
    AsThePlanNamesIt(
        "main", "PT000456", 11, "plan",
        "regimen of clopidogrel 75 mg once daily, amlodipine 5 mg once daily and "
        "atorvastatin 20 mg once daily",
        "regimen of aspirin 81 mg once daily, amlodipine 5 mg once daily and "
        "atorvastatin 40 mg once daily"),
    AsThePlanNamesIt(
        "main", "PT000441", 29, "plan",
        "• Continue simvastatin 20 mg oral once daily",
        "• Continue atorvastatin 20 mg oral once daily"),
    AsThePlanNamesIt(
        "main", "PT000456", 9, "plan",
        "5. No additional antibiotics are required at this time as doxycycline was completed at "
        "the initial visit.",
        "5. Doxycycline 300 mg orally as a single dose is given again, this being a second "
        "episode rather than a continuation of the first."),
)


class AsTheCourseIsGiven(NamedTuple):
    """One order a second episode needs and its visit does not carry."""

    cohort: str
    mrn: str
    at: int
    order: Dict[str, Any]


AS_THE_COURSE_IS_GIVEN: Tuple[AsTheCourseIsGiven, ...] = (
    AsTheCourseIsGiven("main", "PT000456", 9, {
        "drug_name": "doxycycline",
        "dosage": 300.0,
        "dosage_unit": "mg",
        "route": "oral",
        "frequency": "once only",
        "duration": "single dose",
        "adherence_status_verified": True,
    }),
)


def the_order_settled(encounters: Sequence[Dict[str, Any]], row: AsTheOrderReads) -> int:
    """Let one order hold the drug and dose its record's course runs on.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit, the drug as ordered and what it should read.

    Returns:
        1 if the order moved, 0 if it was already settled.

    Raises:
        ValueError: If the visit or the order is not there to correct.
    """
    for encounter in encounters:
        if encounter["metadata"]["event_index"] != row.at:
            continue
        orders = encounter.get("medications") or []
        for order in orders:
            if order["drug_name"] != row.was:
                continue
            if order["drug_name"] == row.instead and order["dosage"] == row.dosage:
                return 0
            order["drug_name"] = row.instead
            if row.dosage is not None:
                order["dosage"] = row.dosage
            return 1
        if any(order["drug_name"] == row.instead for order in orders):
            return 0
        msg = f"{row.mrn} visit {row.at} has no {row.was} order"
        raise ValueError(msg)
    msg = f"{row.mrn} has no visit {row.at}"
    raise ValueError(msg)


def the_plan_settled(encounters: Sequence[Dict[str, Any]], row: AsThePlanNamesIt) -> int:
    """Let one plan sentence name the drug and dose its visit orders.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit, the field and the sentence as it reads.

    Returns:
        1 if the sentence moved, 0 if it was already settled.

    Raises:
        ValueError: If the visit, the field or the sentence is not there to correct.
    """
    for encounter in encounters:
        if encounter["metadata"]["event_index"] != row.at:
            continue
        note = (encounter.get("note") or {}).get("note") or {}
        written = note.get(row.field)
        if not isinstance(written, str):
            msg = f"{row.mrn} visit {row.at} has no {row.field} to correct"
            raise ValueError(msg)
        if row.was not in written:
            if row.instead in written:
                return 0
            msg = f"{row.mrn} visit {row.at} {row.field} does not say {row.was!r}"
            raise ValueError(msg)
        note[row.field] = written.replace(row.was, row.instead)
        return 1
    msg = f"{row.mrn} has no visit {row.at}"
    raise ValueError(msg)


def the_course_settled(encounters: Sequence[Dict[str, Any]], row: AsTheCourseIsGiven) -> int:
    """Let one visit carry the order its own episode needs.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit and the order it should carry.

    Returns:
        1 if the order was added, 0 if it was already there.

    Raises:
        ValueError: If the visit is not there to correct.
    """
    for encounter in encounters:
        if encounter["metadata"]["event_index"] != row.at:
            continue
        orders = encounter.setdefault("medications", [])
        if any(order["drug_name"] == row.order["drug_name"] for order in orders):
            return 0
        orders.append(dict(row.order))
        return 1
    msg = f"{row.mrn} has no visit {row.at}"
    raise ValueError(msg)


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let every regimen in one cohort hold the course its record started on.

    Args:
        cohort: "main" or "eval".
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    emr_path = DATA_DIR / COHORT_FILES[cohort]
    emr = json.loads(emr_path.read_text())
    counted: Dict[str, int] = {}

    def tally(reason: str, how_many: int) -> None:
        counted[reason] = counted.get(reason, 0) + how_many

    for row in AS_THE_ORDER_READS:
        if row.cohort == cohort and row.mrn in emr:
            tally("an order that strayed from its record's course",
                  the_order_settled(emr[row.mrn], row))
    for row in AS_THE_PLAN_NAMES_IT:
        if row.cohort == cohort and row.mrn in emr:
            tally("a plan naming a drug its visit no longer orders",
                  the_plan_settled(emr[row.mrn], row))
    for row in AS_THE_COURSE_IS_GIVEN:
        if row.cohort == cohort and row.mrn in emr:
            tally("an episode given the course it needs", the_course_settled(emr[row.mrn], row))
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let a regimen hold the course the record started it on."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
