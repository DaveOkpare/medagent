"""Let rate control in atrial fibrillation be a drug the ejection fraction allows.

Two visits give intravenous diltiazem for atrial fibrillation with a rapid ventricular response, and
both patients have a heart that cannot take it. PT000124's echocardiogram reports a dilated left
ventricle with global hypokinesis and an ejection fraction of 30 per cent, recorded again at 28 and
32 across the record; PT000301's reports 32 per cent with moderate mitral regurgitation. Diltiazem is
a negative inotrope, and giving it intravenously to a failing ventricle in a fast rhythm is how a
decompensation is precipitated. PT000124's own note makes it worse by calling him "haemodynamically
borderline given the modest systolic hypotension" in the same paragraph, and he is already taking
oral metoprolol twice daily, which an intravenous rate-slowing drug on top of risks arresting.

The corpus does not need a new drug for this. It already gives **digoxin 500 micrograms
intravenously, once only** at twenty-six atrial-fibrillation visits, and digoxin is the agent for
exactly this situation: it slows the rate without depressing contractility, and it is what guidance
reaches for when the ejection fraction is low. Diltiazem is the only other rate-control drug ordered
at an atrial-fibrillation visit anywhere in the corpus -- these two orders -- so this is the outlier
following the rule the rest of the corpus already keeps.

Two passages in the same plans came with the diltiazem and go with it. PT000301's says "if
inadequate, consider adding IV metoprolol", which is a second rate-slowing drug stacked on the
first; it now says to discuss amiodarone with cardiology, which is the escalation that does not
double the atrioventricular block.

And one passage in PT000124's plan is wrong about a different drug. It reads "His chronic apixaban
therapy will be continued, and a point-of-care INR will be obtained aiming for a therapeutic range
of 2 to 3; if the INR is below 2, a short bridge with unfractionated heparin will be considered."
Apixaban is a direct oral anticoagulant. It has no INR target, no therapeutic range of 2 to 3 and
nothing to bridge; that sentence is about warfarin and arrived beside the wrong drug. What is
actually checked before and during apixaban is adherence and renal function, so that is what it now
says.

Usage:
    python src/sampling/let_rate_control_be_one_the_heart_allows.py [--dry-run]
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
COHORT_FILES: Dict[str, Tuple[str, str]] = {"main": ("patients.json", "emr.json"),
                                            "eval": ("patient_eval.json", "emr_eval.json")}

A_DRUG_A_FAILING_VENTRICLE_FORBIDS = "diltiazem"
THE_AGENT_A_FAILING_VENTRICLE_ALLOWS = "digoxin"
A_DOSE_OF_IT = 500.0
ITS_UNIT = "mcg"
ITS_ROUTE = "intravenous"
ITS_SCHEDULE = "once only"
# What the rest of the corpus already does at an atrial-fibrillation visit.
VISITS_ALREADY_GIVING_IT = 26
ORDERS_A_FAILING_VENTRICLE_FORBIDS = 2


class AsTheOrderReads(NamedTuple):
    """One rate-control order a failing ventricle forbids."""

    cohort: str
    mrn: str
    at: int


THE_ORDERS_THAT_MOVE: Tuple[AsTheOrderReads, ...] = (
    AsTheOrderReads("main", "PT000124", 21),
    AsTheOrderReads("main", "PT000301", 18),
)


class AsThePassageReads(NamedTuple):
    """One clause that came with the drug being withdrawn, or that names the wrong one."""

    cohort: str
    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_PASSAGE_READS: Tuple[AsThePassageReads, ...] = (
    AsThePassageReads(
        "main", "PT000124", 21, "plan",
        "I administered a single intravenous bolus of diltiazem 20 mg over two minutes and "
        "commenced a continuous infusion at 5 mg per hour, titrating to achieve a target "
        "heart rate of 80 to 100 bpm.",
        "I administered a single intravenous dose of digoxin 500 micrograms over ten minutes, "
        "which is the rate‑control agent an ejection fraction of 30 % allows, aiming for "
        "a heart rate of 80 to 100 bpm and avoiding a negative inotrope in a failing "
        "ventricle."),
    AsThePassageReads(
        "main", "PT000124", 21, "plan",
        "His chronic apixaban therapy will be continued, and a point‑of‑care INR will be "
        "obtained aiming for a therapeutic range of 2 to 3; if the INR is below 2, a short bridge "
        "with unfractionated heparin will be considered.",
        "His chronic apixaban therapy will be continued. Apixaban is a direct oral anticoagulant "
        "and has no INR to monitor, so what is checked instead is adherence to the twice‑daily "
        "dose and the renal function the dose depends on."),
    AsThePassageReads(
        "main", "PT000301", 18, "plan",
        "1. Rate control: start IV diltiazem infusion (0.25 mg bolus then 5 mg/hr "
        "continuous) with goal ventricular rate <100 bpm. Re‑assess in 30 min; if "
        "inadequate, consider adding IV metoprolol.",
        "1. Rate control: give digoxin 500 micrograms intravenously, which is what an ejection "
        "fraction of 32 % allows, with a goal ventricular rate <100 bpm. Re‑assess in "
        "30 min; if inadequate, discuss intravenous amiodarone with cardiology rather than "
        "adding a second rate‑slowing drug.",),
)


class AsTheHighlightReads(NamedTuple):
    """One medication highlight naming the drug the visit no longer gives."""

    cohort: str
    mrn: str
    at: int
    was: str
    instead: str


AS_THE_HIGHLIGHT_READS: Tuple[AsTheHighlightReads, ...] = (
    AsTheHighlightReads("main", "PT000124", 21,
                        "Intravenous rate-control agent (beta-blocker or calcium channel blocker)",
                        "IV digoxin"),
    AsTheHighlightReads("main", "PT000301", 18, "IV diltiazem infusion", "IV digoxin"),
)


def the_order_settled(encounters: Sequence[Dict[str, Any]], row: AsTheOrderReads) -> int:
    """Give one visit the rate-control agent its ventricle allows.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit.

    Returns:
        1 if the order moved, 0 if it already reads that way.
    """
    encounter = _the_visit(encounters, row.at)
    for order in (encounter or {}).get("medications") or ():
        if str(order.get("drug_name") or "").lower() != A_DRUG_A_FAILING_VENTRICLE_FORBIDS:
            continue
        order["drug_name"] = THE_AGENT_A_FAILING_VENTRICLE_ALLOWS
        order["dosage"] = A_DOSE_OF_IT
        order["dosage_unit"] = ITS_UNIT
        order["route"] = ITS_ROUTE
        order["frequency"] = ITS_SCHEDULE
        return 1
    return 0


def the_passage_settled(encounters: Sequence[Dict[str, Any]], row: AsThePassageReads) -> int:
    """Rewrite one clause.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The clause as it reads and as it should.

    Returns:
        1 if it moved, 0 if it already reads that way.
    """
    encounter = _the_visit(encounters, row.at)
    body = (encounter.get("note") or {}).get("note") or {} if encounter else {}
    written = body.get(row.field)
    if not isinstance(written, str) or row.instead in written:
        return 0
    if row.was not in written:
        msg = f"{row.mrn} visit {row.at} does not hold {row.was[:50]!r}"
        raise ValueError(msg)
    body[row.field] = written.replace(row.was, row.instead)
    return 1


def the_highlight_settled(patient: Dict[str, Any], row: AsTheHighlightReads) -> int:
    """Let the medication highlight name the agent the visit now gives.

    Args:
        patient: The patient, edited in place.
        row: The highlight as it reads and as it should.

    Returns:
        1 if it moved, 0 if it already reads that way.
    """
    planned = next((one for one in patient.get("expected_event_timeline") or ()
                    if one.get("event_index") == row.at), None)
    highlights = (planned.get("key_highlights") or {}).get("medication_highlights") if planned \
        else None
    if not isinstance(highlights, list) or row.was not in highlights:
        return 0
    highlights[highlights.index(row.was)] = row.instead
    return 1


def _the_visit(encounters: Sequence[Dict[str, Any]], at: int) -> Optional[Dict[str, Any]]:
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
    held = {str(one["mrn_no"]): one for one in patients}
    counted: Dict[str, int] = {}

    def tally(reason: str, how_many: int) -> None:
        counted[reason] = counted.get(reason, 0) + how_many

    for row in THE_ORDERS_THAT_MOVE:
        if row.cohort == cohort and row.mrn in emr:
            tally("a rate-control drug a failing ventricle forbids",
                  the_order_settled(emr[row.mrn], row))
    for row in AS_THE_PASSAGE_READS:
        if row.cohort == cohort and row.mrn in emr:
            tally("a clause that came with it", the_passage_settled(emr[row.mrn], row))
    for row in AS_THE_HIGHLIGHT_READS:
        if row.cohort == cohort and row.mrn in held:
            tally("a highlight naming it", the_highlight_settled(held[row.mrn], row))
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(patients_path, patients)
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let rate control in atrial fibrillation be a drug the ejection fraction allows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
