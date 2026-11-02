"""Let a precaution, a figure and an order belong to the drug the visit actually gives.

Nine things left behind by a drug that changed, or contradicted by the order beside them.

**Seven paracetamol courses carry an anti-inflammatory's precaution.** "Take with food to minimise
gastric irritation" is what you say about ibuprofen or diclofenac, which inhibit the prostaglandins
the gastric mucosa is protected by. Paracetamol does not, and none of these seven visits orders or
mentions an anti-inflammatory anywhere -- the advice is the residue of one that was replaced. Each
now carries the caution paracetamol does need, which is the ceiling on the daily total. EV000212's
is capped at three grams rather than four, because that record has almost no filtration left and its
own order is already 1000 mg three times a day.

The other gastric precautions at paracetamol visits were read and left. Almost all are "avoid
NSAIDs", which is correct and important advice in the chronic kidney disease, peptic ulcer disease,
hypertension and cirrhosis these patients have; one more is about taking penicillin with food, which
is reasonable; and one is conditional -- "give with food if stomach upset occurs" -- which claims
nothing about the drug.

**One of those seven also misquotes its own order.** EV000212's plan writes "paracetamol 400 mg oral
three times daily" where the order says 1000 mg. Four hundred milligrams is not a strength paracetamol
comes in, and the order is the side with the dispensable figure.

**A metformin prescribed subcutaneously as a basal insulin.** PT000125's visit 8 plans to "Intensify
insulin regimen -- start basal insulin (metformin 500 mg subcutaneously daily)". Metformin is an oral
biguanide and there is no subcutaneous form of it; the sentence is an insulin sentence with the wrong
drug in the bracket. It becomes insulin glargine at eight units, which is the basal insulin this
corpus gives and the dose it most often starts at, and the order the plan promised is written in
beside the rapid-acting one that was already there. The same visit orders metformin twice, identically,
and the duplicate goes.

**An antiretroviral chosen for a kidney, described as the one that kidney forbids.** PT000376's visit
20 starts abacavir, lamivudine and dolutegravir -- which is right, because its filtration rate at that
visit is 33 -- while its assessment says "Baseline renal function and electrolytes are within normal
limits, supporting safe initiation of tenofovir-based therapy" and its renal panel is indicated
"before initiating tenofovir-containing regimen". Both are the previous regimen's words, and the first
of them also calls a rate of 33 normal.

**A normal creatinine filed beside a chronic kidney disease.** PT000037's visit 1 carries an admission
screen reading 65 µmol/L and four serial renal panels reading 148, 144, 142 and 137, with a narrative
that says "elevated creatinine consistent with chronic kidney disease" and quotes "creatinine 144
µmol/L by day 5". The screen is the one figure the record contradicts, so it takes the 148 its first
renal panel reports.

Usage:
    python src/sampling/let_a_precaution_belong_to_the_drug_it_is_for.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.lab_values import outside_range

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, Tuple[str, str]] = {"main": ("patients.json", "emr.json"),
                                            "eval": ("patient_eval.json", "emr_eval.json")}

GASTRIC_PRECAUTIONS_AT_A_PARACETAMOL_VISIT = 10
OF_THOSE_WITH_NO_ANTI_INFLAMMATORY = 9
OF_THOSE_A_CLAIM_ABOUT_THE_DRUG = 7
A_BASAL_INSULIN = "insulin glargine"
A_STARTING_DOSE_OF_IT = 8.0


class AsThePassageReads(NamedTuple):
    """One clause belonging to a drug the visit does not give."""

    cohort: str
    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_PASSAGE_READS: Tuple[AsThePassageReads, ...] = (
    AsThePassageReads("main", "PT000143", 12, "plan",
                      ", take with food to minimise gastric irritation",
                      ", keeping the total below 4 g in twenty‑four hours"),
    AsThePassageReads("main", "PT000183", 23, "plan",
                      ", take with food to reduce gastric irritation",
                      ", keeping the total below 4 g in twenty‑four hours"),
    AsThePassageReads("main", "PT000185", 15, "plan",
                      "take with food to minimise gastric irritation",
                      "keep the total below 4 g in twenty‑four hours"),
    AsThePassageReads("eval", "EV000011", 7, "plan",
                      "with food to minimise gastric irritation",
                      "without exceeding 4 g in twenty‑four hours"),
    AsThePassageReads("eval", "EV000018", 16, "plan",
                      ", with food to minimise gastric irritation",
                      ", without exceeding 4 g in twenty‑four hours"),
    AsThePassageReads("eval", "EV000018", 21, "plan",
                      ", taking with food to minimise gastric irritation",
                      ", keeping the total below 4 g in twenty‑four hours"),
    AsThePassageReads("eval", "EV000212", 11, "plan",
                      "paracetamol 400 mg oral three times daily",
                      "paracetamol 1000 mg oral three times daily"),
    AsThePassageReads("eval", "EV000212", 11, "plan",
                      "with advice to take with food to minimise gastric irritation",
                      "keeping the total at 3 g in twenty‑four hours, which is what the "
                      "remaining filtration allows"),
    AsThePassageReads("main", "PT000125", 8, "plan",
                      "start basal insulin (metformin 500 mg subcutaneously daily)",
                      f"start basal insulin ({A_BASAL_INSULIN} {A_STARTING_DOSE_OF_IT:g} units "
                      "subcutaneously at night)"),
    AsThePassageReads("main", "PT000376", 20, "assessment",
                      "Baseline renal function and electrolytes are within normal limits, "
                      "supporting safe initiation of tenofovir‑based therapy.",
                      "The filtration rate of 33 mL/min/1.73m² rules out a "
                      "tenofovir‑based regimen, so an abacavir‑based one is started once "
                      "the electrolytes are confirmed stable."),
)


class AsTheIndicationReads(NamedTuple):
    """One panel asked for on account of a drug the visit does not give."""

    cohort: str
    mrn: str
    at: int
    panel: str
    was: str
    instead: str


AS_THE_INDICATION_READS: Tuple[AsTheIndicationReads, ...] = (
    AsTheIndicationReads(
        "main", "PT000376", 20, "Electrolytes and Renal Function",
        "Assess renal function and electrolytes before initiating "
        "tenofovir‑containing regimen",
        "Assess renal function and electrolytes before choosing an antiretroviral regimen"),
)


class AsTheFigureReads(NamedTuple):
    """One result the rest of its own visit contradicts."""

    cohort: str
    mrn: str
    at: int
    panel: str
    metric: str
    was: str
    instead: str


AS_THE_FIGURE_READS: Tuple[AsTheFigureReads, ...] = (
    AsTheFigureReads("main", "PT000037", 1, "Admission Screen", "Creatinine",
                     "65 umol/L", "148 umol/L"),
)


class AnOrderTheRecordOwes(NamedTuple):
    """The basal insulin a plan promises and does not order."""

    cohort: str
    mrn: str
    at: int
    order: Dict[str, Any]


THE_ORDERS_THE_RECORD_OWES: Tuple[AnOrderTheRecordOwes, ...] = (
    AnOrderTheRecordOwes("main", "PT000125", 8, {
        "drug_name": A_BASAL_INSULIN, "dosage": A_STARTING_DOSE_OF_IT, "dosage_unit": "units",
        "route": "subcutaneous", "frequency": "once daily", "duration": "indefinite",
        "adherence_status_verified": True}),
)


class ADuplicatedOrder(NamedTuple):
    """One drug ordered twice at the same dose in the same visit."""

    cohort: str
    mrn: str
    at: int
    drug: str


THE_DUPLICATED_ORDERS: Tuple[ADuplicatedOrder, ...] = (
    ADuplicatedOrder("main", "PT000125", 8, "metformin"),
)


def the_passage_settled(encounters: Sequence[Dict[str, Any]], row: AsThePassageReads) -> int:
    """Rewrite one clause.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The clause as it reads and as it should.

    Returns:
        1 if it moved, 0 if it already reads that way.
    """
    body = _the_body(encounters, row.at)
    written = body.get(row.field) if body else None
    if not isinstance(written, str) or row.instead in written:
        return 0
    if row.was not in written:
        msg = f"{row.mrn} visit {row.at} does not hold {row.was[:50]!r}"
        raise ValueError(msg)
    body[row.field] = written.replace(row.was, row.instead)
    return 1


def the_indication_settled(encounters: Sequence[Dict[str, Any]],
                           row: AsTheIndicationReads) -> int:
    """Rewrite why a panel was asked for.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The indication as it reads and as it should.

    Returns:
        How many panels moved.
    """
    encounter = _the_visit(encounters, row.at)
    settled = 0
    for panel in (encounter or {}).get("lab_results") or ():
        if str(panel.get("panel_name") or "") != row.panel:
            continue
        if str(panel.get("indication") or "") != row.was:
            continue
        panel["indication"] = row.instead
        settled += 1
    return settled


def the_figure_settled(encounters: Sequence[Dict[str, Any]], row: AsTheFigureReads) -> int:
    """Bring one result to what the rest of its visit reports.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The result as it reads and as it should.

    Returns:
        1 if it moved, 0 if it already reads that way.
    """
    encounter = _the_visit(encounters, row.at)
    for panel in (encounter or {}).get("lab_results") or ():
        if str(panel.get("panel_name") or "") != row.panel:
            continue
        for metric in panel.get("metrics") or ():
            if str(metric.get("name") or "") != row.metric:
                continue
            if str(metric.get("observed_value") or "") != row.was:
                return 0
            metric["observed_value"] = row.instead
            abnormal = outside_range(row.instead, metric.get("reference_range"))
            if abnormal is not None:
                metric["is_abnormal"] = abnormal
            return 1
    return 0


def the_owed_order_written(encounters: Sequence[Dict[str, Any]],
                           row: AnOrderTheRecordOwes) -> int:
    """Write in the order a plan promises.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit and the order it owes.

    Returns:
        1 if it was written, 0 if it is already there.
    """
    encounter = _the_visit(encounters, row.at)
    if encounter is None:
        return 0
    orders: List[Dict[str, Any]] = encounter.setdefault("medications", [])
    if any(str(one.get("drug_name") or "").lower() == row.order["drug_name"] for one in orders):
        return 0
    orders.append(dict(row.order))
    return 1


def the_duplicate_settled(encounters: Sequence[Dict[str, Any]], row: ADuplicatedOrder) -> int:
    """Take out a second order of the same drug at the same dose and schedule.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit and the drug.

    Returns:
        How many duplicates went.
    """
    encounter = _the_visit(encounters, row.at)
    orders: List[Dict[str, Any]] = (encounter or {}).get("medications") or []
    seen: Dict[Tuple[Any, Any], int] = {}
    settled = 0
    for order in list(orders):
        if str(order.get("drug_name") or "").lower() != row.drug:
            continue
        key = (order.get("dosage"), order.get("frequency"))
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:
            orders.remove(order)
            settled += 1
    return settled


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


def _the_body(encounters: Sequence[Dict[str, Any]], at: int) -> Optional[Dict[str, Any]]:
    """The written body of the note at one event index.

    Args:
        encounters: The record's whole chart.
        at: The event index.

    Returns:
        The note's fields, or `None` when the visit or its note is absent.
    """
    encounter = _the_visit(encounters, at)
    if not encounter:
        return None
    return (encounter.get("note") or {}).get("note") or {}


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

    for row in AS_THE_PASSAGE_READS:
        if row.cohort == cohort and row.mrn in emr:
            tally("a clause belonging to a drug the visit does not give",
                  the_passage_settled(emr[row.mrn], row))
    for row in AS_THE_INDICATION_READS:
        if row.cohort == cohort and row.mrn in emr:
            tally("a panel asked for on account of the wrong drug",
                  the_indication_settled(emr[row.mrn], row))
    for row in AS_THE_FIGURE_READS:
        if row.cohort == cohort and row.mrn in emr:
            tally("a result the rest of its visit contradicts",
                  the_figure_settled(emr[row.mrn], row))
    for row in THE_ORDERS_THE_RECORD_OWES:
        if row.cohort == cohort and row.mrn in emr:
            tally("an order the plan promised", the_owed_order_written(emr[row.mrn], row))
    for row in THE_DUPLICATED_ORDERS:
        if row.cohort == cohort and row.mrn in emr:
            tally("a second order of the same drug", the_duplicate_settled(emr[row.mrn], row))
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let a precaution, a figure and an order belong to the drug the visit gives."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
