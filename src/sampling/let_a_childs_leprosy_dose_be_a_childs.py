"""Let a young child's leprosy treatment be dosed at the band WHO writes for that age.

Fifteen leprosy diagnoses sit in fourteen records, and the corpus bands their multidrug therapy by
age almost correctly. Every adult gets rifampicin 600 mg monthly with dapsone 100 mg daily, which is
the regimen for fifteen and over. Three of the fifteen are children, and all three get rifampicin
450 mg monthly with dapsone 50 mg daily, which is the band for ten to fourteen years.

For one of the three that is right: PT000308 is twelve and weighs 45 kg. The other two are not in
that band at all. PT000292 is seven and weighs 15.7 kg; PT000327 is four and weighs 16.8 kg. Under
ten years, or under forty kilograms, WHO doses the regimen by weight -- rifampicin 10 mg/kg monthly,
dapsone 2 mg/kg daily, and clofazimine 50 mg twice weekly with 100 mg supervised monthly rather than
50 mg every day. Both children are taking between two and three times the rifampicin and twice the
dapsone their weight calls for, for twelve months.

So six orders move to the figures their own weight gives, rounded to what is dispensable: rifampicin
150 mg from the capsule, dapsone 25 mg as half a tablet, and the clofazimine onto its twice-weekly
schedule, which this corpus's closed set of frequencies writes as "on scheduled days". Five passages
recite the doses and follow: PT000327's plan lists all three, and PT000292's discharge summary gives
them twice, once in the course narrative and once in the plan it goes home on.

Nothing else about these two visits is wrong, and two readings of them were refuted on the way.
Leprosy at four is rare but real -- child cases are the marker of continuing transmission, and
PT000327's own note is a textbook presentation, with a four-month history, more than five
hypopigmented anaesthetic patches, thickened tender ulnar nerves and household contact screening, so
the diagnosis stays. And the acuity both carry, "Chronic - Acute Decompensation / Exacerbation", is
not a per-record fault either: eleven of the fifteen leprosy visits use it, adult first
presentations among them, so it is how this corpus files leprosy.

Usage:
    python src/sampling/let_a_childs_leprosy_dose_be_a_childs.py [--dry-run]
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

# Below this age WHO doses the regimen by weight rather than by band.
THE_BAND_RUNS_FROM = 10
A_RIFAMPICIN_FOR_A_SMALL_CHILD = 150.0
A_DAPSONE_FOR_A_SMALL_CHILD = 25.0
A_CLOFAZIMINE_TWICE_A_WEEK = 50.0
TWICE_WEEKLY = "on scheduled days"
LEPROSY_DIAGNOSES = 15
OF_THOSE_IN_A_CHILD = 3
OF_THOSE_BELOW_THE_BAND = 2


class AsTheOrderReads(NamedTuple):
    """One multidrug-therapy order written at a band above the child's age."""

    cohort: str
    mrn: str
    at: int
    drug: str
    was: float
    instead: float
    frequency: str


AS_THE_ORDER_READS: Tuple[AsTheOrderReads, ...] = (
    AsTheOrderReads("main", "PT000292", 2, "rifampicin", 450.0, A_RIFAMPICIN_FOR_A_SMALL_CHILD,
                    "once monthly"),
    AsTheOrderReads("main", "PT000292", 2, "dapsone", 50.0, A_DAPSONE_FOR_A_SMALL_CHILD,
                    "once daily"),
    AsTheOrderReads("main", "PT000292", 2, "clofazimine", 50.0, A_CLOFAZIMINE_TWICE_A_WEEK,
                    TWICE_WEEKLY),
    AsTheOrderReads("main", "PT000327", 2, "rifampicin", 450.0, A_RIFAMPICIN_FOR_A_SMALL_CHILD,
                    "once monthly"),
    AsTheOrderReads("main", "PT000327", 2, "dapsone", 50.0, A_DAPSONE_FOR_A_SMALL_CHILD,
                    "once daily"),
    AsTheOrderReads("main", "PT000327", 2, "clofazimine", 50.0, A_CLOFAZIMINE_TWICE_A_WEEK,
                    TWICE_WEEKLY),
)


class AsThePassageReads(NamedTuple):
    """One passage reciting the regimen the order no longer runs."""

    cohort: str
    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_PASSAGE_READS: Tuple[AsThePassageReads, ...] = (
    AsThePassageReads(
        "main", "PT000292", 2, "hospital_course_narrative",
        "with supervised monthly rifampicin 450 mg and daily dapsone 50 mg, "
        "clofazimine 50 mg daily",
        "with supervised monthly rifampicin 150 mg and daily dapsone 25 mg, "
        "clofazimine 50 mg twice weekly, each dosed to her weight"),
    AsThePassageReads(
        "main", "PT000292", 2, "post_discharge_plan",
        "(rifampicin 450 mg monthly supervised, dapsone 50 mg daily, "
        "clofazimine 50 mg daily)",
        "(rifampicin 150 mg monthly supervised, dapsone 25 mg daily, "
        "clofazimine 50 mg twice weekly, dosed to her weight)"),
    AsThePassageReads(
        "main", "PT000327", 2, "plan",
        "1. Rifampicin 450 mg oral, once monthly, supervised for 12 months (MDT).",
        "1. Rifampicin 150 mg oral (10 mg/kg), once monthly, supervised for "
        "12 months (MDT)."),
    AsThePassageReads(
        "main", "PT000327", 2, "plan",
        "2. Clofazimine 50 mg oral, once daily for 12 months plus 300 mg "
        "supervised monthly.",
        "2. Clofazimine 50 mg oral, twice weekly for 12 months plus 100 mg "
        "supervised monthly."),
    AsThePassageReads(
        "main", "PT000327", 2, "plan",
        "3. Dapsone 50 mg oral, once daily for 12 months.",
        "3. Dapsone 25 mg oral (2 mg/kg), once daily for 12 months."),
)


class AsTheHighlightReads(NamedTuple):
    """One medication highlight reciting the dose its order no longer runs at."""

    cohort: str
    mrn: str
    at: int
    was: str
    instead: str


# `let_a_highlight_state_the_schedule_its_order_runs_on` brings a highlight to its order's
# schedule and leaves the dose alone, so the figures are moved here.
AS_THE_HIGHLIGHT_READS: Tuple[AsTheHighlightReads, ...] = (
    AsTheHighlightReads("main", "PT000292", 2, "rifampicin 450 mg once monthly",
                        "rifampicin 150 mg once monthly"),
    AsTheHighlightReads("main", "PT000292", 2, "dapsone 50 mg once daily",
                        "dapsone 25 mg once daily"),
    AsTheHighlightReads("main", "PT000327", 2, "rifampicin 450 mg once monthly",
                        "rifampicin 150 mg once monthly"),
    AsTheHighlightReads("main", "PT000327", 2, "dapsone 50 mg once daily",
                        "dapsone 25 mg once daily"),
)


def the_highlight_settled(patient: Dict[str, Any], row: AsTheHighlightReads) -> int:
    """Bring one medication highlight to the dose the child's weight gives.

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


def the_order_settled(encounters: Sequence[Dict[str, Any]], row: AsTheOrderReads) -> int:
    """Bring one order to the dose and schedule the child's weight gives.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The order as it reads and as it should.

    Returns:
        1 if it moved, 0 if it already reads that way.
    """
    encounter = _the_visit(encounters, row.at)
    for order in (encounter or {}).get("medications") or ():
        if str(order.get("drug_name") or "").lower() != row.drug:
            continue
        # The clofazimine keeps its fifty milligrams and moves only onto its twice-weekly
        # schedule, so the dose alone cannot say whether this order has already been settled.
        if (order.get("dosage"), order.get("frequency")) == (row.instead, row.frequency):
            return 0
        if order.get("dosage") != row.was:
            return 0
        order["dosage"] = row.instead
        order["frequency"] = row.frequency
        return 1
    return 0


def the_passage_settled(encounters: Sequence[Dict[str, Any]], row: AsThePassageReads) -> int:
    """Rewrite one passage reciting the regimen.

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
    held = {str(one["mrn_no"]): one for one in patients}
    counted: Dict[str, int] = {}

    def tally(reason: str, how_many: int) -> None:
        counted[reason] = counted.get(reason, 0) + how_many

    for row in AS_THE_ORDER_READS:
        if row.cohort == cohort and row.mrn in emr:
            tally("an order at a band above the child's age", the_order_settled(emr[row.mrn], row))
    for row in AS_THE_PASSAGE_READS:
        if row.cohort == cohort and row.mrn in emr:
            tally("a passage reciting the regimen", the_passage_settled(emr[row.mrn], row))
    for row in AS_THE_HIGHLIGHT_READS:
        if row.cohort == cohort and row.mrn in held:
            tally("a highlight reciting the dose", the_highlight_settled(held[row.mrn], row))
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(patients_path, patients)
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let a young child's leprosy treatment be dosed at the band WHO writes for that age."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
