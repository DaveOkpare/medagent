"""Stop a visit that states a pregnancy from ordering a drug the pregnancy forbids.

`let_the_order_respect_the_pregnancy_it_is_written_in` read the visits that code a pregnancy, and
the windows a stated gestation dates around them. Reading every visit that states a pregnancy in
its own note -- a gestation in weeks, "currently pregnant", an antenatal booking -- against the
drugs a pregnancy forbids finds three more records and one that the earlier pass left because its
weeks are never written.

    PT000371    tamoxifen 20 mg, in a breast cancer review at eight weeks by dates. The plan counsels
                "the teratogenic risk of tamoxifen in pregnancy and consider temporary suspension"
                two sentences after "continue tamoxifen", and the next visit is the ruptured ectopic
                the pregnancy ends in. The order is held and the plan says it restarts after
                delivery, as it already did for hydroxyurea in PT000355.
    PT000728    fluconazole 200 mg a day for fourteen days, for oral candidiasis at five weeks by
                dates. A pregnancy at that gestation is given a topical or non-absorbed azole, and
                this corpus writes exactly one: nystatin oral suspension 100000 IU four times daily
                for seven days, nine times. Her record is consistent with the pregnancy -- the
                header says she is breastfeeding thirteen months on -- so the drug moves.
    EV000046    hydroxyurea at four admissions that each say she is pregnant, and ibuprofen for a
                fracture in "a young pregnant woman". Her gestation is never written until the
                last visit, but a pregnancy that is stated is stated. Hydroxyurea is held with folic
                acid continuing, and the anti-inflammatory becomes the paracetamol a gram the
                earlier pass gives every other pregnant patient.
    PT000948    doxycycline 300 mg for cholera in a woman "who is eight weeks pregnant". Here the
                premise moves, not the drug: her header says she has never been pregnant, no other
                visit mentions one, the plan has no obstetric line at all, and the same sentence
                calls a 36-year-old bank officer a university student. One sentence of a template
                leaked into the note; it is cut back to the persona the record holds.

Measured and left, with the reason:

    PT000492    albendazole once, eight days after a term delivery. The note still says "antenatal
                clinic", but the delivery is the visit before it, and albendazole is not a
                first-trimester concern at any gestation after the first.
    PT000501    albendazole at 26 weeks for neurocysticercosis with papilloedema. Second trimester,
                and the visit's own plan defers it only until the pressure is controlled.
    EV000023    ibuprofen 400 mg as needed, with the plan itself limiting it to single doses in the
                first trimester and none from twenty weeks, which is the caution the corpus applies
                uniformly rather than a labelled contraindication.
    PT000011, EV000223
                dolutegravir in pregnancy is the preferred regimen, not a teratogen.
    PT000125, PT000028, PT000444, PT000502
                postpartum visits and puerperal sepsis, where the pregnancy has ended.
    EV000390    misoprostol for an incomplete miscarriage, which is what it is for.

A held or swapped order is not one field. The plan names the drug it gave, the planned summary and
its medication highlights name it again, and each is moved with the order.

Usage:
    python src/sampling/let_an_order_answer_to_the_gestation_its_note_states.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from sampling.follow_into_the_pilot_extract import follow_into_the_pilot_extract
from sampling.let_the_moved_note_read_as_one_record import the_passage_settled

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}


class AsTheOrderIsHeld(NamedTuple):
    """One order taken off a visit for the pregnancy, the rest of the regimen staying."""

    mrn: str
    index: int
    drug: str


class AsTheOrderIsSwapped(NamedTuple):
    """One order replaced by what a pregnancy allows, written whole in the corpus's own idiom."""

    mrn: str
    index: int
    was: str
    drug: str
    dosage: float
    unit: str
    route: str
    frequency: str
    duration: str


class AsThePassageShouldRead(NamedTuple):
    """One passage of a visit's note, and what it should read once the order or premise moves."""

    mrn: str
    index: int
    field: str
    was: str
    instead: str


class AsTheTimelineShouldRead(NamedTuple):
    """One planned summary or one medication highlight, and what it should read.

    A highlight that `instead` empties is dropped from its list.
    """

    mrn: str
    index: int
    field: str
    was: str
    instead: str


SUMMARY_FIELD = "encounter_summary"
HIGHLIGHT_FIELD = "medication_highlights"
HELD_FOR_THE_PREGNANCY = "held for the pregnancy"

AS_THE_ORDER_IS_HELD: Tuple[AsTheOrderIsHeld, ...] = (
    AsTheOrderIsHeld("PT000371", 20, "tamoxifen"),
    AsTheOrderIsHeld("EV000046", 2, "hydroxyurea"),
    AsTheOrderIsHeld("EV000046", 4, "hydroxyurea"),
    AsTheOrderIsHeld("EV000046", 5, "hydroxyurea"),
    AsTheOrderIsHeld("EV000046", 10, "hydroxyurea"),
)

# Nystatin is written once in this corpus, nine times over, and paracetamol a gram on the schedule
# the order it replaces was written on is what the earlier pass gives every other pregnancy.
AS_THE_ORDER_IS_SWAPPED: Tuple[AsTheOrderIsSwapped, ...] = (
    AsTheOrderIsSwapped("PT000728", 1, "fluconazole", "nystatin oral suspension", 100000.0, "IU",
                        "oral", "four times daily", "7 days"),
    AsTheOrderIsSwapped("EV000046", 8, "ibuprofen", "paracetamol", 1000.0, "mg", "oral",
                        "three times daily", "5 days"),
)

AS_THE_PASSAGE_SHOULD_READ: Tuple[AsThePassageShouldRead, ...] = (
    AsThePassageShouldRead(
        "PT000371", 20, "plan",
        "continue tamoxifen 20 mg oral once daily as prescribed, but arrange urgent "
        "multidisciplinary review (oncology, obstetrics) to discuss the teratogenic risk of "
        "tamoxifen in pregnancy and consider temporary suspension.",
        "hold tamoxifen from today because of the pregnancy, and arrange urgent multidisciplinary "
        "review (oncology, obstetrics) to plan its restart after delivery."),
    AsThePassageShouldRead(
        "PT000728", 1, "plan",
        "and fluconazole 200 mg once daily for a 14-day course to treat oral candidiasis.",
        "and nystatin oral suspension 100000 IU four times daily for 7 days to treat oral "
        "candidiasis, a non-absorbed antifungal that a pregnancy allows."),
    AsThePassageShouldRead(
        "PT000948", 1, "subjective",
        "a 36-year-old university student who is eight weeks pregnant, presented",
        "a 36-year-old bank officer, presented"),
    AsThePassageShouldRead(
        "EV000046", 2, "plan",
        "Continue hydroxyurea 1000 mg PO daily (long-term) and folic acid 5 mg PO daily "
        "(indefinite).",
        "Hydroxyurea is held for the pregnancy and restarts after delivery and breastfeeding; "
        "continue folic acid 5 mg PO daily (indefinite)."),
    AsThePassageShouldRead(
        "EV000046", 4, "plan",
        "continue hydroxyurea 1000 mg PO daily and folic acid 5 mg PO daily.",
        "hydroxyurea is held for the pregnancy and restarts after delivery and breastfeeding; "
        "continue folic acid 5 mg PO daily."),
    AsThePassageShouldRead(
        "EV000046", 5, "plan",
        "Hydroxyurea 1000 mg PO once daily, long-term disease-modifying therapy.",
        "Hydroxyurea is held for the pregnancy and restarts after delivery and breastfeeding."),
    AsThePassageShouldRead(
        "EV000046", 8, "plan",
        "ibuprofen 400 mg orally three times daily for five days was prescribed for analgesic and "
        "anti-inflammatory effect.",
        "paracetamol 1 g orally three times daily for five days was prescribed for analgesia, an "
        "anti-inflammatory being avoided in pregnancy."),
    AsThePassageShouldRead(
        "EV000046", 10, "plan",
        "and hydroxyurea 1000 mg once daily will be maintained as long-term disease-modifying "
        "therapy.",
        "while hydroxyurea is held for the pregnancy and restarts after delivery and "
        "breastfeeding."),
)

AS_THE_TIMELINE_SHOULD_READ: Tuple[AsTheTimelineShouldRead, ...] = (
    AsTheTimelineShouldRead(
        "PT000371", 20, SUMMARY_FIELD, "continue tamoxifen for 5-10 years,",
        "tamoxifen held for the pregnancy and restarted after delivery,"),
    AsTheTimelineShouldRead("PT000371", 20, HIGHLIGHT_FIELD, "tamoxifen 20 mg once daily", ""),
    AsTheTimelineShouldRead("PT000728", 1, HIGHLIGHT_FIELD, "fluconazole 200 mg once daily",
                            "nystatin oral suspension 100000 IU four times daily"),
    AsTheTimelineShouldRead("EV000046", 2, SUMMARY_FIELD, "continue hydroxyurea.",
                            f"hydroxyurea {HELD_FOR_THE_PREGNANCY}."),
    AsTheTimelineShouldRead("EV000046", 2, HIGHLIGHT_FIELD, "hydroxyurea 1000 mg once daily", ""),
    AsTheTimelineShouldRead("EV000046", 4, SUMMARY_FIELD, "continue hydroxyurea.",
                            f"hydroxyurea {HELD_FOR_THE_PREGNANCY}."),
    AsTheTimelineShouldRead("EV000046", 4, HIGHLIGHT_FIELD, "hydroxyurea 1000 mg once daily", ""),
    AsTheTimelineShouldRead("EV000046", 5, HIGHLIGHT_FIELD, "hydroxyurea 1000 mg once daily", ""),
    AsTheTimelineShouldRead("EV000046", 8, HIGHLIGHT_FIELD, "ibuprofen 400 mg three times daily",
                            "paracetamol 1000 mg three times daily"),
    AsTheTimelineShouldRead("EV000046", 10, SUMMARY_FIELD, "continue hydroxyurea.",
                            f"hydroxyurea {HELD_FOR_THE_PREGNANCY}."),
    AsTheTimelineShouldRead("EV000046", 10, HIGHLIGHT_FIELD, "hydroxyurea 1000 mg once daily", ""),
)

# What was measured, so that a test can hold the corpus to it.
VISITS_STATING_A_PREGNANCY_AND_ORDERING_A_FORBIDDEN_DRUG = 8
ORDERS_HELD = 5
ORDERS_SWAPPED = 2
PREMISES_MOVED = 1
RECORDS_THEY_SIT_IN = 4


def the_visit_at(visits: List[Dict[str, Any]], index: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with.

    Args:
        visits: The chart.
        index: The visit's event index, which is not its position in the list.

    Returns:
        The visit, or `None` where the chart holds none with that index.
    """
    return next((visit for visit in visits
                 if (visit.get("metadata") or {}).get("event_index") == index), None)


def the_planned_entry(patient: Dict[str, Any], index: int) -> Optional[Dict[str, Any]]:
    """One entry of a patient's planned timeline, found by its event index.

    Args:
        patient: The patient.
        index: The visit's event index.

    Returns:
        The entry, or `None`.
    """
    return next((entry for entry in patient.get("expected_event_timeline") or []
                 if entry.get("event_index") == index), None)


def the_order_held(visit: Dict[str, Any], row: AsTheOrderIsHeld) -> bool:
    """Take one order off a visit, leaving the rest of the regimen where it is.

    Args:
        visit: The visit, changed in place.
        row: The drug to hold.

    Returns:
        Whether an order was removed, which is `False` once it is already gone.
    """
    orders = visit.get("medications") or []
    kept = [order for order in orders
            if str(order.get("drug_name") or "").lower() != row.drug.lower()]
    visit["medications"] = kept
    return len(kept) != len(orders)


def the_order_swapped(visit: Dict[str, Any], row: AsTheOrderIsSwapped) -> bool:
    """Write what a pregnancy allows over the order it forbids, in place.

    Args:
        visit: The visit, changed in place.
        row: The drug to replace and the order to write.

    Returns:
        Whether an order was replaced, which is `False` once it already reads the new one.
    """
    for order in visit.get("medications") or []:
        if str(order.get("drug_name") or "").lower() != row.was.lower():
            continue
        order.update({"drug_name": row.drug, "dosage": row.dosage, "dosage_unit": row.unit,
                      "route": row.route, "frequency": row.frequency, "duration": row.duration})
        return True
    return False


def the_passage_of(visit: Dict[str, Any], row: AsThePassageShouldRead) -> bool:
    """Rewrite one passage of a visit's note, in place.

    Args:
        visit: The visit.
        row: The field, the passage to replace and what it should read.

    Returns:
        Whether the field changed, which is `False` once it already reads as wanted.
    """
    holder = (visit.get("note") or {}).get("note") or {}
    written = holder.get(row.field)
    if not isinstance(written, str):
        return False
    settled = the_passage_settled(written, row.was, row.instead)
    holder[row.field] = settled
    return settled != written


def the_timeline_of(entry: Dict[str, Any], row: AsTheTimelineShouldRead) -> bool:
    """Rewrite one summary or one medication highlight of a planned visit, in place.

    Args:
        entry: The planned visit.
        row: The field, the text to replace and what it should read.

    Returns:
        Whether anything changed.
    """
    if row.field == SUMMARY_FIELD:
        written = str(entry.get(SUMMARY_FIELD) or "")
        settled = written.replace(row.was, row.instead)
        entry[SUMMARY_FIELD] = settled
        return settled != written
    highlights = (entry.get("key_highlights") or {}).get(row.field) or []
    settled = [row.instead if text == row.was else text for text in highlights]
    settled = [text for text in settled if text]
    entry["key_highlights"][row.field] = settled
    return settled != highlights


def _the_chart_settled(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> Dict[str, int]:
    """Apply every row that names this patient to the visits it names, counting what changed."""
    mrn = patient["mrn_no"]
    counted = {"orders held": 0, "orders swapped": 0, "passages": 0, "planned entries": 0}
    for row in (r for r in AS_THE_ORDER_IS_HELD if r.mrn == mrn):
        visit = the_visit_at(visits, row.index)
        counted["orders held"] += bool(visit and the_order_held(visit, row))
    for row in (r for r in AS_THE_ORDER_IS_SWAPPED if r.mrn == mrn):
        visit = the_visit_at(visits, row.index)
        counted["orders swapped"] += bool(visit and the_order_swapped(visit, row))
    for row in (r for r in AS_THE_PASSAGE_SHOULD_READ if r.mrn == mrn):
        visit = the_visit_at(visits, row.index)
        counted["passages"] += bool(visit and the_passage_of(visit, row))
    for row in (r for r in AS_THE_TIMELINE_SHOULD_READ if r.mrn == mrn):
        entry = the_planned_entry(patient, row.index)
        counted["planned entries"] += bool(entry and the_timeline_of(entry, row))
    return counted


def the_rows_unplaced(patients: List[Dict[str, Any]], charts: Dict[str, Any]) -> List[str]:
    """Name every row whose visit, or whose text, is nowhere in the cohort it belongs to.

    A row that matches neither the text it replaces nor the text it writes is anchored on words
    the record no longer holds, and would be skipped silently.

    Args:
        patients: One cohort's patients.
        charts: The same cohort's charts, by record number.

    Returns:
        One description per unplaced row.
    """
    by_record = {patient["mrn_no"]: patient for patient in patients}
    unplaced = []
    for row in AS_THE_PASSAGE_SHOULD_READ:
        if row.mrn not in by_record:
            continue
        visit = the_visit_at(charts.get(row.mrn) or [], row.index)
        written = str((((visit or {}).get("note") or {}).get("note") or {}).get(row.field) or "")
        if the_passage_settled(written, row.was, row.instead) == written and \
                row.instead not in written:
            unplaced.append(f"{row.mrn} visit {row.index} {row.field}")
    return unplaced


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort, refusing a roster row that finds nothing to anchor on."""
    patients_file, chart_file = COHORT_FILES[cohort]
    patients = read(DATA_DIR / patients_file)
    charts = read(DATA_DIR / chart_file)
    unplaced = the_rows_unplaced(patients, charts)
    if unplaced:
        msg = f"Rows with no passage to anchor on: {unplaced}"
        raise ValueError(msg)
    totals: Dict[str, int] = {}
    for patient in patients:
        for kind, count in _the_chart_settled(patient, charts.get(patient["mrn_no"]) or []).items():
            totals[kind] = totals.get(kind, 0) + count
    if not dry_run:
        write(DATA_DIR / chart_file, charts)
        write(DATA_DIR / patients_file, patients)
    return totals


def the_extract_settled(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> int:
    """Settle one record of the pilot extract, which holds only the visits a session cites.

    Args:
        patient: The extract's copy of the patient.
        visits: The visits it holds.

    Returns:
        How many things changed.
    """
    return sum(_the_chart_settled(patient, visits).values())


def main() -> None:
    """Stop a visit that states a pregnancy from ordering a drug the pregnancy forbids."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    report: Dict[str, Any] = {cohort: _cohort(cohort, arguments.dry_run)
                              for cohort in COHORT_FILES}
    report["pilot extract"] = follow_into_the_pilot_extract(the_extract_settled,
                                                            arguments.dry_run)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
