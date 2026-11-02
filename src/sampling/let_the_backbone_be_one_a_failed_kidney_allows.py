"""Let the antiretroviral backbone be one a failed kidney allows.

Twenty-five orders across six records give tenofovir alafenamide to a patient whose own panel puts
the filtration rate under fifteen. The alafenamide form is the renal-sparing one and is licensed
down to fifteen; below that it is not recommended, and these six records sit at 7 to 13 for years
at a time -- PT000054 for twelve visits, PT000013 for eight.

For three of the six the answer is abacavir, which the kidney does not clear and which needs no
adjustment at any clearance. It pairs with the lamivudine those records already take, so the
backbone becomes abacavir and lamivudine, which is what a programme gives a patient at this level
of function. The corpus already orders abacavir twenty-three times elsewhere, so nothing new is
introduced. Eleven orders move, with the nine passages and two highlights that recite them.

Abacavir has one precondition the other backbones do not: a hypersensitivity reaction tied to
HLA-B*5701, which has to be excluded before the first dose. Each of the three records says so
once, at the visit the switch is made, because a record that starts abacavir without that line is
making a different mistake from the one being corrected.

The substitution is computed rather than listed, because it is the same in every instance: the
order's drug and dose, the same two words wherever the prose or a highlight recites the regimen,
and the combination tablet's name where a plan still writes the three drugs as one. Only the HLA
line is written by hand, once per record.

The other three keep their tenofovir, and this is the more important half of the reading.
Tenofovir is also the treatment for hepatitis B, and abacavir has no activity against it at all.
PT000082 and PT000295 carry a chronic hepatitis B on their problem lists and no HIV, so their
tenofovir is the hepatitis treatment, and PT000295's own discharge plan says "do not discontinue
tenofovir abruptly" -- the flare that follows withdrawal in a carrier is what that sentence is
about. PT000054 is HIV positive and also HBsAg positive with an HBV DNA of 1,800 IU/mL and a
Child-Pugh C cirrhosis secondary to it; her tenofovir is treating both infections. Switching any
of the three would have replaced one guideline problem with a worse clinical one. For a carrier in
renal impairment the alafenamide form is in any case the one hepatitis B guidance prefers.

What this pass does not touch. The lamivudine beside it is already at the dose the ladder gives,
and the efavirenz and dolutegravir beside that need no adjustment at any clearance. Nor does it
reach the records between fifteen and thirty: the alafenamide form is licensed there and is the
right choice there, which is why `let_a_dose_be_one_the_kidney_can_clear` moves the analogue in
those records and leaves this one alone.

Usage:
    python src/sampling/let_the_backbone_be_one_a_failed_kidney_allows.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_a_dose_be_one_the_kidney_can_clear import A_GAP, the_filtration_rate_at

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, Tuple[str, str]] = {"main": ("patients.json", "emr.json"),
                                            "eval": ("patient_eval.json", "emr_eval.json")}

# Below this clearance the alafenamide form is no longer recommended. Its label withholds it from
# anyone under thirty who is not on chronic haemodialysis; this pass first used fifteen, which is a
# figure from particular single-tablet studies rather than the drug's own licence, and that left six
# records on it at rates of sixteen to twenty-nine.
THE_ALAFENAMIDE_IS_WITHDRAWN_UNDER = 30.0
THE_DRUG_A_FAILED_KIDNEY_ALLOWS = "abacavir"
A_DOSE_OF_IT = 600.0
A_DOSE_OF_THE_ALAFENAMIDE = 25.0
IT_IS_THE_ALAFENAMIDE_ALONE = re.compile(r"^tenofovir alafenamide$", re.IGNORECASE)
A_DOSE_IN_MILLIGRAMS = re.compile(r"^mg$", re.IGNORECASE)
# How the prose writes it: with its dose, without, or as one of three drugs in a combination.
AS_THE_ALAFENAMIDE_IS_DOSED = re.compile(
    rf"\b(tenofovir)({A_GAP}+)alafenamide({A_GAP}+){A_DOSE_OF_THE_ALAFENAMIDE:g}({A_GAP}*)mg\b",
    re.IGNORECASE)
AS_THE_ALAFENAMIDE_IS_NAMED = re.compile(rf"\b(tenofovir)({A_GAP}+)alafenamide\b", re.IGNORECASE)
# Tenofovir is also the treatment for hepatitis B, and abacavir has no activity against it.
# Stopping it in a carrier risks a hepatitis flare, which one of these records warns about in as
# many words -- "do not discontinue tenofovir abruptly". A record that carries the virus keeps the
# drug, and the alafenamide form is in any case the one hepatitis B guidance prefers in renal
# impairment.
IT_CARRIES_HEPATITIS_B = re.compile(r"hepatitis\s*b\b|HBsAg|\bHBV\b", re.IGNORECASE)


class AsTheScreenReads(NamedTuple):
    """The hypersensitivity screen a record owes once it starts abacavir."""

    cohort: str
    mrn: str
    at: int
    field: str
    after: str
    screen: str


AS_THE_SCREEN_READS: Tuple[AsTheScreenReads, ...] = (
    AsTheScreenReads(
        "main", "PT000013", 6, "plan",
        "The next outpatient review is scheduled for three months from now.",
        " HLA-B*5701 was negative, so the tenofovir is exchanged for abacavir 600 mg daily, "
        "which the kidney does not clear."),
    AsTheScreenReads(
        "main", "PT000682", 1, "post_discharge_plan",
        "reinforce adherence",
        " (HLA-B*5701 negative, so abacavir rather than tenofovir at this filtration rate)"),
    AsTheScreenReads(
        "main", "PT000768", 1, "plan",
        "\u2022 Re\u2011evaluate need for antifungal coverage if clinical picture evolves.",
        " HLA-B*5701 was negative, so the tenofovir is exchanged for abacavir 600 mg daily at "
        "this level of kidney function."),
    # The four records the licence's own threshold of thirty reaches, each at the visit its
    # filtration rate first falls below it.
    AsTheScreenReads(
        "main", "PT000167", 4, "plan",
        "8. Handover to next shift: patient stable, BP elevated \u2013 ensure BP re\u2011checked "
        "before discharge; ensure repeat labs ordered and referral placed.",
        " HLA-B*5701 was negative, so the tenofovir is exchanged for abacavir 600 mg "
        "daily, which the kidney does not clear."),
    AsTheScreenReads(
        "main", "PT000316", 5, "plan",
        "\u2022 Provide contact number for any concerns between visits.",
        " HLA-B*5701 was negative, so the tenofovir is exchanged for abacavir 600 mg "
        "daily at this filtration rate."),
    AsTheScreenReads(
        "main", "PT000260", 5, "plan",
        "Advise patient to return sooner if she develops worsening oedema, new urinary symptoms, "
        "a marked rise in blood pressure, fever, or any concerning symptoms.",
        " HLA-B*5701 was negative, so the tenofovir is exchanged for abacavir 600 mg "
        "daily, which needs no adjustment at this clearance."),
    AsTheScreenReads(
        "main", "PT000296", 5, "plan",
        "Handed over to next shift nurse with summary of vitals, medication administration "
        "record, and patient education points.",
        " HLA-B*5701 was negative, so the tenofovir is exchanged for abacavir 600 mg "
        "daily at this filtration rate."),
)




class AsTheRecitalReads(NamedTuple):
    """One passage reciting a backbone the visit it sits in no longer orders."""

    cohort: str
    mrn: str
    at: int
    field: str
    was: str
    instead: str


# The prose rule above matches "tenofovir alafenamide" as two words, and these fourteen write it
# as "Tenofovir 300 mg", "Tenofovir 25 mg", "Tenofovir/Lamivudine/Efavirenz" or bare, so each is
# named. Two counselling clauses name what the drug that replaced it is counselled for instead.
# PT000316's visit 13 keeps "drug-induced nephrotoxicity (tenofovir)" in its differential, because
# a kidney still falling eight visits after the drug stopped is a question about the drug it was on.
AS_THE_RECITAL_READS: Tuple[AsTheRecitalReads, ...] = (
    AsTheRecitalReads("main", "PT000167", 15, "assessment",
                      "(Tenofovir/Lamivudine/Efavirenz)",
                      "(Abacavir/Lamivudine/Efavirenz)"),
    AsTheRecitalReads("main", "PT000167", 15, "plan",
                      "Tenofovir 300\u202fmg PO daily, Lamivudine 100\u202fmg PO daily",
                      "Abacavir 600\u202fmg PO daily, Lamivudine 100\u202fmg PO daily"),
    AsTheRecitalReads("main", "PT000167", 20, "plan",
                      "Tenofovir 300 mg and Lamivudine 100 mg PO daily as separate tablets",
                      "Abacavir 600 mg and Lamivudine 100 mg PO daily as separate tablets"),
    AsTheRecitalReads("main", "PT000167", 21, "plan",
                      "(Tenofovir/Lamivudine/Efavirenz)",
                      "(Abacavir/Lamivudine/Efavirenz)"),
    AsTheRecitalReads("main", "PT000167", 27, "assessment",
                      "tenofovir/lamivudine/efavirenz regimen",
                      "abacavir/lamivudine/efavirenz regimen"),
    AsTheRecitalReads("main", "PT000167", 30, "plan",
                      "Tenofovir 300 mg and Lamivudine 100 mg PO daily as separate tablets",
                      "Abacavir 600 mg and Lamivudine 100 mg PO daily as separate tablets"),
    AsTheRecitalReads("main", "PT000260", 19, "plan",
                      "(tenofovir, lamivudine, dolutegravir)",
                      "(abacavir, lamivudine, dolutegravir)"),
    AsTheRecitalReads("main", "PT000260", 21, "plan",
                      "renal toxicity from tenofovir",
                      "a hypersensitivity reaction to abacavir"),
    AsTheRecitalReads("main", "PT000316", 12, "plan",
                      "Tenofovir 25 mg PO daily, Lamivudine 100\u202fmg PO daily",
                      "Abacavir 600 mg PO daily, Lamivudine 100\u202fmg PO daily"),
    AsTheRecitalReads("main", "PT000316", 13, "plan",
                      "consider adjusting tenofovir dose",
                      "consider a nephrology referral"),
    AsTheRecitalReads("main", "PT000316", 16, "plan",
                      "(tenofovir/lamivudine/dolutegravir)",
                      "(abacavir/lamivudine/dolutegravir)"),
    AsTheRecitalReads("main", "PT000768", 1, "plan",
                      "(Tenofovir 25 mg, Lamivudine 50\u202fmg, Efavirenz 600\u202fmg once daily)",
                      "(Abacavir 600 mg, Lamivudine 50\u202fmg, Efavirenz 600\u202fmg once daily)"),
    AsTheRecitalReads("eval", "EV000060", 22, "assessment",
                      "tenofovir/lamivudine/dolutegravir",
                      "abacavir/lamivudine/dolutegravir"),
    AsTheRecitalReads("eval", "EV000060", 22, "plan",
                      "tenofovir/lamivudine/dolutegravir 300\u202fmg orally once daily",
                      "abacavir/lamivudine/dolutegravir orally once daily"),
)


def the_recital_settled(encounters, row) -> int:
    """Let one passage name the backbone its visit now orders.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The passage as it reads and as it should.

    Returns:
        1 if it moved, 0 if it already reads that way.
    """
    encounter = next((one for one in encounters
                      if (one.get("metadata") or {}).get("event_index") == row.at), None)
    body = (encounter.get("note") or {}).get("note") or {} if encounter else {}
    written = body.get(row.field)
    if not isinstance(written, str) or row.instead in written:
        return 0
    if row.was not in written:
        msg = f"{row.mrn} visit {row.at} does not hold {row.was[:50]!r}"
        raise ValueError(msg)
    body[row.field] = written.replace(row.was, row.instead)
    return 1


def it_carries_hepatitis_b(patient: Dict[str, Any],
                           encounters: Sequence[Dict[str, Any]]) -> bool:
    """Whether a record's tenofovir is also treating a hepatitis B.

    A serology ordered or a vaccination reviewed is not carriage, so this reads only the problem
    list and the fields where a record states a diagnosis.

    Args:
        patient: The patient.
        encounters: Their visits.

    Returns:
        Whether the virus is one the record says they carry.
    """
    if IT_CARRIES_HEPATITIS_B.search(" ".join(
            str(one) for one in patient.get("medical_conditions") or ())):
        return True
    for encounter in encounters:
        body = (encounter.get("note") or {}).get("note") or {}
        for field in ("assessment", "admission_diagnosis", "discharge_diagnosis",
                      "hospital_course_narrative"):
            written = body.get(field)
            if isinstance(written, str) and IT_CARRIES_HEPATITIS_B.search(written):
                return True
    return False


def the_orders_settled(encounter: Dict[str, Any]) -> int:
    """Put one visit's backbone on the drug a failed kidney allows, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many orders changed.
    """
    changed = 0
    for order in encounter.get("medications") or ():
        named = str(order.get("drug_name") or "").strip()
        if not IT_IS_THE_ALAFENAMIDE_ALONE.match(named):
            continue
        if not A_DOSE_IN_MILLIGRAMS.match(str(order.get("dosage_unit") or "").strip()):
            continue
        order["drug_name"] = (THE_DRUG_A_FAILED_KIDNEY_ALLOWS.capitalize()
                              if named[:1].isupper() else THE_DRUG_A_FAILED_KIDNEY_ALLOWS)
        order["dosage"] = A_DOSE_OF_IT
        changed += 1
    return changed


def the_passage_settled(written: str) -> str:
    """One passage with the backbone written the way the orders now read.

    Args:
        written: The passage.

    Returns:
        The passage, settled.
    """
    settled = AS_THE_ALAFENAMIDE_IS_DOSED.sub(
        lambda found: _as_the_drug_is_named(found.group(1)) + found.group(2)
        + f"{A_DOSE_OF_IT:g}" + found.group(4) + "mg", written)
    return AS_THE_ALAFENAMIDE_IS_NAMED.sub(
        lambda found: _as_the_drug_is_named(found.group(1)), settled)


def _as_the_drug_is_named(was: str) -> str:
    """The drug a failed kidney allows, written the way the name it replaces was written."""
    return (THE_DRUG_A_FAILED_KIDNEY_ALLOWS.capitalize() if was[:1].isupper()
            else THE_DRUG_A_FAILED_KIDNEY_ALLOWS)


def the_prose_settled(encounter: Dict[str, Any]) -> int:
    """Put one visit's prose on the backbone its orders now give, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many note fields changed.
    """
    body = (encounter.get("note") or {}).get("note") or {}
    changed = 0
    for field, written in list(body.items()):
        if not isinstance(written, str):
            continue
        settled = the_passage_settled(written)
        if settled != written:
            body[field] = settled
            changed += 1
    return changed


def the_highlights_settled(entry: Optional[Dict[str, Any]]) -> int:
    """Put one planned visit's medication highlights on the backbone its visit gives, in place.

    Args:
        entry: The planned event, corrected in place, or `None` where the timeline holds none.

    Returns:
        How many highlights changed.
    """
    listed = ((entry or {}).get("key_highlights") or {}).get("medication_highlights")
    changed = 0
    for place, one in enumerate(listed or ()):
        settled = the_passage_settled(str(one))
        if settled != one:
            listed[place] = settled
            changed += 1
    return changed


def the_screen_recorded(encounters: Sequence[Dict[str, Any]],
                        row: AsTheScreenReads) -> Optional[bool]:
    """Record the hypersensitivity screen the switch needs, in place.

    Args:
        encounters: The patient's visits, corrected in place.
        row: The visit, the sentence to write after, and the screen.

    Returns:
        `True` where it was recorded, `None` where it already reads that way, `False` where the
        visit does not hold the sentence it was to follow.
    """
    visit = next((one for one in encounters
                  if (one.get("metadata") or {}).get("event_index") == row.at), None)
    body = ((visit or {}).get("note") or {}).get("note") or {}
    written = str(body.get(row.field) or "")
    if "HLA-B*5701" in written:
        return None
    if written.count(row.after) != 1:
        return False
    body[row.field] = written.replace(row.after, row.after + row.screen, 1)
    return True


def the_backbones_a_failed_kidney_forbids(
        patients: Sequence[Dict[str, Any]], emr: Dict[str, Any]) -> List[Tuple[str, int]]:
    """Every order of the alafenamide form below the clearance it is recommended at.

    Args:
        patients: The cohort.
        emr: Their visits, keyed by record number.

    Returns:
        One row per order, as the record number and the event number.
    """
    found = []
    for patient in patients:
        encounters = emr.get(str(patient["mrn_no"])) or []
        if it_carries_hepatitis_b(patient, encounters):
            continue
        for encounter in encounters:
            rate = the_filtration_rate_at(encounters, encounter)
            if rate is None or rate >= THE_ALAFENAMIDE_IS_WITHDRAWN_UNDER:
                continue
            for order in encounter.get("medications") or ():
                if IT_IS_THE_ALAFENAMIDE_ALONE.match(str(order.get("drug_name") or "").strip()):
                    found.append((str(patient["mrn_no"]),
                                  encounter["metadata"]["event_index"]))
    return found


def _the_planned_visit(patient: Dict[str, Any], at: int) -> Optional[Dict[str, Any]]:
    """One planned event of a timeline, or `None` where the timeline holds no such event."""
    for entry in patient.get("expected_event_timeline") or ():
        if entry.get("event_index") == at:
            return entry
    return None


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's backbones against the clearance their records measure."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients_path, emr_path = DATA_DIR / patients_file, DATA_DIR / emr_file
    patients = json.loads(patients_path.read_text(encoding="utf-8"))
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    held = {str(patient["mrn_no"]): patient for patient in patients}
    counted = {"an order the clearance no longer recommends": 0,
               "a passage reciting the backbone it replaced": 0,
               "a highlight reciting the backbone it replaced": 0,
               "a hypersensitivity screen the switch needs": 0}
    for patient in patients:
        encounters = emr.get(str(patient["mrn_no"])) or []
        if it_carries_hepatitis_b(patient, encounters):
            continue
        moved = False
        for encounter in encounters:
            rate = the_filtration_rate_at(encounters, encounter)
            if rate is None or rate >= THE_ALAFENAMIDE_IS_WITHDRAWN_UNDER:
                continue
            changed = the_orders_settled(encounter)
            counted["an order the clearance no longer recommends"] += changed
            moved = moved or changed > 0
        if not moved and not _it_already_moved(patients_file, str(patient["mrn_no"])):
            continue
        for encounter in encounters:
            rate = the_filtration_rate_at(encounters, encounter)
            if rate is None or rate >= THE_ALAFENAMIDE_IS_WITHDRAWN_UNDER:
                continue
            counted["a passage reciting the backbone it replaced"] += the_prose_settled(encounter)
            counted["a highlight reciting the backbone it replaced"] += the_highlights_settled(
                _the_planned_visit(patient, encounter["metadata"]["event_index"]))
    for row in AS_THE_RECITAL_READS:
        if row.cohort == cohort and row.mrn in emr:
            counted["a passage reciting a backbone the visit no longer orders"] = counted.get(
                "a passage reciting a backbone the visit no longer orders", 0
            ) + the_recital_settled(emr[row.mrn], row)
    for row in AS_THE_SCREEN_READS:
        if row.cohort != cohort or row.mrn not in held:
            continue
        settled = the_screen_recorded(emr.get(row.mrn) or [], row)
        if settled is None:
            continue
        key = ("a hypersensitivity screen the switch needs" if settled else "SCREENS NOT FOUND")
        counted[key] = counted.get(key, 0) + 1
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(patients_path, patients)
        write(emr_path, emr)
    return counted


def _it_already_moved(patients_file: str, mrn: str) -> bool:
    """Whether this record is one the switch names, so a re-run still settles its prose."""
    return any(row.mrn == mrn for row in AS_THE_SCREEN_READS)


def main() -> None:
    """Let the backbone be one a failed kidney allows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
