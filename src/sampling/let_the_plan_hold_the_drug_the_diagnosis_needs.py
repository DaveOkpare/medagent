"""
Gives the one severe malaria in this corpus that was never treated for it the drug it needed.

Two hundred and nineteen visits code a malaria, and two hundred and eighteen of them order an
antimalarial. The two hundred and nineteenth is Joel, five months old, brought to an emergency
department six weeks ago with a week of worsening fever, lethargy and poor feeding: his rapid
diagnostic test is positive for Plasmodium falciparum, his glucose is 45 mg/dL, his coded
diagnosis is severe malaria with danger signs, and his orders are paracetamol, ceftriaxone and
dextrose. Nothing in the visit, in its plan or in its summary treats the parasite.

He gets what the corpus gives every other child his size: intravenous artesunate at three
milligrams a kilogram, at nought, twelve and twenty-four hours and then daily until he can take an
oral course -- the one order shape sixty-eight of the corpus's eighty-four artesunate courses are
written in, and the dose its seven other under-twenty-kilogram courses are all calculated at. The
plan says so, and the summary that stands in for the visit in his mother's conversation stops
listing three supportive drugs as though they were the treatment.

The same plan gives him "intravenous paracetamol 5192 mg (12 mg/kg)". He weighs 7.9 kg, the order
beside the sentence reads 120 mg, and 120 mg is fifteen milligrams a kilogram, which is the dose.
Of the thirty-three paracetamol doses in this corpus's prose above twenty milligrams a kilogram,
the other thirty-two are an adult's flat gram and this is the only one that is not a dose at all.

Usage:
    python src/sampling/let_the_plan_hold_the_drug_the_diagnosis_needs.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

A_MALARIA = re.compile(r"\bmalaria\b|\bfalciparum\b", re.I)
AN_ANTIMALARIAL = re.compile(r"artesunate|artemether|lumefantrine|quinine|chloroquine|primaquine|"
                             r"amodiaquine|piperaquine|dihydroartemisinin|sulfadoxine|"
                             r"pyrimethamine|artemisinin", re.I)
# The order shape sixty-eight of the corpus's eighty-four artesunate courses are written in.
AS_ARTESUNATE_IS_ORDERED = {"drug_name": "artesunate", "dosage": 0.0, "dosage_unit": "mg",
                            "route": "intravenous", "frequency": "every 12 hours",
                            "duration": "at 0, 12 and 24 hours then daily until oral ACT",
                            "adherence_status_verified": True}
MILLIGRAMS_OF_ARTESUNATE_PER_KILOGRAM = 3.0
# The narrow space this corpus puts between a figure and its unit, which an anchor has to carry.
BESIDE_A_FIGURE = chr(0x202F)


class AsTheVisitIsTreated(NamedTuple):
    """The treatment one visit was missing, and the places that have to say so.

    Attributes:
        mrn: The patient's medical record number.
        event_index: The visit.
        order: The order to add, less the dose, which is weighed out of the chart.
        plan: Where the plan names it, as (the line it follows, the line to add).
        said: Substitutions the visit's own prose needs, as (field, was, instead).
        summary: Substitutions the planned summary needs, as (was, instead).
        highlights: Highlights to add, as (heading, what it says).
    """

    mrn: str
    event_index: int
    order: Dict[str, Any]
    plan: Tuple[str, str]
    said: Tuple[Tuple[str, str, str], ...]
    summary: Tuple[Tuple[str, str], ...]
    highlights: Tuple[Tuple[str, str], ...]


A_PARACETAMOL_THAT_IS_NOT_A_DOSE = (f"intravenous paracetamol 5192{BESIDE_A_FIGURE}mg "
                                    f"(12{BESIDE_A_FIGURE}mg/kg)")
AS_THE_PARACETAMOL_READS = (f"intravenous paracetamol 120{BESIDE_A_FIGURE}mg "
                            f"(15{BESIDE_A_FIGURE}mg/kg)")
THE_ARTESUNATE_LINE = (f"• Start intravenous artesunate 23.7{BESIDE_A_FIGURE}mg "
                       f"(3{BESIDE_A_FIGURE}mg/kg) at 0, 12 and 24 hours, then daily, "
                       f"switching to an oral ACT once he is feeding. \n")

WHAT_WAS_NEVER_TREATED = (
    AsTheVisitIsTreated(
        mrn="PT000213", event_index=6, order=AS_ARTESUNATE_IS_ORDERED,
        plan=("• Give intravenous paracetamol", THE_ARTESUNATE_LINE),
        said=(("plan", A_PARACETAMOL_THAT_IS_NOT_A_DOSE, AS_THE_PARACETAMOL_READS),),
        summary=(("The clinician diagnosed a severe febrile illness with danger signs, initiated "
                  "IV paracetamol, ceftriaxone and dextrose",
                  "The clinician diagnosed severe falciparum malaria with danger signs, started "
                  "IV artesunate alongside IV paracetamol, ceftriaxone and dextrose"),),
        highlights=(("diagnosis_highlights", "Severe malaria (Plasmodium falciparum) with danger signs"),
                    ("medication_highlights", "artesunate 23.7 mg every 12 hours"))),
)


def the_malaria_visits_with_no_antimalarial(encounters: Dict[str, List[Dict[str, Any]]]) -> List[Tuple[str, int]]:
    """Every visit in one chart that codes a malaria and orders nothing that treats it.

    Args:
        encounters: One cohort's chart, keyed by medical record number.

    Returns:
        The patient's number and the visit, for each such visit.
    """
    untreated = []
    for mrn, visits in encounters.items():
        for visit in visits:
            coded = " ".join(str(found.get("name") or "")
                             for found in visit["metadata"].get("diagnoses") or [])
            if not A_MALARIA.search(coded):
                continue
            if not AN_ANTIMALARIAL.search(json.dumps(visit.get("medications") or [])):
                untreated.append((mrn, visit["metadata"]["event_index"]))
    return untreated


def _the_visit(encounters: Dict[str, Any], treated: AsTheVisitIsTreated) -> Optional[Dict[str, Any]]:
    """The one visit a row names, or `None` where this cohort does not hold its patient."""
    for visit in encounters.get(treated.mrn) or []:
        if visit["metadata"]["event_index"] == treated.event_index:
            return visit
    return None


def the_dose_for(visit: Dict[str, Any]) -> float:
    """The artesunate dose this patient's weight calls for, to the tenth of a milligram.

    Args:
        visit: The visit, whose chart holds the weight it is calculated from.

    Returns:
        The dose in milligrams.

    Raises:
        ValueError: Where the visit records no weight to calculate it from.
    """
    weighed = (visit.get("vitals") or {}).get("weight_kg")
    if not weighed:
        msg = f"No weight on file for {visit['metadata']['mrn_no']} to dose artesunate by"
        raise ValueError(msg)
    return round(float(weighed) * MILLIGRAMS_OF_ARTESUNATE_PER_KILOGRAM, 1)


def the_order_added(visit: Dict[str, Any], treated: AsTheVisitIsTreated, tally: Counter) -> int:
    """Put the drug the diagnosis needed on one visit's orders, in place.

    Args:
        visit: The visit, corrected in place.
        treated: What it was missing.
        tally: What was corrected, updated in place.

    Returns:
        How many orders were added.
    """
    orders = visit.setdefault("medications", [])
    if AN_ANTIMALARIAL.search(json.dumps(orders)):
        return 0
    orders.append(dict(treated.order, dosage=the_dose_for(visit)))
    tally["a malaria given the antimalarial its diagnosis needed"] += 1
    return 1


def the_plan_corrected(visit: Dict[str, Any], treated: AsTheVisitIsTreated, tally: Counter) -> int:
    """Say in one visit's own prose what it was given, and read its doses back from its orders.

    Args:
        visit: The visit, corrected in place.
        treated: What it was missing.
        tally: What was corrected, updated in place.

    Returns:
        How many passages were corrected.
    """
    written = (visit.get("note") or {}).get("note") or {}
    corrected = 0
    for field, was, instead in treated.said:
        if was in str(written.get(field) or ""):
            written[field] = str(written[field]).replace(was, instead)
            tally["a dose in prose read back from the order beside it"] += 1
            corrected += 1
    follows, added = treated.plan
    plan = str(written.get("plan") or "")
    if added.strip() not in plan and follows in plan:
        written["plan"] = plan.replace(follows, added + follows, 1)
        tally["a plan naming the antimalarial it now gives"] += 1
        corrected += 1
    return corrected


def the_timeline_corrected(patient: Dict[str, Any], treated: AsTheVisitIsTreated,
                           tally: Counter) -> int:
    """Bring the planned summary and highlights up to what the visit now holds, in place.

    Args:
        patient: The patient, corrected in place.
        treated: What their visit was missing.
        tally: What was corrected, updated in place.

    Returns:
        How many entries were corrected.
    """
    corrected = 0
    for entry in patient.get("expected_event_timeline") or []:
        if entry.get("event_index") != treated.event_index:
            continue
        for was, instead in treated.summary:
            if was in str(entry.get("encounter_summary") or ""):
                entry["encounter_summary"] = str(entry["encounter_summary"]).replace(was, instead)
                tally["a summary naming the treatment the visit gave"] += 1
                corrected += 1
        for heading, says in treated.highlights:
            stated = (entry.setdefault("key_highlights", {})).setdefault(heading, [])
            if says not in stated:
                stated.insert(0, says)
                tally["a highlight naming the treatment the visit gave"] += 1
                corrected += 1
    return corrected


def correct(cohort: str, dry_run: bool) -> Counter:
    """Treat one cohort's untreated diagnoses.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    roster = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    by_mrn = {patient["mrn_no"]: patient for patient in roster}
    tally: Counter = Counter()
    for treated in WHAT_WAS_NEVER_TREATED:
        visit = _the_visit(emr, treated)
        if visit is None:
            continue
        the_order_added(visit, treated, tally)
        the_plan_corrected(visit, treated, tally)
        the_timeline_corrected(by_mrn[treated.mrn], treated, tally)
    if tally and not dry_run:
        write(DATA_DIR / patient_file, roster)
        write(DATA_DIR / emr_file, emr)
    return tally


def main() -> None:
    """Let every plan hold the drug its diagnosis needs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} corrected")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
