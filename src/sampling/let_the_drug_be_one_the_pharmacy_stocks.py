"""
Stops an order naming a drug no pharmacy in these countries sells.

A review listed six drugs as unavailable in the settings this corpus is set in. Measured against
who is prescribed them where, three of the six are wrong and three are right.

Cyclobenzaprine is right, and it is the clearest case here: it is a muscle relaxant licensed in the
United States and registered in no African country. Sixty-one orders give it, every one of them for
chronic mechanical low back pain, and that indication settles the replacement as much as the
availability does -- a muscle relaxant is for short-term spasm, and chronic mechanical back pain is
treated with exercise and simple analgesia, with a tricyclic at night where the pain is persistent.
So those become amitriptyline 25 mg at night, which is on the WHO essential list, costs almost
nothing and is sold in every one of these countries. Nineteen of the sixty-one were written as
needed, which a tricyclic is not, so they become regular.

Mirabegron is right for a different reason. It is registered patchily and priced out of reach, and
all twenty-five orders are for urge incontinence in an older adult whose record puts them on a
lower-middle or subsistence income. Oxybutynin is what that patient is actually given, at the low
dose an older bladder is started on, because the anticholinergic load is the thing to be careful of
in exactly this age group.

Succimer is right in principle and left alone in practice: it is on the WHO essential list as the
antidote for lead poisoning, which is what all seven orders are for, and a corpus that removed the
only listed antidote for a real poisoning would be the poorer for it.

Donepezil is wrong. It is registered as a generic across South Africa, Egypt, Nigeria and Kenya at
a price a middle-income household meets, and all thirty-two orders are for dementia, which is what
it is for.

Remdesivir is wrong, or at least unprovable from one order.

The direct oral anticoagulants are the hard case and are left alone deliberately. Ninety-three
orders, mostly apixaban for atrial fibrillation and heart failure, two-thirds of them to insured
patients. They are expensive, which is the complaint. But the alternative is warfarin, and warfarin
needs an INR every few weeks, which is the one thing a rural clinic cannot do -- so the reason a
poor patient is given a direct oral anticoagulant in these countries is precisely that they cannot
get the monitoring the cheap drug requires. The argument cuts both ways and the record is not wrong
for choosing one side of it.

One dose, found while counting: PT000316's intravenous immunoglobulin is ordered at 140 g a day for
two days, where the plan beside it says "2 g/kg divided over 2 days". At 78 kg that is 78 g a day,
not 140. Every other immunoglobulin order in the corpus is right, rabies at 20 IU/kg and tetanus at
500 IU.

Usage:
    python src/sampling/let_the_drug_be_one_the_pharmacy_stocks.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_drug_be_one_the_patient_can_take import (
    InsteadGive,
    is_refused_at,
    the_prose_for,
)
from sampling.the_plan_beside_each_visit import the_planned_event

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}
# What no pharmacy in these countries sells, and what the patient is actually given instead.
NOT_SOLD_HERE: Tuple[Tuple[re.Pattern, InsteadGive], ...] = (
    (re.compile(r"cyclobenzaprine", re.I),
     InsteadGive("amitriptyline", 25.0, "mg", "once daily",
                 "cyclobenzaprine being registered in no African country")),
    (re.compile(r"mirabegron", re.I),
     InsteadGive("oxybutynin", 2.5, "mg", "twice daily",
                 "mirabegron being priced out of reach")),
)
# A prose label naming the class of drug, or the purpose it was given for, where the replacement
# belongs to neither. Amitriptyline is not a muscle relaxant and is not given for spasm; it is an
# adjuvant analgesic given for persistent pain.
ALSO_SAYS: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"\bMuscle relaxant:", re.I), "Adjuvant analgesia:"),
    (re.compile(r"\bMuscle relaxation:", re.I), "Adjuvant analgesia:"),
    (re.compile(r"for (?:muscle )?spasms?\b", re.I), "for persistent pain"),
    (re.compile(r"\bantispasmodic\b", re.I), "adjuvant analgesic"),
    (re.compile(r"\bbeta[\s\u2010-\u2015-]?3 agonist\b", re.I), "antimuscarinic"),
)
# A spasm named as the reason for the order has to go with the order, and a spasm named as an
# examination finding must not: "no paraspinal muscle spasm, full range of motion" is a sign the
# clinician looked for and did not find, and rewriting it would falsify the examination. So these
# are anchored to the replacement's own name and dose, and reach only the clause that follows it.
_GAP = r"[\s\u202f]"
A_TRICYCLIC = rf"amitriptyline 25{_GAP}*mg once daily"
THE_REASON_GOES_WITH_THE_ORDER: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(rf"({A_TRICYCLIC})(?:{_GAP}*(?:TID|QID|BD|PRN))+", re.I), r"\1"),
    (re.compile(rf"({A_TRICYCLIC})\s+(?:for|if|when)\s+(?:\w+[\s\u2010-\u2015-]+){{0,3}}"
                rf"muscle\s+spasms?(?:\s+(?:recur|occurs?|persists?))?(?:,?\s*PRN)?", re.I),
     r"\1 for persistent pain"),
    (re.compile(rf"({A_TRICYCLIC})\s+muscle\s+spasms?", re.I), r"\1 for persistent pain"),
    (re.compile(r"If muscle spasm persists, start amitriptyline", re.I),
     "If the pain persists, start amitriptyline"),
)
# One dose read on its own, against the plan written beside it.
A_DOSE_READ_ON_ITS_OWN: Dict[Tuple[str, int], Tuple[str, float]] = {
    ("PT000316", 16): ("intravenous immunoglobulin", 78.0),
}


def what_the_pharmacy_stocks(drug: str) -> Optional[InsteadGive]:
    """What is given instead, where the drug named is not sold in these countries.

    Args:
        drug: The drug as the order names it.

    Returns:
        What to give instead, or `None` where the drug is sold here.
    """
    for not_sold, instead in NOT_SOLD_HERE:
        if not_sold.search(drug):
            return instead
    return None


def _prose_follows(encounter: Dict[str, Any], planned: Optional[Dict[str, Any]],
                   rewrites: List[Tuple[re.Pattern, str]]) -> int:
    """Renames the drug wherever the visit and its plan entry write it out.

    Args:
        encounter: The visit, changed in place.
        planned: The plan's entry for the visit, changed in place.
        rewrites: What to find and what to write instead.

    Returns:
        How many fields changed.
    """
    changed = 0
    holders: List[Dict[str, Any]] = [(encounter.get("note") or {}).get("note") or {}]
    if planned:
        holders.append(planned)
        highlights = planned.get("key_highlights") or {}
        for field, listed in list(highlights.items()):
            if not isinstance(listed, list):
                continue
            renamed = []
            for item in listed:
                text = item
                if isinstance(text, str):
                    for finds_it, instead in rewrites:
                        text = finds_it.sub(
                            lambda found, instead=instead: (
                                found.group(0) if is_refused_at(found.string, found.start(),
                                                                found.end()) else instead),
                            text)
                renamed.append(text)
            if renamed != listed:
                highlights[field] = renamed
                changed += 1
    for holder in holders:
        for field, written in list(holder.items()):
            if not isinstance(written, str):
                continue
            corrected = written
            for finds_it, instead in rewrites:
                corrected = finds_it.sub(
                    lambda found, instead=instead: (
                        found.group(0) if is_refused_at(found.string, found.start(), found.end())
                        else instead),
                    corrected)
            for reaches_it, instead in THE_REASON_GOES_WITH_THE_ORDER:
                corrected = reaches_it.sub(instead, corrected)
            if corrected != written:
                holder[field] = corrected
                changed += 1
    return changed


def _as_written(order: Dict[str, Any], instead: InsteadGive) -> None:
    """Writes the replacement into an order.

    Args:
        order: The order, changed in place.
        instead: What to give instead.
    """
    order["drug_name"] = instead.drug
    order["dosage"] = instead.dosage
    order["dosage_unit"] = instead.unit
    if instead.frequency is not None:
        order["frequency"] = instead.frequency


def the_dose_the_plan_states(mrn: str, encounter: Dict[str, Any]) -> int:
    """Corrects a dose the plan beside it states differently.

    Args:
        mrn: The patient's record number.
        encounter: The visit, changed in place.

    Returns:
        How many orders changed.
    """
    event = int((encounter.get("metadata") or {}).get("event_index") or 0)
    read = A_DOSE_READ_ON_ITS_OWN.get((mrn, event))
    if read is None:
        return 0
    drug, dosage = read
    changed = 0
    for order in encounter.get("medications") or []:
        if str(order.get("drug_name") or "").lower() == drug and order.get("dosage") != dosage:
            order["dosage"] = dosage
            changed += 1
    return changed


def stocked_for(patient: Dict[str, Any], encounters: Any) -> Counter:
    """Lets every one of one patient's orders name a drug the pharmacy sells.

    Args:
        patient: The patient, whose plan is changed in place.
        encounters: The patient's visits, changed in place.

    Returns:
        What changed.
    """
    changed: Counter = Counter()
    mrn = str(patient.get("mrn_no") or "")
    for encounter in encounters or []:
        rewrites: List[Tuple[re.Pattern, str]] = []
        for order in encounter.get("medications") or []:
            was = str(order.get("drug_name") or "")
            instead = what_the_pharmacy_stocks(was)
            if instead is None:
                continue
            dosage, unit = float(order.get("dosage") or 0.0), str(order.get("dosage_unit") or "")
            _as_written(order, instead)
            changed[f"{was.split()[0].lower()} -> {instead.drug}, {instead.because}"] += 1
            rewrites.extend(the_prose_for(was, dosage, unit, instead))
            rewrites.extend(ALSO_SAYS)
        corrected = the_dose_the_plan_states(mrn, encounter)
        if corrected:
            changed["a dose brought to what the plan beside it states"] += corrected
        if rewrites:
            planned = the_planned_event(
                patient.get("expected_event_timeline"),
                int((encounter.get("metadata") or {}).get("event_index") or 0))
            changed["the note followed the order"] += _prose_follows(encounter, planned, rewrites)
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Lets one cohort's orders name drugs its pharmacies sell.

    Args:
        cohort: Which cohort.
        dry_run: Report without writing.

    Returns:
        What changed.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    changed: Counter = Counter()
    for patient in patients:
        changed.update(stocked_for(patient, emr.get(patient["mrn_no"])))
    if changed and not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patient_file, patients)
    return dict(changed)


def main() -> None:
    """Let every order name a drug a pharmacy in these countries sells."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
