"""
Lets one record's insulin dose move, and defers a hepatitis C treatment out of a pregnancy.

PT000348's diabetes is reviewed ten times over nearly two years and ordered the same ten units of
insulin glargine every time. Two of those visits raise the dose -- "increase insulin glargine from
10 units to 12 units once daily" at sixteen months and the same sentence again at three months --
and the order beside each of them, and at every visit after, still reads ten. Her control answers
the dose the way it should answer an unchanging one: an HbA1c of 9.3 % at diagnosis, 8.2 %, then
9.2 % nine months later, and a reported 7.5 % one month after the 9.2 %, which is a drop no
glycated haemoglobin makes in a month because the measurement spans three.

Her record has the one thing that makes an insulin course legible, which is a pregnancy. Insulin
requirement climbs steeply through the second and third trimesters and falls back within days of
delivery, and she is pregnant from twelve months ago to the caesarean at six. So the dose climbs
from the ten units she starts on to thirty-four by thirty-four weeks, drops to eighteen after the
birth, and climbs again to twenty-four as the control she loses to the months of missed doses
comes back. The two visits that raise it are the visits that raise it, and the HbA1c falls at the
rate a haemoglobin can fall.

The visit at eleven months finds hepatitis C in a woman thirteen weeks pregnant and starts
sofosbuvir with daclatasvir, writing that "current guidance permits use in the second trimester".
No guidance does: direct-acting antivirals have no human pregnancy safety data, daclatasvir is
embryotoxic in animals, and the recommendation is to defer treatment until after pregnancy and
breastfeeding. So the diagnosis stands, the treatment is deferred, and the visit at one month --
five months after her delivery -- is where she starts it, which also gives the infection the
follow-up a record that diagnoses it and never mentions it again does not have.

Usage:
    python src/sampling/let_the_insulin_follow_the_control_it_is_for.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_record_name_the_patient_it_belongs_to import every_string_about_the_patient

DATA_DIR = ROOT / "data"
EMR_FILE = "emr.json"
WHOSE_RECORD = "PT000348"

_GAP = r"[\s  ]*"
_SPACE = r"[\s  ]+"

A_FLAT_DOSE = "10"
# What the dose is on each visit that orders it: ten units at diagnosis, climbing through the
# pregnancy, falling after the caesarean, and climbing again as control is recovered.
HOW_MANY_UNITS = {7: "10", 11: "16", 14: "22", 15: "26", 17: "34", 20: "18", 23: "22", 25: "24",
                  26: "24", 27: "24"}
# What her glycated haemoglobin reads where the record states one, at a rate a haemoglobin can
# move: the 7.5 % and the 6.7 % were each a month after a 9.2 %.
AS_THE_CONTROL_READS = {25: ("7.5", "8.6"), 27: ("6.7", "7.9")}

THE_VISIT_THE_DIABETES_BEGINS = 7
THE_VISIT_THE_HEPATITIS_IS_FOUND = 13
THE_VISIT_IT_IS_TREATED = 26


def how_many_units(index: int) -> str:
    """The insulin dose one visit should carry.

    Args:
        index: The visit's event index.

    Returns:
        The dose in units, as the orders write it.
    """
    return HOW_MANY_UNITS.get(index, A_FLAT_DOSE)


def the_doses_for(index: int) -> Tuple[Tuple[str, str], ...]:
    """The substitutions one visit's insulin figures need.

    Args:
        index: The visit's event index.

    Returns:
        Pattern and replacement pairs.
    """
    units = how_many_units(index)
    readings = [(rf"glargine{_SPACE}{A_FLAT_DOSE}{_GAP}units", f"glargine {units} units"),
                (rf"glargine{_SPACE}from{_SPACE}{A_FLAT_DOSE}{_GAP}units{_SPACE}to"
                 rf"{_SPACE}12{_GAP}units", f"glargine to {units} units")]
    was, instead = AS_THE_CONTROL_READS.get(index, (None, None))
    if was:
        readings.append((rf"(?<![\d.]){re.escape(was)}{_GAP}%", f"{instead} %"))
    # Longest first: the "from 10 units to 12 units" sentence has to be read before the bare dose
    # inside it is.
    return tuple(sorted(readings, key=lambda reading: -len(reading[0])))


# Lines the doses cannot reach, by event index.
AS_THE_VISIT_SHOULD_READ: Dict[int, Tuple[Tuple[str, str], ...]] = {
    7: ((rf"presents for a follow{_GAP}[‐-―-]?{_GAP}up of her type{_SPACE}2 diabetes "
         rf"mellitus\.",
         "presents with six weeks of symptoms that have turned out to be type 2 diabetes."),
        (rf"a pattern identical to her previous visit", "a pattern she had put down to the heat"),
        (rf"Pharmacotherapy: Continue insulin glargine",
         "Pharmacotherapy: Start insulin glargine"),
        (rf"She confirms adherence to insulin glargine and atorvastatin as prescribed",
         "She takes no regular medicines beyond her tenofovir and has never been offered any for "
         "her sugar"),),
    11: ((rf"Diabetes: increase insulin glargine to 16{_GAP}units once daily, with review in "
          rf"2{_SPACE}weeks and titration up to 15{_GAP}units",
          "Diabetes: increase insulin glargine to 16 units once daily, with review in 2 weeks and "
          "further titration if the fasting glucose stays high"),),
    14: ((rf"Diabetes mellitus is controlled on insulin glargine",
          "Her insulin requirement has risen with the pregnancy, as it should at seventeen weeks, "
          "and the dose goes up again on insulin glargine"),),
    17: ((rf"The plan is to continue insulin glargine 34{_GAP}units subcutaneously once daily and "
          rf"to consider a modest titration if fasting glucose",
          "The plan is to continue insulin glargine 34 units subcutaneously once daily, the dose "
          "her third trimester needs, and to titrate further if fasting glucose"),),
    20: ((rf"fasting glucose mildly elevated, currently controlled on insulin glargine",
          "fasting glucose mildly elevated; her insulin requirement has fallen back since the "
          "delivery and the dose has come down with it, on insulin glargine"),),
    23: ((rf"We will increase her basal insulin glargine to 22{_GAP}units once daily",
          "We will increase her basal insulin glargine to 22 units once daily"),),
    25: ((rf"an HbA1c of 8\.6{_GAP}%, indicating suboptimal control but an improvement from "
          rf"previous values",
          "an HbA1c of 8.6 %, still above target but coming down from the 9.2 % of a month ago"),),
    # The hepatitis C, which is diagnosed in the second trimester and cannot be treated there.
    13: ((rf"She feels reassured about the antiviral plan and asks what the treatment will involve "
          rf"and what symptoms should prompt earlier review\.",
          "She asks when the treatment will start and what symptoms should prompt earlier "
          "review."),
         (rf"a\.{_GAP}Start sofosbuvir/daclatasvir 460{_GAP}mg PO once daily for 12{_SPACE}weeks "
          rf"\(already prescribed, adherence confirmed\)\.",
          "a. Defer direct-acting antiviral treatment until after delivery and breastfeeding: "
          "there are no human safety data for sofosbuvir or velpatasvir in pregnancy, and "
          "untreated hepatitis C does not harm the pregnancy itself beyond a small risk of "
          "vertical transmission that treatment now would not remove."),
         (rf"b\.{_GAP}Baseline labs repeated at week 4 and week 12: ALT, AST, bilirubin, albumin, "
          rf"INR, HCV RNA\.",
          "b. Liver panel, INR and HCV RNA with each antenatal visit, to be sure the two "
          "infections together are not decompensating her cirrhosis."),
         (rf"c\.{_GAP}SVR12 viral load 12{_SPACE}weeks after completion of therapy\.",
          "c. Book her for treatment at the liver clinic once she has finished breastfeeding, "
          "with an SVR12 viral load twelve weeks after she completes it."),
         (rf"b\.{_GAP}Discuss safety of DAAs in pregnancy; current guidance permits use in second "
          rf"trimester{_GAP}[‐-―-]?{_GAP}will review at 20{_GAP}[‐-―-]?"
          rf"{_GAP}week visit\.",
          "b. Explain why the antiviral waits: it is not that the drug is known to be harmful, "
          "but that nobody has studied it in pregnancy, and her liver is compensated and can "
          "wait the few months."),),
    26: ((rf"Continue insulin glargine 24{_GAP}units SC once daily",
          "Continue insulin glargine 24 units SC once daily. Start sofosbuvir/velpatasvir "
          "400/100 mg PO once daily for twelve weeks for the hepatitis C found during her "
          "pregnancy, now that she has finished breastfeeding; liver panel and INR at weeks 4 and "
          "12, and an HCV RNA twelve weeks after the course finishes"),),
}
# The antiviral the deferred course becomes, and the one it was.
AS_IT_SHOULD_BE_DEFERRED = "sofosbuvir/daclatasvir"
AS_IT_SHOULD_BE_ORDERED = {"drug_name": "sofosbuvir/velpatasvir", "dosage": 400.0,
                           "dosage_unit": "mg", "route": "oral", "frequency": "once daily",
                           "duration": "12 weeks", "adherence_status_verified": True}
A_HEPATITIS_C_DIAGNOSIS = {"name": "Chronic hepatitis C infection, treatment deferred for "
                                   "pregnancy", "icd10_code": "B18.2"}
THE_SAME_DIAGNOSIS_TREATED = {"name": "Chronic hepatitis C infection, treatment started",
                              "icd10_code": "B18.2"}


def the_prose_settled(encounter: Dict[str, Any], readings: Tuple[Tuple[str, str], ...]) -> int:
    """Apply one set of readings to every piece of prose in a visit, in place.

    Args:
        encounter: The visit, corrected in place.
        readings: Pattern and replacement pairs.

    A reading whose replacement is already standing is skipped, because several of them add a
    sentence beside a line they also keep, and a pattern that survives its own replacement would
    otherwise append that sentence again on every run.

    Returns:
        How many pieces of prose changed.
    """
    changed = 0
    for container, key, written in list(every_string_about_the_patient(encounter)):
        corrected = written
        for pattern, instead in readings:
            if instead and instead in corrected:
                continue
            corrected = re.sub(pattern, instead, corrected)
        if corrected != written:
            container[key] = corrected
            changed += 1
    return changed


def the_order_settled(encounter: Dict[str, Any]) -> int:
    """Put one visit's insulin order onto the dose that visit's prose now carries, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many orders changed.
    """
    units = float(how_many_units(encounter["metadata"]["event_index"]))
    changed = 0
    for order in encounter.get("medications") or []:
        if "glargine" in str(order.get("drug_name") or "").lower() and order.get("dosage") != units:
            order["dosage"] = units
            changed += 1
    return changed


def the_antiviral_deferred(encounter: Dict[str, Any]) -> int:
    """Take the deferred antiviral off the pregnant visit's order list, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many orders were withdrawn.
    """
    orders = encounter.get("medications") or []
    standing = [order for order in orders
                if AS_IT_SHOULD_BE_DEFERRED in str(order.get("drug_name") or "").lower()]
    for order in standing:
        orders.remove(order)
    diagnoses = encounter["metadata"].get("diagnoses") or []
    for position, diagnosis in enumerate(diagnoses):
        if re.search(r"hepatitis C", str(diagnosis.get("name")), re.I):
            diagnoses[position] = dict(A_HEPATITIS_C_DIAGNOSIS)
    return len(standing)


def the_antiviral_started(encounter: Dict[str, Any]) -> int:
    """Put the deferred antiviral on the visit after she stops breastfeeding, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        1 if the order was added, 0 if it already stood.
    """
    orders = encounter.get("medications") or []
    if any(AS_IT_SHOULD_BE_ORDERED["drug_name"] in str(order.get("drug_name") or "")
           for order in orders):
        return 0
    orders.append(dict(AS_IT_SHOULD_BE_ORDERED))
    encounter["metadata"].setdefault("diagnoses", []).append(dict(THE_SAME_DIAGNOSIS_TREATED))
    return 1


def the_course_settled(encounters: List[Dict[str, Any]]) -> Dict[str, int]:
    """Let one record's insulin dose move with the control it is for, in place.

    Args:
        encounters: Her visits, corrected in place.

    Returns:
        A tally of what changed, by what it was.
    """
    counted: Dict[str, int] = {}

    def tally(what: str, how_many: int) -> None:
        if how_many:
            counted[what] = counted.get(what, 0) + how_many

    for encounter in encounters:
        index = encounter["metadata"]["event_index"]
        tally("a dose or a reading held flat across the course",
              the_prose_settled(encounter, the_doses_for(index)))
        tally("an insulin order now on the dose its visit raised it to",
              the_order_settled(encounter))
        tally("a line the doses could not reach",
              the_prose_settled(encounter, AS_THE_VISIT_SHOULD_READ.get(index, ())))
        if index == THE_VISIT_THE_HEPATITIS_IS_FOUND:
            tally("an antiviral withdrawn from a pregnancy", the_antiviral_deferred(encounter))
        if index == THE_VISIT_IT_IS_TREATED:
            tally("an antiviral started where it could be", the_antiviral_started(encounter))
    return counted


def _cohort(dry_run: bool) -> Dict[str, int]:
    """Let the one record whose insulin never moves follow the control it is for."""
    emr = json.loads((DATA_DIR / EMR_FILE).read_text(encoding="utf-8"))
    counted = the_course_settled(emr.get(WHOSE_RECORD) or [])
    if counted and not dry_run:
        write(DATA_DIR / EMR_FILE, emr)
    return counted


def main() -> None:
    """Let the insulin follow the control it is for."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({"train": _cohort(arguments.dry_run)}, indent=1))


if __name__ == "__main__":
    main()
