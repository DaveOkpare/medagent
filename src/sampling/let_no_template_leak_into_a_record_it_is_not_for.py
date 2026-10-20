"""
Takes three templates out of the records they leaked into.

**A dementia nobody has.** Four urinary-tract-infection notes describe "an acute delirium in a
patient with pre-existing dementia", "acute-on-chronic confusion in a patient with known
dementia", "his baseline dementia has been stable". None of the four patients has dementia: one
has a cervical cancer, one stage-4 kidney disease, one cerebral palsy and an amputation, one
hypertension and diabetes. A urinary infection tips an older person into delirium without any help
from dementia -- that is the commonest presentation of a UTI after seventy -- so each note now says
what the patient actually carries, and the sentence that explains why the urinary symptoms were
missed says the reason that applies to them.

**A child's assessment in an adult's note.** Twenty notes belonging to adults who came on their
own account reach for the Integrated Management of Childhood Illness: "no clinical features of
severe disease per IMCI criteria", "meeting IMCI criteria for severe dehydration", "Intravenous
rehydration (Plan C)". IMCI is for children under five and its plans are defined by a child's
weight. The findings are right and stay; the authority cited for them becomes the one that covers
the patient.

**One starting dose of insulin for every diabetic.** Thirteen patients carry three or more orders
for insulin glargine and every order is ten units -- the starting dose, unmoved across as many as
thirteen visits and several years, while the same notes plan to "titrate by 2-3 units every 3-4
days". A basal insulin that never moves is not a treatment, it is a template. Each course now
climbs two units a review from the ten it starts on, which is the rate the notes themselves
describe, and stops at thirty-six.

Usage:
    python src/sampling/let_no_template_leak_into_a_record_it_is_not_for.py [--dry-run]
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
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

_GAP = r"[\s  ]*"
_HYPHEN = r"[‐-―-]"

# What each of the four notes should say instead, read from the patient's own problem list.
AS_THE_PATIENT_ACTUALLY_IS: Dict[Tuple[str, int], Tuple[Tuple[str, str], ...]] = {
    ("PT000472", 17): (
        (rf"precipitating an acute delirium in a patient with pre{_HYPHEN}existing dementia and "
         rf"hypertension",
         "precipitating an acute delirium in a patient with hypertension, obesity and a cervical "
         "cancer under follow-up"),
        (rf"The presentation is typical for infection{_HYPHEN}related cognitive decline where "
         rf"classic urinary symptoms may be under{_HYPHEN}reported",
         "The presentation is typical of a urinary infection in an older woman, in whom confusion "
         "arrives before dysuria and the classic symptoms may never be reported at all"),),
    ("PT000276", 25): (
        (rf"most likely precipitant of acute{_HYPHEN}on{_HYPHEN}chronic confusion in a patient "
         rf"with known dementia",
         "most likely precipitant of an acute confusional state in a man whose stage-4 kidney "
         "disease leaves little reserve, and in whom a rising urea alone will cloud the mind"),
        (rf"Dementia {_HYPHEN} baseline cognitive impairment, now acutely worsened",
         "No background cognitive impairment: his family describe him as normally sharp, and this "
         "is a first episode of delirium"),),
    ("PT000349", 6): (
        (rf"acting as the precipitant of an acute{_HYPHEN}on{_HYPHEN}chronic confusional state in "
         rf"a patient with known dementia, hypertension and type{_HYPHEN}2 diabetes",
         "acting as the precipitant of an acute confusional state in a woman with cerebral palsy, "
         "epilepsy and a lower-limb amputation"),
        (rf"This pattern is common when urinary symptoms are masked by cognitive decline and "
         rf"pre{_HYPHEN}existing incontinence",
         "This pattern is common when the patient cannot easily describe the symptom and depends "
         "on a carer for toileting, as she has since the amputation"),),
    ("EV000072", 13): (
        (rf"She notes that his baseline dementia has been stable but this change is acutely worse",
         "She notes that he is normally sharp and fully oriented, which is what makes this change "
         "alarming"),
        (rf"precipitating delirium in a patient with known dementia, hypertension, type 2 "
         rf"diabetes and chronic asthma",
         "precipitating delirium in an eighty-six-year-old with hypertension, type 2 diabetes and "
         "chronic asthma"),),
}
# The clause that claims a dementia, wherever else it has leaked.
IT_CLAIMS_A_DEMENTIA = re.compile(
    rf"(?:known|baseline|pre{_HYPHEN}existing|background|established) dementia", re.I)
HAS_ONE = re.compile(r"Alzheimer|dementia|major neurocognitive|cognitive impairment", re.I)

# The authority a child's assessment cites, and the one that covers an adult.
AS_IT_APPLIES_TO_AN_ADULT: Tuple[Tuple[str, str], ...] = (
    (rf"According to the Integrated Management of Childhood Illness \(IMCI\) and WHO adult "
     rf"respiratory infection guidelines", "According to the WHO adult respiratory infection "
                                          "guidelines"),
    (rf"the Integrated Management of Childhood Illness \(IMCI\)", "the WHO adult assessment"),
    (rf"Integrated Management of Childhood Illness \(IMCI\)", "WHO adult assessment"),
    (rf"\(Plan C\)", "(WHO severe-dehydration protocol)"),
    (rf"\(Plan B\)", "(WHO some-dehydration protocol)"),
    (rf"\(Plan A\)", "(WHO home-rehydration advice)"),
    (rf"\bPlan C\b", "the WHO severe-dehydration protocol"),
    (rf"\bPlan B\b", "the WHO some-dehydration protocol"),
    (rf"\bPlan A\b", "the WHO home-rehydration advice"),
    (rf"per IMCI criteria", "by WHO severity criteria"),
    (rf"IMCI criteria", "WHO severity criteria"),
    (rf"IMCI danger signs", "WHO danger signs"),
    (rf"\bIMCI\b", "WHO"),
)
# Case matters: "Plan A" is the protocol, and "plan a review at six months" is a verb.
A_CHILDS_ASSESSMENT = re.compile(r"\bIMCI\b|Integrated Management of Childhood Illness|"
                                 r"\bPlan [ABC]\b")
# A child's assessment belongs in a child's note, and in a note written for a child by a parent.
A_CHILD_IS_UNDER = 18
SOMEBODY_ELSE_S_CHILD = re.compile(r"child|infant|baby|son|daughter", re.I)

# A basal insulin that never moves, and the rate the notes themselves plan to move it at. The
# course climbs from whatever flat dose it sits on, because a dose started low for a failing
# kidney is as much a template when it never moves as the ten-unit one is.
IT_CLIMBS_BY = 2
IT_STOPS_AT = 36
A_BASAL_INSULIN = "glargine"


def the_dementia_settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> int:
    """Take a dementia out of a record that does not carry one, in place.

    Args:
        patient: The patient, read for what they do carry.
        encounters: Their visits, corrected in place.

    Returns:
        How many pieces of prose changed.
    """
    mrn = patient["mrn_no"]
    carries = HAS_ONE.search(json.dumps(patient.get("medical_conditions") or [],
                                        ensure_ascii=False))
    changed = 0
    for encounter in encounters:
        readings = AS_THE_PATIENT_ACTUALLY_IS.get((mrn, encounter["metadata"]["event_index"]), ())
        for container, key, written in list(every_string_about_the_patient(encounter)):
            corrected = written
            for pattern, instead in readings:
                corrected = re.sub(pattern, instead, corrected)
            if not carries:
                corrected = IT_CLAIMS_A_DEMENTIA.sub("no background cognitive impairment",
                                                     corrected)
            if corrected != written:
                container[key] = corrected
                changed += 1
    return changed


def the_assessment_settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> int:
    """Put a child's assessment in an adult's note onto the one that covers them, in place.

    Args:
        patient: The patient, read for whether a child's assessment belongs.
        encounters: Their visits, corrected in place.

    Returns:
        How many pieces of prose changed.
    """
    if (patient.get("age") or 0) < A_CHILD_IS_UNDER:
        return 0
    if SOMEBODY_ELSE_S_CHILD.search(str(patient.get("consultation_type") or "")):
        return 0
    changed = 0
    for encounter in encounters:
        for container, key, written in list(every_string_about_the_patient(encounter)):
            if not A_CHILDS_ASSESSMENT.search(written):
                continue
            corrected = written
            for pattern, instead in AS_IT_APPLIES_TO_AN_ADULT:
                corrected = re.sub(pattern, instead, corrected)
            if corrected != written:
                container[key] = corrected
                changed += 1
    return changed


def the_insulin_settled(encounters: List[Dict[str, Any]]) -> int:
    """Let a basal insulin that never moved climb at the rate its own notes plan, in place.

    Args:
        encounters: The patient's visits, corrected in place, most distant first.

    Returns:
        How many orders changed.
    """
    standing = [(encounter, order) for encounter in encounters
                for order in encounter.get("medications") or []
                if A_BASAL_INSULIN in str(order.get("drug_name")).lower()]
    if len(standing) < 3 or len({order.get("dosage") for _visit, order in standing}) != 1:
        return 0
    starts_at = int(standing[0][1].get("dosage") or 0)
    if not starts_at:
        return 0
    changed = 0
    for review, (encounter, order) in enumerate(standing):
        units = min(starts_at + IT_CLIMBS_BY * review, IT_STOPS_AT)
        if units == starts_at:
            continue
        order["dosage"] = float(units)
        was = rf"{A_BASAL_INSULIN}{_GAP}{starts_at}{_GAP}units"
        for container, key, written in list(every_string_about_the_patient(encounter)):
            corrected = re.sub(was, f"{A_BASAL_INSULIN} {units} units", written, flags=re.I)
            if corrected != written:
                container[key] = corrected
        changed += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Take the three templates out of one cohort's records."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counted = {"a line claiming a dementia the patient does not have": 0,
               "a child's assessment cited in an adult's note": 0,
               "an insulin order that never moved": 0}
    for patient in patients:
        encounters = emr.get(patient["mrn_no"]) or []
        counted["a line claiming a dementia the patient does not have"] += the_dementia_settled(
            patient, encounters)
        counted["a child's assessment cited in an adult's note"] += the_assessment_settled(
            patient, encounters)
        counted["an insulin order that never moved"] += the_insulin_settled(encounters)
    counted = {name: how_many for name, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(DATA_DIR / emr_file, emr)
    return counted


def main() -> None:
    """Let no template leak into a record it is not for."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
