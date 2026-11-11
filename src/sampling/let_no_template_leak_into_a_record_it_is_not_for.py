"""
Takes five templates out of the records they leaked into.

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

**An infant's thrush advice in an adult's mouth.** Nine of the corpus's oral candidiasis records
carry one template, and six of the nine belong to adults -- an eighteen-year-old man, a
forty-two-year-old man, three women in their twenties and thirties, a forty-year-old -- who are
told to "sterilise feeding bottles", take the nystatin "after feeds", and return for "refusal to
feed", while the complaint itself is "reduced feeding". The three infant carriers are the records
it was written for, and theirs also offers to "treat maternal nipple thrush if breastfeeding",
which is how the template is meant to read.

The wording an adult gets instead is the corpus's own. PT000144 is the one adult candidiasis whose
*note* escaped the template, and it says "to be taken four times daily after meals", "sterilise
any oral care devices" and "inability to maintain nutrition" -- but its planned summary recites the
template anyway, which is how a record with a clean chart can still be wrong. So the summaries are
settled alongside the notes, six of each. One clause is dropped rather than reworded: PT000209's
patches "make feeding difficult, especially for her young children", where it is her own eating
that a sore mouth makes difficult.

The reading is held to the thrush records. A mother's own note says "after each feed" about her
infant and must keep it, and PT000335's "watch the infant for drowsiness or poor feeding" is about
the baby, not the patient, so the advice is only read where the visit treats a candidiasis.

**A guideline's closing advice for somebody else's age.** Thirty-one planned summaries recite a
condition's management and then, after the last semicolon, add the measure for a group the patient
is not in:

    "...omeprazole for 8 weeks then step down, avoid late meals, raise the head of the bed, weight
     loss and reduce alcohol, caffeine and spicy food; **in infants, smaller more frequent feeds
     and upright positioning after feeds**"        -- a twenty-four-year-old's reflux

    "...supervised pelvic floor muscle training for 3 months, weight management, treat
     constipation, reduce caffeine; **in children timed voiding and fluid schedule**"
                                                   -- a thirty-year-old's stress incontinence

Eighteen carry the infant branch and thirteen the children's, and **not one of the thirty-one
belongs to a patient in the group its branch names** -- the youngest is thirteen, under an infant
branch. So the cut needs no exceptions. The timed-voiding branch is doubly wrong: timed voiding on
a fluid schedule is the management of childhood enuresis, not of stress incontinence at any age.

Four things decide it, in order. The schema calls `encounter_summary` "a plan of what happens at
this encounter -- the seed the EMR-note generation prompt expands into a full
ClinicalNoteRecord", and infant feeding advice is not what happens at a twenty-four-year-old's
encounter. The generator agrees: **none of the thirty-one notes mentions the branch**, so cutting
it brings the seed into line with the record that was actually built from it and no chart moves.
The summary is quoted word for word into the segment brief, where a model under evaluation is told
to walk the patient through it. And each sentence is already complete without the branch, the
whole adult management standing before the semicolon.

What is left alone is the other shape, which looks similar and is not: twenty-one summaries put
the branch **inside** the patient's own treatment, as a dose or an indication. "Ascorbic acid
300 mg daily for 1 month (100 mg in children)" states this patient's dose and the paediatric one
beside it; "amoxicillin for 5 days (immediate in children under 2 or with bilateral disease or
discharge)" says when it stops being delayed; "back blows and abdominal thrusts (chest thrusts in
infants)" names the manoeuvre's infant variant in a resuscitation that happened. Those qualify
something the visit did, their notes expand them, and cutting one would take a dose out. Nine of
them belong to children, where the parenthesis is the patient's own half.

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

# An infant's thrush advice, and the same advice for a mouth that has teeth in it. The wording on
# the right is the corpus's own: PT000144's clean note is the one adult oral candidiasis written
# for an adult, and it says "to be taken four times daily after meals", "sterilise any oral care
# devices" and "inability to maintain nutrition".
AS_IT_APPLIES_TO_AN_ADULT_MOUTH: Tuple[Tuple[str, str], ...] = (
    (rf"sterilisation of feeding bottles", "sterilisation of any oral care devices"),
    (rf"steril(?:is|iz)e feeding bottles", "sterilise any oral care devices"),
    (rf"after each feed\b", "after each meal"),
    (rf"after feeds?\b", "after meals"),
    (rf"reduced feeding", "reduced oral intake"),
    (rf"refusal to feed", "inability to maintain nutrition"),
    (rf"make feeding difficult, especially for her young children", "make eating difficult"),
    (rf"Feeding advice: clean feeding bottles thoroughly after each use and encourage",
     "Dietary advice: encourage"),
    (rf"feeding worsens", "eating worsens"),
)
# The advice only an infant can follow, which is what marks the template.
AN_INFANTS_FEEDING_ADVICE = re.compile(
    r"feeding bottles|after each feed\b|after feeds?\b|reduced feeding|refusal to feed|"
    r"make feeding difficult|feeding worsens", re.I)
# The illness the template belongs to. A mother's own record says "after each feed" about her
# infant and must keep it, so the template is only read where the visit treats a thrush.
A_THRUSH = re.compile(r"thrush|candidias[ei]s|candidiasis", re.I)

# The adhesive-obstruction template's past surgical history, and the operation a small child can
# plausibly have had. The laparotomy itself stays: the same visit's assessment argues from
# "adhesions from the prior laparotomy", so only its reason moves.
# The anchor is the part all five carriers share: they write it as "a previous laparotomy for a
# stab wound", "a previous midline laparotomy for a stab wound" and "includes a laparotomy for a
# stab wound", so anchoring on the article would have caught one of them by luck of wording.
A_PAST_OPERATION_FOR_ANOTHER_LIFE = "laparotomy for a stab wound"
AS_A_CHILDS_PAST_OPERATION_READS = "laparotomy in infancy for intussusception"
# Below this age a stab wound in the surgical history would have been inflicted on a toddler.
A_STAB_WOUND_NEEDS = 12

# A management recitation that ends with the measure for a group the patient is not in. The
# adult management is complete before the semicolon, and what follows belongs to nobody in the
# room: "...reduce alcohol, caffeine and spicy food; in infants, smaller more frequent feeds and
# upright positioning after feeds" in a twenty-four-year-old's summary.
# The span stops at the branch's own full stop. Anchoring it to the end of the field instead let
# the body cross that stop and swallow every sentence after it: PT000106's summary lost "This was
# the second such episode recorded, with weight 62 kg and temperature 36.9 C".
A_BRANCH_FOR_ANOTHER_AGE = re.compile(r";\s+in (infants?|children)\b[^;.]*\.", re.I)
AN_INFANT_IS_UNDER = 2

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


def as_an_adult_mouth_is_advised(written: str) -> str:
    """One passage of an infant's thrush advice rewritten for a mouth that has teeth in it.

    Args:
        written: The passage.

    Returns:
        The passage, unchanged where it carries none of the advice.
    """
    for pattern, instead in AS_IT_APPLIES_TO_AN_ADULT_MOUTH:
        written = re.sub(pattern, instead, written)
    return written


def the_feeding_advice_settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> int:
    """Put an infant's thrush advice in an adult's note onto advice an adult can follow, in place.

    Args:
        patient: The patient, read for whether an infant's advice belongs.
        encounters: Their visits, corrected in place.

    Returns:
        How many pieces of prose changed.
    """
    if (patient.get("age") or 0) < A_CHILD_IS_UNDER:
        return 0
    changed = 0
    for encounter in encounters:
        strings = list(every_string_about_the_patient(encounter))
        if not any(A_THRUSH.search(written) for _container, _key, written in strings):
            continue
        for container, key, written in strings:
            if not AN_INFANTS_FEEDING_ADVICE.search(written):
                continue
            corrected = as_an_adult_mouth_is_advised(written)
            if corrected != written:
                container[key] = corrected
                changed += 1
    return changed


def the_planned_summary_settled(patient: Dict[str, Any]) -> int:
    """Put the same advice right where the plan recites it, in place.

    The planned summary is a second copy of the visit, written from the same template, so a
    record whose chart is clean can still recite the advice its notes never gave.

    Args:
        patient: The patient, corrected in place.

    Returns:
        How many planned summaries changed.
    """
    if (patient.get("age") or 0) < A_CHILD_IS_UNDER:
        return 0
    changed = 0
    for planned in patient.get("expected_event_timeline") or ():
        written = str(planned.get("encounter_summary") or "")
        if not (A_THRUSH.search(written) and AN_INFANTS_FEEDING_ADVICE.search(written)):
            continue
        corrected = as_an_adult_mouth_is_advised(written)
        if corrected != written:
            planned["encounter_summary"] = corrected
            changed += 1
    return changed


def the_past_operation_settled(patient: Dict[str, Any],
                               encounters: List[Dict[str, Any]]) -> int:
    """Give a child's surgical history an operation a child can have had, in place.

    Args:
        patient: The patient, read for whether the history is one their age can carry.
        encounters: Their visits, corrected in place.

    Returns:
        How many pieces of prose changed.
    """
    age = patient.get("age")
    if age is None or age >= A_STAB_WOUND_NEEDS:
        return 0
    changed = 0
    for encounter in encounters:
        for container, key, written in list(every_string_about_the_patient(encounter)):
            if A_PAST_OPERATION_FOR_ANOTHER_LIFE not in written:
                continue
            container[key] = written.replace(A_PAST_OPERATION_FOR_ANOTHER_LIFE,
                                             AS_A_CHILDS_PAST_OPERATION_READS)
            changed += 1
    return changed


def the_branch_for_another_age_cut(patient: Dict[str, Any]) -> int:
    """Cut a summary's closing branch for a group its own patient is not in, in place.

    A branch written inside the patient's own treatment is left alone: "ascorbic acid 300 mg
    daily for 1 month (100 mg in children)" states the dose this patient gets and the paediatric
    one beside it, and "back blows and abdominal thrusts (chest thrusts in infants)" names the
    manoeuvre's infant variant. Those qualify something that happened; a trailing branch does not.

    Args:
        patient: The patient, corrected in place.

    Returns:
        How many planned summaries changed.
    """
    age = patient.get("age")
    changed = 0
    for planned in patient.get("expected_event_timeline") or ():
        summary = str(planned.get("encounter_summary") or "")
        found = A_BRANCH_FOR_ANOTHER_AGE.search(summary)
        if not found:
            continue
        under = (AN_INFANT_IS_UNDER if found.group(1).lower().startswith("infant")
                 else A_CHILD_IS_UNDER)
        if age is not None and age < under:
            continue
        planned["encounter_summary"] = summary[:found.start()] + "." + summary[found.end():]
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


# The name each repair is reported under. The planned summary is the one that lives in the
# profiles, so it gates its own file's write.
A_SUMMARY_RECITING_THE_TEMPLATE = "an infant's thrush advice recited in an adult's plan"
A_SUMMARY_BRANCHING_FOR_ANOTHER_AGE = "a summary's closing advice for an age the patient is not"
A_PAST_OPERATION_RESTATED = "a surgical history an age could not have had"
AS_A_REWRITE_IS_REPORTED = ("a line claiming a dementia the patient does not have",
                            "a child's assessment cited in an adult's note",
                            "an infant's thrush advice in an adult's note",
                            "an insulin order that never moved",
                            A_SUMMARY_RECITING_THE_TEMPLATE,
                            A_SUMMARY_BRANCHING_FOR_ANOTHER_AGE,
                            A_PAST_OPERATION_RESTATED)
# The repairs that live in the profiles rather than the chart, and so gate that file's write.
AS_A_PROFILE_IS_REWRITTEN = (A_SUMMARY_RECITING_THE_TEMPLATE,
                             A_SUMMARY_BRANCHING_FOR_ANOTHER_AGE)


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Take the six templates out of one cohort's records."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counted = {name: 0 for name in AS_A_REWRITE_IS_REPORTED}
    for patient in patients:
        encounters = emr.get(patient["mrn_no"]) or []
        counted[AS_A_REWRITE_IS_REPORTED[0]] += the_dementia_settled(patient, encounters)
        counted[AS_A_REWRITE_IS_REPORTED[1]] += the_assessment_settled(patient, encounters)
        counted[AS_A_REWRITE_IS_REPORTED[2]] += the_feeding_advice_settled(patient, encounters)
        counted[AS_A_REWRITE_IS_REPORTED[3]] += the_insulin_settled(encounters)
        counted[A_SUMMARY_RECITING_THE_TEMPLATE] += the_planned_summary_settled(patient)
        counted[A_SUMMARY_BRANCHING_FOR_ANOTHER_AGE] += the_branch_for_another_age_cut(patient)
        counted[A_PAST_OPERATION_RESTATED] += the_past_operation_settled(patient, encounters)
    counted = {name: how_many for name, how_many in counted.items() if how_many}
    if dry_run:
        return counted
    if any(counted.get(name) for name in AS_A_REWRITE_IS_REPORTED[:4]
           + (A_PAST_OPERATION_RESTATED,)):
        write(DATA_DIR / emr_file, emr)
    if any(counted.get(name) for name in AS_A_PROFILE_IS_REWRITTEN):
        write(DATA_DIR / patients_file, patients)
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
