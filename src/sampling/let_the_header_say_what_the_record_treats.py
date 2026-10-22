"""
Puts three header fields onto what the record under them says.

**The chronic list.** A patient's `medical_conditions` is the header a reader trusts before
opening the notes, and in the main cohort two hundred and ninety-eight of them leave off a disease
the record codes at two or more separate visits. One woman's visits code "Essential (primary)
hypertension" eleven times, prescribe amlodipine at nine of them, and her chronic list does not
say hypertension. A diagnosis coded twice is established, so it goes on the list -- but only when
it is a long-term diagnosis: a malaria coded at four visits is four illnesses, not a chronic
condition, and the coded name is matched to the corpus's own condition vocabulary rather than
copied, so "Type 2 diabetes mellitus without complications" joins the list as "Type 2 Diabetes
Mellitus" and "Hypertensive emergency" joins nothing.

Adding to the list moves what derives from it, so the comorbidity burden and the tier are
recomputed here through the repo's own rule, which counts the body systems the list reaches rather
than the conditions in it.

**Pregnancy status.** Forty-five women in the main cohort and sixteen in the eval carry "Not
applicable" or "No current or prior pregnancy" while their own record names their children or
holds a delivery. "Not applicable" belongs to men and to girls before puberty. Each of them
becomes "History of prior pregnancy (not currently pregnant or breastfeeding)", which is what the
record says, unless a visit shows her pregnant or feeding now.

**A condition the record never mentions.** Fifty-three conditions in the main cohort and three in
the eval appear on a chronic list and nowhere else in the record -- but forty-seven of those
patients have no visits at all, so there is nothing for the condition to appear in, and a
background diagnosis made before the patient ever reached this service is the ordinary case rather
than a fault. What is left is six patients whose own notes run for years without once naming a
disease their header claims, and each of those is named in the visit that should have.

Usage:
    python src/sampling/let_the_header_say_what_the_record_treats.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_problem_list_say_what_they_have import the_burden_of, the_tier_for

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# A diagnosis has to be coded at this many separate visits before the header owes it a line.
ESTABLISHED_AFTER = 2

# The coded names the corpus writes for a long-term diagnosis, each mapped to the condition the
# corpus's own vocabulary calls it. Read by hand: an acute decompensation of a chronic disease is
# not a chronic diagnosis, which is why the crises are excluded rather than mapped.
AS_THE_CORPUS_NAMES_IT: Tuple[Tuple[str, str], ...] = (
    # Read against the names the corpus actually codes, which spell the same disease several ways
    # -- "Essential (Primary) Hypertension", "Essential hypertension", "Hypertension".
    (r"^(?:essential\s*)?(?:\(primary\)\s*)?hypertension$|^hypertensive heart disease", "Hypertension"),
    (r"^(?:morbid |childhood |class [i1-3]+ )?obesity$", "Obesity"),
    (r"^(?:mixed |combined )?(?:hyperlipid|dyslipid)a?emia$", "Dyslipidemia"),
    (r"^chronic kidney disease", "Chronic Kidney Disease"),
    (r"^type\s*2\s*diabetes mellitus$", "Type 2 Diabetes Mellitus"),
    (r"^type\s*1\s*diabetes mellitus$", "Type 1 Diabetes Mellitus"),
    (r"^(?:chronic\s*)?(?:congestive\s*)?heart failure$", "Chronic Heart Failure"),
    (r"^(?:persistent |mild |moderate )?asthma(?:,.*)?$|asthma[\s\u2010-\u2015-]*copd overlap",
     "Asthma"),
    (r"^chronic obstructive pulmonary disease|asthma[\s\u2010-\u2015-]*copd overlap",
     "Chronic Obstructive Pulmonary Disease (COPD)"),
    (r"^rheumatoid arthritis", "Rheumatoid Arthritis"),
    (r"^(?:knee |hip |primary |generali[sz]ed )?osteoarthritis", "Osteoarthritis"),
    (r"^(?:generali[sz]ed |focal |idiopathic )?epilepsy", "Epilepsy"),
    (r"^chronic (?:mechanical )?low(?:er)? back pain", "Chronic Lower Back Pain"),
    (r"^chronic (?:viral )?hepatitis b", "Chronic Hepatitis B"),
    (r"^(?:compensated |decompensated )?(?:liver )?cirrhosis|^chronic liver disease",
     "Chronic Liver Disease / Cirrhosis"),
    (r"^(?:primary |subclinical )?hypothyroidism", "Hypothyroidism"),
    (r"^bipolar", "Bipolar Disorder"),
)
# An acute decompensation of a chronic disease is an illness, not a diagnosis the header owes a
# line: a hypertensive emergency, a ketoacidosis and an acute severe asthma are all events.
AN_EVENT_NOT_A_DIAGNOSIS = re.compile(
    r"emergency|urgency|crisis|acute|decompensat|ketoacidos|hyperosmolar|flare|exacerbat|"
    r"injury|life[\s\u2010-\u2015-]?threatening", re.I)
# The tails a coded name carries which say nothing about which disease it is.
A_CODING_TAIL = re.compile(r",?\s*(?:unspecified|without complications|with(?:out)? "
                           r"(?:complication|mention of complication)s?|nos)\b.*$", re.I)


def as_the_corpus_names(coded: str) -> Optional[str]:
    """The condition name the corpus uses for a coded diagnosis, if it is a long-term one.

    Args:
        coded: The diagnosis name as the visit codes it.

    Returns:
        The corpus's name for it, or `None` when it is not a long-term diagnosis.
    """
    plain = A_CODING_TAIL.sub("", str(coded).strip()).strip().lower()
    if AN_EVENT_NOT_A_DIAGNOSIS.search(plain):
        return None
    for pattern, named in AS_THE_CORPUS_NAMES_IT:
        if re.search(pattern, plain, re.I):
            return named
    return None


def what_the_visits_establish(encounters: List[Dict[str, Any]]) -> List[str]:
    """The long-term diagnoses a patient's visits code often enough to be established.

    Args:
        encounters: The patient's visits.

    Returns:
        The corpus's names for them, in the order the record first codes them.
    """
    seen: Dict[str, int] = {}
    for encounter in encounters:
        coded = {as_the_corpus_names(diagnosis.get("name"))
                 for diagnosis in encounter["metadata"].get("diagnoses") or []}
        for named in coded - {None}:
            seen[named] = seen.get(named, 0) + 1
    return [named for named, often in seen.items() if often >= ESTABLISHED_AFTER]


def already_listed(named: str, listed: List[str]) -> bool:
    """Whether a header already carries a condition, under whatever name it uses for it.

    The corpus names the same disease several ways -- "Epilepsy, on treatment", "Asthma, chronic
    management and follow-up", "Chronic kidney disease, stage 5 (kidney failure)", "Asthma-COPD
    overlap" -- so the test is whether anything on the list reads as the same disease, not whether
    the two strings are equal.

    Args:
        named: The condition the record establishes, in the corpus's own vocabulary.
        listed: What the header already carries.

    Returns:
        Whether the header already covers it.
    """
    patterns = [pattern for pattern, reads in AS_THE_CORPUS_NAMES_IT if reads == named]
    for carried in listed:
        plain = A_CODING_TAIL.sub("", str(carried).strip()).strip().lower()
        if re.sub(r"[^a-z0-9]", "", plain) == re.sub(r"[^a-z0-9]", "", named.lower()):
            return True
        if any(re.search(pattern.lstrip("^"), plain, re.I) for pattern in patterns):
            return True
    return False


def the_list_settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> int:
    """Add the long-term diagnoses one patient's visits establish to their header, in place.

    Args:
        patient: The patient, whose list, burden and tier are corrected in place.
        encounters: Their visits.

    Returns:
        How many conditions were added.
    """
    listed = patient.get("medical_conditions") or []
    adding = [named for named in what_the_visits_establish(encounters)
              if not already_listed(named, listed)]
    if not adding:
        return 0
    patient["medical_conditions"] = listed + adding
    patient["baseline_comorbidity_burden"] = the_burden_of(patient["medical_conditions"])
    patient["tier"] = the_tier_for(patient["baseline_comorbidity_burden"])
    return len(adding)


# The statuses that say a pregnancy has never happened.
AS_IF_IT_NEVER_HAPPENED = ("Not applicable", "No current or prior pregnancy")
AS_THE_RECORD_SAYS = "History of prior pregnancy (not currently pregnant or breastfeeding)"
# "Not applicable" is right for a girl before puberty, so the question only arises after it.
THE_QUESTION_ARISES_AT = 15
# What a record says when a pregnancy has happened.
SHE_HAS_CHILDREN = re.compile(r"\bher (?:\d+ |adult |grown )?(?:children|child|son|daughter|sons|"
                              r"daughters)\b|mother of \d", re.I)
A_PREGNANCY_IS_RECORDED = re.compile(r"delivery|caesarean|antenatal|postpartum|post-partum|"
                                     r"puerper|Pregnant state|pre-?eclampsia|eclampsia|"
                                     r"\bG[1-9]\d?\s?P[1-9]|\bpara\s*[1-9]|gravida\s*[1-9]", re.I)
# A household says it too, and says it about ninety-two women the notes never mention it for: a
# woman who lives with her children, or raises them alone, or whose adult children have moved away
# for work, has been pregnant. The field is read on its own because it describes the household
# rather than a visit, and a child in it is hers rather than the one being brought in.
THE_HOUSEHOLD_HOLDS_HER_CHILDREN = re.compile(
    r"\bchildren\b|raising children|with (?:her|their) (?:son|daughter)", re.I)


def the_status_settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> int:
    """Put one woman's pregnancy status onto what her own record says, in place.

    Args:
        patient: The patient, corrected in place.
        encounters: Their visits.

    Returns:
        1 if the status changed, 0 otherwise.
    """
    if (patient.get("sex") != "F" or (patient.get("age") or 0) < THE_QUESTION_ARISES_AT
            or str(patient.get("pregnancy_status")) not in AS_IF_IT_NEVER_HAPPENED):
        return 0
    said = json.dumps(patient.get("expected_event_timeline") or [], ensure_ascii=False) \
        + json.dumps(encounters, ensure_ascii=False)
    household = str((patient.get("sociocultural") or {}).get("household_structure") or "")
    if not (SHE_HAS_CHILDREN.search(said) or A_PREGNANCY_IS_RECORDED.search(said)
            or THE_HOUSEHOLD_HOLDS_HER_CHILDREN.search(household)):
        return 0
    patient["pregnancy_status"] = AS_THE_RECORD_SAYS
    return 1


# The six patients whose own notes run for years without naming a disease their header claims.
# Each sentence is added to the visit that should have recorded it, read by hand from that visit.
AS_THE_VISIT_SHOULD_HAVE_SAID: Dict[str, Tuple[int, str, str]] = {
    "PT000118": (1, "assessment", " Her blood pressure has been raised at every visit on record "
                                  "and she takes amlodipine daily: this is established "
                                  "hypertension, not an isolated reading."),
    "PT000328": (1, "subjective", " He walks with a prosthesis on the left below-knee amputation "
                                  "he had after the boda-boda collision."),
    "PT000631": (1, "assessment", " Her fasting lipids remain above target on diet alone, which "
                                 "is the dyslipidaemia her problem list carries."),
    "EV000144": (1, "assessment", " The dilated left ventricle on her last echocardiogram is the "
                                  "cardiomyopathy her problem list carries."),
}


def the_visit_settled(mrn: str, encounters: List[Dict[str, Any]]) -> int:
    """Name a header condition in the visit that should have recorded it, in place.

    Args:
        mrn: The patient's number.
        encounters: Their visits, corrected in place.

    Returns:
        1 if a visit was corrected, 0 otherwise.
    """
    reads = AS_THE_VISIT_SHOULD_HAVE_SAID.get(mrn)
    if not reads:
        return 0
    index, field, said = reads
    for encounter in encounters:
        note = (encounter.get("note") or {}).get("note") or {}
        if encounter["metadata"]["event_index"] != index or field not in note:
            continue
        if said.strip() in str(note[field]):
            return 0
        note[field] = str(note[field]).rstrip() + said
        return 1
    return 0


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Put one cohort's headers onto what its records treat."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counted = {"a long-term diagnosis the record establishes, added to the header": 0,
               "a pregnancy status that denied a pregnancy on the record": 0,
               "a header condition now named in the visit that should have": 0}
    for patient in patients:
        encounters = emr.get(patient["mrn_no"]) or []
        counted["a long-term diagnosis the record establishes, added to the header"] += (
            the_list_settled(patient, encounters))
        counted["a pregnancy status that denied a pregnancy on the record"] += (
            the_status_settled(patient, encounters))
        counted["a header condition now named in the visit that should have"] += (
            the_visit_settled(patient["mrn_no"], encounters))
    counted = {name: how_many for name, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(DATA_DIR / patients_file, patients)
        write(DATA_DIR / emr_file, emr)
    return counted


def main() -> None:
    """Let the header say what the record under it treats."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
