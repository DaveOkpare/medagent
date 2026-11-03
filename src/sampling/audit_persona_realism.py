"""
Audits data/patients.json for internal persona-coherence problems a validating
clinician would notice as "this reads unrealistic/off," even though every
field individually passes PatientBiodata's Pydantic validation -- the same
"cross-reference, not per-field" audit category as audit_session_seeds.py and
audit_emr_content.py, one level up: this checks the PERSONA itself, not the
session segments or the EMR content built on top of it.

Checks (each documented at its own function below):
1. Age vs. occupation -- a bare age-band/keyword check, not a real occupation
   taxonomy: flags a clearly adult professional title on a young child, and a
   bare "pupil"/"student" occupation on someone well into adulthood.
2. Age vs. marital_status -- flags Married/Divorced/Widowed under age 15 (a
   deliberately low, conservative threshold: early marriage in the 15-17 band
   is a real, documented regional pattern this dataset should be able to
   represent, so only the clearly-impossible band is flagged).
3. Age vs. education_level -- flags Tertiary education claimed at an age
   before it could plausibly have been completed.
4. consultation_type vs. proxy_details/age coherence -- proxy_details must be
   populated iff consultation_type != SELF; PROXY_MOTHER_CHILD implies a
   child patient, PROXY_ADULT_PARENT implies an older adult patient (both
   generous bounds -- this is a coherence floor, not a strict age cutoff).
5. household_structure vs. age -- flags "husband"/"wife"/"married" language
   in household_structure for a patient too young for check #2 to already
   have flagged via marital_status alone (catches the same problem stated in
   free text instead of the enum field).
6. SocioculturalContext.residence_type vs. displacement_status -- flags the
   direct contradiction (DISPLACED_CAMP residence with a displacement_status
   that explicitly says "not displaced", or the reverse: displacement_status
   describing an IDP/refugee camp while residence_type isn't DISPLACED_CAMP).
7. distance_to_nearest_facility_km vs. residence_type -- generous outlier
   bounds only (an Urban patient >50km from any facility, or a Rural/Displaced
   patient <0.2km from one), not a precise geographic claim.
8. Occupation vs. education_level -- flags an occupation that cannot be
   entered below a level of schooling the record states it below. Only the
   credentialed posts the corpus actually uses are listed: the 513 records
   pairing a sub-secondary schooling with farming, trading, tailoring,
   construction, driving, security or domestic work are what a primary
   schooling reaches, and a transport business, a mine's induna grade and a
   Western Cape farm manager promoted out of the vineyard are too.
9. Name script consistency -- per-nationality character-profile self-
   consistency check (not an external name database): flags a name using a
   script wildly inconsistent with every other patient of the same
   nationality in this corpus (e.g. non-Latin characters where every other
   entry for that nationality is Latin-script).

Fix policy: none of these are auto-fixed -- every one needs a human/clinical
judgment call about what the CORRECT value should be (there's no formula for
"the right occupation" the way there is for complexity tier), so this script
only reports, with full detail written to --report for a follow-up pass.

Usage:
    python src/sampling/audit_persona_realism.py [--report PATH] [--examples N]
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.patients_store import load_patients

_ADULT_PROFESSIONAL_KEYWORDS = (
    "accountant", "engineer", "doctor", "lawyer", "driver", "manager", "teacher", "nurse",
    "farmer", "trader", "mechanic", "electrician", "civil servant", "banker", "professor",
    "pilot", "surgeon", "police", "soldier", "clerk", "secretary", "administrator", "technician",
    "consultant", "supervisor", "executive", "entrepreneur", "businessman", "businesswoman",
)
_CHILD_OCCUPATION_KEYWORDS = ("pupil", "student", "schoolchild", "preschooler", "infant", "toddler", "none", "not applicable")
# The ages a school occupation can belong to, as (youngest, oldest). A single bound of twenty for
# all of them was wrong at both ends. At the top it assumed schooling that runs on time: over-age
# enrolment is routine across this corpus's countries, and the five personas it faulted are
# secondary students of twenty to twenty-four in rural Guinea, urban Uganda and Ethiopia and a
# Nigerian informal settlement. At the bottom there was no bound at all, which let eleven
# personas be schoolchildren at an age no child is at school: a toddler of seventeen months and
# three three-year-olds recorded as secondary students, and a seven-year-old in secondary school.
_THE_AGES_A_SCHOOL_BELONGS_TO = {
    "preschooler": (2, 7),
    # The corpus spells it "None (pre-school age)" and "Not yet in school", which "preschooler"
    # does not match, so a child of ten and one of eleven were recorded as pre-school and nothing
    # reported it. Both carried Primary Education beside it, which is what gave them away.
    "pre-school": (2, 7),
    "not yet in school": (0, 7),
    "primary school pupil": (5, 19),
    "schoolchild": (5, 19),
    "secondary school student": (10, 25),
}
_BARE_STUDENT_KEYWORDS = tuple(_THE_AGES_A_SCHOOL_BELONGS_TO)

_FAMILY_KEYWORDS = ("husband", "wife", "married", "spouse")


def check_age_occupation(age: float, occupation: str) -> Optional[str]:
    """Whether a persona's occupation belongs to somebody of their age.

    Args:
        age: The age the record states.
        occupation: The occupation it states beside it.

    Returns:
        The mismatch, or `None` where the two can belong together.
    """
    occ_lower = occupation.lower()
    if age < 10 and any(k in occ_lower for k in _ADULT_PROFESSIONAL_KEYWORDS):
        return f"age {age} with adult-professional occupation '{occupation}'"
    for school, (youngest, oldest) in _THE_AGES_A_SCHOOL_BELONGS_TO.items():
        if school in occ_lower and not youngest <= age <= oldest:
            return (f"age {age} with a school occupation '{occupation}' that belongs to "
                    f"{youngest}-{oldest}")
    return None


# What a record says of a child's marital status. "Single (minor)" is eighty-three records' way of
# saying single and saying why, which is not a fault for saying it in three words.
_A_CHILD_IS_UNMARRIED = ("single", "single (minor)", "not applicable", "n/a")


def check_age_marital_status(age: float, marital_status: str) -> Optional[str]:
    ms_lower = marital_status.strip().lower()
    if age < 15 and not any(said in ms_lower for said in _A_CHILD_IS_UNMARRIED):
        return f"age {age} with marital_status '{marital_status}'"
    return None


def check_age_education(age: float, education_level: str) -> Optional[str]:
    if age < 18 and "tertiary" in education_level.lower():
        return f"age {age} with education_level '{education_level}'"
    return None


# How much schooling each level attests, so that a post wanting post-primary training is
# satisfied by a secondary certificate or a technical diploma alike.
_HOW_MUCH_SCHOOLING = (("no formal", 0), ("informal", 0), ("primary", 1), ("secondary", 2),
                       ("vocational", 2), ("tertiary", 3))
_POST_PRIMARY_TRAINING = 2
_A_DEGREE = 3
# The schooling a post cannot be held below, keyed by the word the corpus's own occupations use
# for it. Matched on whole words at both ends: "\bair" reads "Hairdresser" as cabin crew and
# "\bpastor" reads "Retired pastoralist" as a minister.
_THE_SCHOOLING_A_POST_NEEDS = {
    "accountant": _POST_PRIMARY_TRAINING, "administrator": _POST_PRIMARY_TRAINING,
    "analyst": _POST_PRIMARY_TRAINING, "bank manager": _POST_PRIMARY_TRAINING,
    "civil servant": _POST_PRIMARY_TRAINING, "clerk": _POST_PRIMARY_TRAINING,
    "coordinator": _POST_PRIMARY_TRAINING, "engineer": _POST_PRIMARY_TRAINING,
    "graphic designer": _POST_PRIMARY_TRAINING, "human resources": _POST_PRIMARY_TRAINING,
    "journalist": _POST_PRIMARY_TRAINING, "laboratory": _POST_PRIMARY_TRAINING,
    "ministry official": _POST_PRIMARY_TRAINING, "nurse": _POST_PRIMARY_TRAINING,
    "project manager": _POST_PRIMARY_TRAINING, "teacher": _POST_PRIMARY_TRAINING,
    "technician": _POST_PRIMARY_TRAINING, "technologist": _POST_PRIMARY_TRAINING,
    "veterinary": _POST_PRIMARY_TRAINING,
    "architect": _A_DEGREE, "lawyer": _A_DEGREE, "lecturer": _A_DEGREE, "pharmacist": _A_DEGREE,
}


def how_much_schooling(education_level: str) -> Optional[int]:
    """How much schooling a level attests, or `None` for a level this table does not rank."""
    stated = education_level.lower()
    return next((rank for named, rank in _HOW_MUCH_SCHOOLING if named in stated), None)


def check_occupation_education(occupation: str, education_level: str) -> Optional[str]:
    """Whether a persona's schooling reaches the post their occupation names.

    Args:
        occupation: The post the record states.
        education_level: The schooling it states beside it.

    Returns:
        The shortfall, or `None` where the schooling reaches the post or the post is one of the
        many reached without any.
    """
    reached = how_much_schooling(education_level)
    if reached is None:
        return None
    for post, needed in _THE_SCHOOLING_A_POST_NEEDS.items():
        if reached < needed and re.search(rf"\b{post}\b", occupation, re.I):
            return (f"occupation '{occupation}' cannot be held with education_level "
                    f"'{education_level}'")
    return None


def check_consultation_proxy(consultation_type: str, proxy_details: Optional[str], age: float) -> Optional[str]:
    is_self = consultation_type == "Patient querying for self"
    if is_self and proxy_details:
        return f"consultation_type is SELF but proxy_details is populated: '{proxy_details}'"
    if not is_self and not proxy_details:
        return f"consultation_type '{consultation_type}' but proxy_details is empty"
    if "Mother / Father" in consultation_type and age > 17:
        return f"PROXY_MOTHER_CHILD consultation_type but patient age is {age}"
    if "Adult child" in consultation_type and age < 40:
        return f"PROXY_ADULT_PARENT consultation_type but patient age is {age}"
    return None


def check_household_age(age: float, household_structure: str) -> Optional[str]:
    hs_lower = household_structure.lower()
    if age < 15 and any(k in hs_lower for k in _FAMILY_KEYWORDS):
        return f"age {age} with household_structure implying a spouse: '{household_structure}'"
    return None


def check_displacement(residence_type: str, displacement_status: Optional[str]) -> Optional[str]:
    ds_lower = (displacement_status or "").lower()
    if residence_type == "IDP / Refugee Camp Settlement" and "not displaced" in ds_lower:
        return f"residence_type is a displaced-persons camp but displacement_status says '{displacement_status}'"
    if residence_type != "IDP / Refugee Camp Settlement" and ("idp" in ds_lower or "refugee camp" in ds_lower):
        return f"displacement_status describes a camp ('{displacement_status}') but residence_type is '{residence_type}'"
    return None


def check_distance(residence_type: str, distance_km: Optional[float]) -> Optional[str]:
    if distance_km is None:
        return None
    if residence_type == "Urban" and distance_km > 50:
        return f"residence_type Urban but distance_to_nearest_facility_km is {distance_km}"
    if residence_type in ("Rural", "IDP / Refugee Camp Settlement") and distance_km < 0.2:
        return f"residence_type '{residence_type}' but distance_to_nearest_facility_km is only {distance_km}"
    return None


_NON_LATIN_RE = re.compile(r"[^\x00-\x7FÀ-ſ‘’“”\-' .]")


def check_name_script(name: str, nationality: str, nationality_has_nonlatin: Dict[str, bool]) -> Optional[str]:
    has_nonlatin = bool(_NON_LATIN_RE.search(name))
    if has_nonlatin and not nationality_has_nonlatin.get(nationality, False):
        return f"name '{name}' uses non-Latin characters, inconsistent with every other {nationality} patient in this corpus"
    return None


def audit(patients: List[Dict[str, Any]]) -> Dict[str, Any]:
    counts: Counter = Counter()
    flagged: Dict[str, List[str]] = defaultdict(list)

    # For the name-script check: does ANY other patient of this nationality use non-Latin script?
    by_nat: Dict[str, List[str]] = defaultdict(list)
    for p in patients:
        by_nat[p["nationality"]].append(p["name"])
    nationality_has_nonlatin = {
        nat: any(_NON_LATIN_RE.search(n) for n in names) for nat, names in by_nat.items()
    }

    for p in patients:
        mrn_no = p["mrn_no"]
        age = p["age"]
        sc = p["sociocultural"]

        checks = [
            ("age_occupation", check_age_occupation(age, p["occupation"])),
            ("age_marital_status", check_age_marital_status(age, p["marital_status"])),
            ("age_education", check_age_education(age, sc["education_level"])),
            ("occupation_education", check_occupation_education(p["occupation"], sc["education_level"])),
            ("consultation_proxy", check_consultation_proxy(p["consultation_type"], p.get("proxy_details"), age)),
            ("household_age", check_household_age(age, sc["household_structure"])),
            ("displacement", check_displacement(sc["residence_type"], sc.get("displacement_status"))),
            ("distance", check_distance(sc["residence_type"], sc.get("distance_to_nearest_facility_km"))),
            ("name_script", check_name_script(p["name"], p["nationality"], nationality_has_nonlatin)),
        ]
        for key, issue in checks:
            if issue:
                counts[key] += 1
                flagged[mrn_no].append(f"{key}: {issue}")

    return {"counts": counts, "flagged": flagged}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=str, default=None)
    parser.add_argument("--examples", type=int, default=15)
    args = parser.parse_args()

    patients = load_patients()
    print(f"Auditing {len(patients)} patient personas...")

    result = audit(patients)
    print("\nIssue counts:")
    for k, v in result["counts"].most_common():
        print(f"  {k}: {v}")

    n_flagged = len(result["flagged"])
    print(f"\n{n_flagged}/{len(patients)} patients have >=1 flagged issue.")

    if args.examples:
        print(f"\nExample flagged patients (first {args.examples}):")
        for mrn_no, issues in list(result["flagged"].items())[:args.examples]:
            print(f"  {mrn_no}:")
            for line in issues:
                print(f"    - {line}")

    if args.report:
        Path(args.report).write_text(json.dumps({
            "counts": dict(result["counts"]),
            "flagged": result["flagged"],
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nFull report written to {args.report}")


if __name__ == "__main__":
    main()
