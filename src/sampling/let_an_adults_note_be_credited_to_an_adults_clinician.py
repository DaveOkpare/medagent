"""Credit an adult's visit to a clinician an adult would be seen by.

Three hundred and sixty-nine visits are authored by a paediatric cadre, and fifty-three of them
belong to patients who were eighteen or older on the day: a paediatrician admitting an
eighty-nine-year-old for amputee rehabilitation, a paediatric clinical officer treating an
eighty-six-year-old's soil-transmitted helminthiasis, a paediatric nurse seeing a
twenty-two-year-old's urinary tract infection. The eight visits between fifteen and eighteen stay,
because paediatrics covers an adolescent in most of the systems this corpus describes.

The specialty is almost always the only paediatric thing about these notes -- the history, the
examination and the orders read for the adult they belong to -- so the field is what moves, and it
moves inside its own cadre's enum. `schema.profession` gives each cadre its own list, and only
`Doctor` carries a `facility_tier`, which every author in the corpus has; what tells the cadres
apart is the name. All 149 "Clinical Officer - Pediatrics & Child Health" authors and all three
"Pediatric Nurse" authors are written without a title, and all 99 "Pediatrics", 75 "Pediatric" and
43 "Pediatric/Malnutrition Specialist" authors are written as "Dr.", which makes the last three a
doctor's specialty spelled three ways rather than a physiotherapist's or a nutritionist's.

So a clinical officer becomes a "General Clinical Officer", which is what 2,013 of the corpus's
other clinical officers are, and a paediatric nurse becomes a "General/Staff Nurse", which is what
428 of its other nurses are. A doctor takes the specialty the corpus itself gives that condition in
adults, counted over every other adult visit and requiring at least three of them: cellulitis goes
to Dermatology, which authors 33 of the corpus's adult cellulitis visits against 11 for a
generalist; a urinary tract infection goes to the generalist, which authors 147. Where a condition
has fewer than three adult precedents the setting decides, and where neither does the generalist
does. Nothing here is invented: every replacement is a value the corpus already uses for that
illness or that place, including where its majority is not the one a clinician would expect --
amputee rehabilitation is authored by Emergency Medicine in 25 of its 33 adult visits, and the
operating room by Emergency Medicine in 47 against Internal Medicine's 46.

Twenty-two visits become a general clinical officer, twenty-one a generalist, seven emergency
medicine, one internal medicine, one dermatology and one a staff nurse.

What this pass does not touch: the 3,503 author roles whose specialty is outside the `Doctor` enum
at all. Two thousand six hundred and thirty-two of them carry no title, so they are the clinical
officers, nurses, physician associates and physiotherapists the corpus deliberately writes notes
for, and `facility_tier` sitting on all of them is a looseness in the schema rather than a fault in
the data. `fix_author_cadre_mismatch` already settled the 41 that were doctors holding a
non-clinical cadre's specialty.

Usage:
    python src/sampling/let_an_adults_note_be_credited_to_an_adults_clinician.py [--dry-run]
"""

import argparse
import json
import re
import sys
import typing
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from schema.profession import Doctor

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("emr.json", "patients.json"),
                "eval": ("emr_eval.json", "patient_eval.json")}
# Every specialty the Doctor model allows, which is what a doctor's may become.
A_DOCTORS_SPECIALTY = frozenset(typing.get_args(Doctor.model_fields["specialty"].annotation))
# The paediatric specialty of each cadre the corpus writes notes for.
A_PAEDIATRIC_SPECIALTY = frozenset({
    "Pediatrics", "Pediatric", "Pediatric/Malnutrition Specialist",
    "Clinical Officer - Pediatrics & Child Health", "Pediatric Nurse"})
# Where a cadre has its own general specialty, it keeps the cadre and takes that.
AS_A_CADRE_KEEPS_ITS_OWN = {
    "Clinical Officer - Pediatrics & Child Health": "General Clinical Officer",
    "Pediatric Nurse": "General/Staff Nurse"}
# Paediatrics covers an adolescent, so only a patient this old needs an adult's clinician.
AN_ADULT = 18.0
# How many other adult visits a condition needs before its majority decides.
A_CONDITION_MUST_BE_SEEN = 3
A_GENERALIST = "General Practitioner / Family Medicine"
A_YEAR_OF = {"year": 1.0, "month": 1 / 12, "week": 1 / 52, "day": 1 / 365.25}
AN_OFFSET = re.compile(r"-?(\d+(?:\.\d+)?)\s*(year|month|week|day)s?")

# What the census above found, so that a test can hold the corpus to it.
# Two fewer since: PT000481's visits 2 and 3, a newborn's diaper dermatitis and feeding
# difficulty dated inside the admission still running, were dropped by
# `let_a_visit_the_record_cannot_place_be_dropped`, and a paediatric cadre authored both.
VISITS_A_PAEDIATRIC_CADRE_AUTHORED = 367
OF_THOSE_WHOSE_PATIENT_WAS_AN_ADULT = 53
OF_THOSE_BETWEEN_FIFTEEN_AND_EIGHTEEN = 8
AUTHOR_ROLES_OUTSIDE_THE_DOCTOR_ENUM = 3503
OF_THOSE_WITH_NO_TITLE = 2632


def the_years_before(offset: Any) -> float:
    """How long before today a visit's date offset puts it.

    Args:
        offset: The offset as the metadata holds it.

    Returns:
        The interval in years.
    """
    return sum(float(figure) * A_YEAR_OF[unit]
               for figure, unit in AN_OFFSET.findall(str(offset or "")))


def the_age_at(record: Dict[str, Any], visit: Dict[str, Any]) -> float:
    """How old the patient was at one visit.

    Args:
        record: The patient, read for the header age.
        visit: The visit, read for its date offset.

    Returns:
        The age in years.
    """
    return float(record.get("age") or 0) - the_years_before(
        (visit.get("metadata") or {}).get("date_offset"))


def the_specialty_of(visit: Dict[str, Any]) -> str:
    """The specialty the visit's author is credited with.

    Args:
        visit: The visit.

    Returns:
        The specialty, or the empty string.
    """
    return str(((visit.get("note") or {}).get("author_role") or {}).get("specialty") or "")


def it_needs_an_adults_clinician(record: Dict[str, Any], visit: Dict[str, Any]) -> bool:
    """Whether one visit is an adult's credited to a paediatric cadre.

    Args:
        record: The patient.
        visit: The visit.

    Returns:
        Whether the author's specialty has to move.
    """
    return (the_age_at(record, visit) >= AN_ADULT
            and the_specialty_of(visit) in A_PAEDIATRIC_SPECIALTY)


def the_specialties_the_corpus_gives(cohorts: Any) -> Tuple[Dict[Any, Counter], Dict[Any, Counter]]:
    """What specialty the corpus credits each adult condition and setting to.

    Only a doctor's own specialties are counted, because a doctor's is what the vote decides, and
    the visits this pass is about are left out so that the fault cannot vote for itself.

    Args:
        cohorts: Each cohort's chart paired with its patients by record number.

    Returns:
        The votes by linked condition and the votes by care setting.
    """
    by_condition: Dict[Any, Counter] = defaultdict(Counter)
    by_setting: Dict[Any, Counter] = defaultdict(Counter)
    for chart, by_record in cohorts:
        for mrn, visits in chart.items():
            record = by_record.get(mrn)
            if record is None:
                continue
            for visit in visits:
                if the_age_at(record, visit) < AN_ADULT:
                    continue
                specialty = the_specialty_of(visit)
                if specialty in A_PAEDIATRIC_SPECIALTY or specialty not in A_DOCTORS_SPECIALTY:
                    continue
                metadata = visit.get("metadata") or {}
                by_condition[metadata.get("linked_condition")][specialty] += 1
                by_setting[metadata.get("setting")][specialty] += 1
    return by_condition, by_setting


def the_commonest_of(votes: Counter, least: int) -> Optional[str]:
    """The specialty a vote settles on, or `None` where too few support it.

    A tie goes to the alphabetically first, so that the answer does not depend on the order the
    corpus happens to be read in.

    Args:
        votes: How often each specialty authors this condition or setting.
        least: How many visits the winner needs.

    Returns:
        The specialty, or `None`.
    """
    if not votes:
        return None
    best = max(votes.values())
    if best < least:
        return None
    return sorted(name for name, count in votes.items() if count == best)[0]


def the_clinician_an_adult_would_see(visit: Dict[str, Any], by_condition: Dict[Any, Counter],
                                     by_setting: Dict[Any, Counter]) -> str:
    """The specialty one adult visit should be credited to.

    Args:
        visit: The visit.
        by_condition: The votes by linked condition.
        by_setting: The votes by care setting.

    Returns:
        The specialty, which is always one the corpus already uses.
    """
    specialty = the_specialty_of(visit)
    if specialty in AS_A_CADRE_KEEPS_ITS_OWN:
        return AS_A_CADRE_KEEPS_ITS_OWN[specialty]
    metadata = visit.get("metadata") or {}
    settled = the_commonest_of(by_condition.get(metadata.get("linked_condition")) or Counter(),
                               A_CONDITION_MUST_BE_SEEN)
    if settled is not None:
        return settled
    return the_commonest_of(by_setting.get(metadata.get("setting")) or Counter(), 1) or A_GENERALIST


def the_visits_a_paediatric_cadre_wrote_for_an_adult(
        record: Dict[str, Any], encounters: Any) -> List[Tuple[int, str]]:
    """Every visit of one patient that is an adult's and credited to a paediatric cadre.

    Args:
        record: The patient.
        encounters: Their visits.

    Returns:
        One row per visit, as the event index and the specialty it is credited to.
    """
    return [((visit.get("metadata") or {}).get("event_index"), the_specialty_of(visit))
            for visit in encounters or () if it_needs_an_adults_clinician(record, visit)]


def credited_to_an_adults_clinician(record: Dict[str, Any], visit: Dict[str, Any],
                                    by_condition: Dict[Any, Counter],
                                    by_setting: Dict[Any, Counter]) -> Optional[str]:
    """Credit one visit to a clinician an adult would see, in place.

    Args:
        record: The patient.
        visit: The visit, whose author is corrected.
        by_condition: The votes by linked condition.
        by_setting: The votes by care setting.

    Returns:
        The specialty written, or `None` where the visit needed none.
    """
    if not it_needs_an_adults_clinician(record, visit):
        return None
    settled = the_clinician_an_adult_would_see(visit, by_condition, by_setting)
    ((visit.get("note") or {}).get("author_role") or {})["specialty"] = settled
    return settled


def _settle(dry_run: bool) -> Dict[str, int]:
    """Credit every adult's visit to a clinician an adult would see."""
    charts, rosters = {}, {}
    for cohort, (chart_file, record_file) in COHORT_FILES.items():
        charts[cohort] = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
        rosters[cohort] = {record["mrn_no"]: record for record in
                           json.loads((DATA_DIR / record_file).read_text(encoding="utf-8"))}
    by_condition, by_setting = the_specialties_the_corpus_gives(
        [(charts[cohort], rosters[cohort]) for cohort in COHORT_FILES])
    counted: Counter = Counter()
    for cohort in COHORT_FILES:
        for mrn, visits in charts[cohort].items():
            record = rosters[cohort].get(mrn)
            if record is None:
                continue
            for visit in visits:
                settled = credited_to_an_adults_clinician(record, visit, by_condition, by_setting)
                if settled is not None:
                    counted[settled] += 1
    if counted and not dry_run:
        for cohort, (chart_file, _) in COHORT_FILES.items():
            write(DATA_DIR / chart_file, charts[cohort])
    return dict(counted)


def main() -> None:
    """Let an adult's note be credited to an adult's clinician."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps(_settle(arguments.dry_run), indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
