"""Let every occupation answer to the schooling the record gives beside it.

A persona states its schooling twice: once as `sociocultural.education_level` and once as the
`occupation` standing next to it. Across 1,951 records the two agree 1,938 times. Thirteen
disagree, and they split by which of the two the patient's own age allows.

Eight name a post that cannot be entered without a certificate while recording a schooling below
it. A Nigerian ministry official of 51 and a marketing coordinator of 28 carry Primary Education
where the officer and coordinator cadres both take a school certificate as their floor; a
construction project manager of 39, a Zambian mining company's human resources officer of 22 and a
freelance graphic designer of 24 carry Primary or no formal schooling where each post is reached
through a technical diploma; and a retired schoolteacher of 79 carries Primary Education, when
the Grade II teacher training that admitted primary leavers in his day was itself post-primary.
The eighth runs the other way: a South African of 14 attends primary school under No Formal
Education, which his own attendance contradicts. In each the occupation is possible at that age
and the schooling is not high enough to reach it, so the schooling rises to the level the post
takes.

Five say the child has not started school while recording that they have been. Four carry
"None (pre-school age)" and one "Not yet in school" beside Primary Education, at 6, 6, 6, 10 and
11 -- an occupation left behind when the record aged, since Primary Education is the thing a
pre-school child does not have. Here the schooling is right for the age and the occupation is
not, so the occupation becomes the schooling they are in.

Which level a post takes is never raised past what the record's `health_literacy` allows. Tertiary
Education sits beside Low Health Literacy in none of the corpus's 1,951 records, while Secondary
and Vocational sit beside all three literacies, so every row here lands on one of those two and no
conversation's register has to move with it.

The 513 records holding a sub-secondary schooling beside an occupation reached without one are
left: the subsistence farmers, apprentice tailors, bricklayers, security guards, hairdressers,
truck drivers, petty traders and fishermen are what a primary schooling reaches, and so are the
transport business a Nigerian ran, the induna grade a South African mine ran its workforce
through, and the Western Cape farm manager promoted out of the vineyard. The 11 secondary students
recorded under Primary Education are right too: the field is the highest level completed, which
for somebody still in secondary school is primary.

Usage:
    python src/sampling/let_an_occupation_answer_to_the_schooling_it_needs.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_PATIENTS = {"main": "patients.json", "eval": "patient_eval.json"}

# The schooling a record may be raised to without moving its literacy. Tertiary is absent on
# purpose: it sits beside Low Health Literacy in none of the corpus's records, and literacy is
# what the conversations were written to.
A_SCHOOL_CERTIFICATE = "Secondary Education"
A_TECHNICAL_DIPLOMA = "Vocational / Technical Training"
THE_SCHOOLING_A_PUPIL_IS_GETTING = "Primary Education"
A_LITERACY_NO_DEGREE_SITS_BESIDE = "Low Health Literacy (Relies on descriptive/colloquial terms)"
A_DEGREE = "Tertiary Education (University / Polytechnic)"

# What a child at primary school does for a living, in the corpus's own commonest wording.
A_CHILD_AT_PRIMARY_SCHOOL = "Primary school pupil"


class ASchoolingRaised(NamedTuple):
    """One record whose occupation needs a schooling above the one it states, and the level it takes."""

    mrn: str
    occupation: str
    was: str
    instead: str
    because: str


class AnOccupationCaughtUp(NamedTuple):
    """One child recorded as not yet at school beside the schooling they are getting."""

    mrn: str
    age: float
    was: str
    education: str
    because: str


THE_SCHOOLING_A_POST_REQUIRES: Tuple[ASchoolingRaised, ...] = (
    ASchoolingRaised("PT000880", "Government ministry official", "Primary Education",
                     A_SCHOOL_CERTIFICATE,
                     "a ministry officer cadre takes a school certificate as its floor"),
    ASchoolingRaised("PT001456", "Marketing coordinator", "Primary Education",
                     A_SCHOOL_CERTIFICATE,
                     "a coordinator post advertises matric as its minimum"),
    ASchoolingRaised("EV000413", "Logistics coordinator", "Primary Education",
                     A_SCHOOL_CERTIFICATE,
                     "a coordinator post advertises a school certificate as its minimum"),
    ASchoolingRaised("PT000882", "Project manager at a construction firm", "Primary Education",
                     A_TECHNICAL_DIPLOMA,
                     "a site runs to project manager through a technical college"),
    ASchoolingRaised("EV000483", "Human resources officer at a mining company", "Primary Education",
                     A_TECHNICAL_DIPLOMA,
                     "a mining company's human resources officer holds a diploma"),
    ASchoolingRaised("PT001442", "Graphic designer, freelance", "No Formal Education",
                     A_TECHNICAL_DIPLOMA,
                     "design work is read, written and trained for"),
    ASchoolingRaised("PT000714", "Retired schoolteacher", "Primary Education",
                     A_TECHNICAL_DIPLOMA,
                     "the Grade II teacher training that admitted primary leavers was itself "
                     "post-primary"),
    ASchoolingRaised("EV000359", A_CHILD_AT_PRIMARY_SCHOOL, "No Formal Education",
                     THE_SCHOOLING_A_PUPIL_IS_GETTING,
                     "he attends the primary school his schooling denies"),
)

THE_SCHOOLING_A_CHILD_IS_ALREADY_IN: Tuple[AnOccupationCaughtUp, ...] = (
    AnOccupationCaughtUp("PT000491", 6, "None (pre-school age)", THE_SCHOOLING_A_PUPIL_IS_GETTING,
                         "a pre-school child has no primary education"),
    AnOccupationCaughtUp("PT000675", 6, "None (pre-school age)", THE_SCHOOLING_A_PUPIL_IS_GETTING,
                         "a pre-school child has no primary education"),
    AnOccupationCaughtUp("PT000990", 6, "Not yet in school", THE_SCHOOLING_A_PUPIL_IS_GETTING,
                         "a child not yet in school has no primary education"),
    AnOccupationCaughtUp("PT001167", 10, "None (pre-school age)", THE_SCHOOLING_A_PUPIL_IS_GETTING,
                         "ten is past every pre-school age the corpus records"),
    AnOccupationCaughtUp("PT000929", 11, "None (pre-school age)", THE_SCHOOLING_A_PUPIL_IS_GETTING,
                         "eleven is past every pre-school age the corpus records"),
)

THE_RECORDS_RESTATED = {row.mrn for row in THE_SCHOOLING_A_POST_REQUIRES} | {
    row.mrn for row in THE_SCHOOLING_A_CHILD_IS_ALREADY_IN}


def the_schooling_of(patient: Dict[str, Any]) -> str:
    """The level of schooling one record states, out of its nested sociocultural block."""
    return str((patient.get("sociocultural") or {}).get("education_level") or "")


def a_literacy_the_level_allows(patient: Dict[str, Any], level: str) -> bool:
    """Whether a record's literacy can stand beside a level of schooling.

    Args:
        patient: The record the level would be written into.
        level: The schooling it would state.

    Returns:
        `False` only for a degree beside a low literacy, which no record in the corpus pairs and
        which would mean rewriting the register of every conversation the record carries.
    """
    return not (level == A_DEGREE
                and str(patient.get("health_literacy") or "") == A_LITERACY_NO_DEGREE_SITS_BESIDE)


def the_schooling_raised(patient: Dict[str, Any], row: ASchoolingRaised) -> Optional[str]:
    """Raise one record's schooling to the level its occupation takes, in place.

    Args:
        patient: The record, rewritten in place.
        row: What its occupation needs and why.

    Returns:
        What it now says, or `None` where it no longer states the level the roster was written
        against or its literacy forbids the new one.
    """
    if the_schooling_of(patient) != row.was or not a_literacy_the_level_allows(patient, row.instead):
        return None
    patient["sociocultural"]["education_level"] = row.instead
    return row.instead


def the_occupation_caught_up(patient: Dict[str, Any], row: AnOccupationCaughtUp) -> Optional[str]:
    """Name the school one child is in as their occupation, in place.

    Args:
        patient: The record, rewritten in place.
        row: What it said and the schooling that contradicts it.

    Returns:
        What it now says, or `None` where it no longer holds the pair the roster was written
        against.
    """
    if str(patient.get("occupation") or "") != row.was or the_schooling_of(patient) != row.education:
        return None
    patient["occupation"] = A_CHILD_AT_PRIMARY_SCHOOL
    return A_CHILD_AT_PRIMARY_SCHOOL


def the_occupations_a_schooling_cannot_reach(patients: List[Dict[str, Any]]) -> List[str]:
    """The records in one roster whose occupation and schooling still disagree.

    Args:
        patients: One cohort's personas.

    Returns:
        Each record the roster names that has not been restated yet, which is empty once the pass
        has run.
    """
    by_mrn = {patient["mrn_no"]: patient for patient in patients}
    standing = []
    for row in THE_SCHOOLING_A_POST_REQUIRES:
        patient = by_mrn.get(row.mrn)
        if patient is not None and the_schooling_of(patient) == row.was:
            standing.append(row.mrn)
    for row in THE_SCHOOLING_A_CHILD_IS_ALREADY_IN:
        patient = by_mrn.get(row.mrn)
        if patient is not None and str(patient.get("occupation") or "") == row.was:
            standing.append(row.mrn)
    return standing


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Restate one cohort's disagreeing pairs, counting each by the field that moved."""
    path = DATA_DIR / COHORT_PATIENTS[cohort]
    patients = json.loads(path.read_text(encoding="utf-8"))
    by_mrn = {patient["mrn_no"]: patient for patient in patients}
    counted = {"a schooling raised to the post it states": 0,
               "an occupation caught up with the school the child is in": 0}
    for row in THE_SCHOOLING_A_POST_REQUIRES:
        patient = by_mrn.get(row.mrn)
        if patient is not None and the_schooling_raised(patient, row):
            counted["a schooling raised to the post it states"] += 1
    for row in THE_SCHOOLING_A_CHILD_IS_ALREADY_IN:
        patient = by_mrn.get(row.mrn)
        if patient is not None and the_occupation_caught_up(patient, row):
            counted["an occupation caught up with the school the child is in"] += 1
    counted = {name: how_many for name, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(path, patients)
    return counted


def main() -> None:
    """Let every occupation answer to the schooling the record gives beside it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_PATIENTS},
                     indent=1))


if __name__ == "__main__":
    main()
