"""
Gives forty-two minted patients a working life that is not the one they were copied from.

A hundred and fifty-one train patients shared a persona exactly -- the same age, sex, occupation,
nationality, marital status, problem list, schooling and religion as another record. Printing the
pairs is what shows the class to be a copy rather than a coincidence: of the hundred and eighteen
pairs, every one agrees on at least twenty-five of the twenty-eight persona fields, and a hundred
and ten of them differ in exactly one, `household_structure`, which is the field the dispersals
redraw. Not one pair is two unrelated lives that happened to land in the same demographic cell.

Sixty of the sixty-three groups are one patient who holds a chart and one, two or three minted
beside them holding none. `let_the_marriage_match_the_household` has already taken ten of them out
of the class on its own evidence, which leaves sixty groups and a hundred and forty-one patients.

## Which field can move at all

The conversation that moved onto the minted record was written for the persona it was copied from,
and its `details` prose names most of that persona out loud. Measured over the seventy-nine
chartless twins, their own prose quotes the disposition in all seventy-nine, the use of traditional
medicine in seventy-three, the consultation type in seventy-four, the health literacy in sixty, and
at least one of the problem list's conditions in eighty of the eighty-one that carry a list -- "this
is acute-on-chronic: Issoufou's existing Chronic Hepatitis B genuinely raises the stakes here". Each
of those is load-bearing: moving it strands a sentence nothing here may rewrite.

The occupation is quoted in eleven. In the other sixty-eight it reaches the prose only through
`presentation_axes.work_life_of`, which sorts an occupation into one of ten kinds of day and hands
`COST_OF_IT` and `_PROMPTED_BY_WORK_LIFE` the pool to draw from. Those draws are keyed on the
segment, not the occupation, so two occupations of the same `WorkLife` give the same sentence to the
character. That is the whole safety condition, and `the_working_life_is_the_same` is it.

## What each one takes

A working life a record already writes for somebody of that nationality and that sex, which
`check_age_occupation`, `check_occupation_education` and `coherent_education` all accept beside the
age and the schooling already on the record, of the same `WorkLife` as the one it replaces, and held
by nobody else in its own group. Nothing else on the record moves: not the schooling, not the income
bracket, not the residence. A market trader who becomes a fishmonger is a different person with the
same means.

The last of those three readings cost two rows. The corpus holds two rules about an occupation and
its schooling and they do not agree: `check_occupation_education` ranks a school certificate high
enough for an accountant, while `coherent_education` wants a degree for one. Taking the first and
not the second put a retired accountant and a retired nurse on a school certificate, and the suite
reads `coherent_education` as a fixed point over the whole corpus. Both took another life their own
schooling reaches instead, because the schooling is part of the persona this is not here to rewrite.

Forty take one, which leaves the class at thirty-two groups and seventy-four patients -- about half
of what it was. Thirty-nine of the forty were still in it; PT000650 had already left when his
marriage followed his household, and still shared his neighbour's trade, so he is read here too.

## The forty left where they are, and why

The class does not close, and the reason is the corpus's own vocabulary rather than a reading not
yet taken.

* **Twenty-one are children, infants or people whose occupation is the illness.** "Primary school
  pupil" or "None (pre-school age)" is the age restated, and "Not employed due to lifelong
  disability", "Not currently employed due to frequent hospitalizations" and "Retired, formerly
  worked in a sheltered workshop" are the record's own account of a cerebral palsy, a sickle cell
  disease and a Down syndrome on the problem list. There is nothing in those fields to vary that is
  not either the age or the illness.
* **Three are the only occupation their cell holds.** The corpus writes twenty-one Guinean adults,
  of whom one is a subsistence farmer; fifteen Chadian; forty-two Sudanese. Filtered to the sex, the
  schooling and the kind of day those cells offer nothing at all.
* **Four have alternatives that would each move a second label.** Every trade a Ghanaian man of
  forty-two can take is one `let_the_label_match_the_life_it_describes` reads as needing a technical
  certificate he does not hold, so a carpenter or a mechanic there costs his schooling; the same
  closes two Sudanese retirements.
* **Twelve have an alternative that reads worse than the twin does.** Three Congolese motorbike taxi
  drivers are offered only "Motorcycle taxi driver", which is the same job spelled the other way; a
  seamstress of thirty-four only "Tailor"; two tour guides only "Domestic worker". Six more are
  later copies whose cell held one alternative that an earlier copy already took -- a second retired
  Egyptian pharmacist is offered only the retired civil servant the first became.

A forced move in any of those would read worse than the twin, which is the one thing this is not
for, and the thinness of those cells is why the twins exist at all.

Usage:
    python src/sampling/let_each_minted_patient_lead_a_working_life_of_their_own.py [--dry-run]
"""

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, NamedTuple, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from data.presentation_axes import work_life_of
from sampling.audit_persona_realism import check_age_occupation, check_occupation_education
from sampling.let_the_label_match_the_life_it_describes import relabelled
from sampling.patient_biodata_coherence import coherent_education

DATA_DIR = ROOT / "data"
PATIENTS_FILE = "patients.json"

# What was measured, as the docstring sets it out.
PATIENTS_SHARING_A_PERSONA_EXACTLY = 151
PAIRS_AGREEING_ON_ALL_BUT_THE_HOUSEHOLD = 110
PAIRS_IN_THE_CLASS = 118
PERSONA_FIELDS_COMPARED = 28
# What `let_the_marriage_match_the_household` took out of the class on its own evidence.
GROUPS_AFTER_THE_MARRIAGES_WERE_SETTLED = 60
PATIENTS_AFTER_THE_MARRIAGES_WERE_SETTLED = 141
CHARTLESS_TWINS_LEFT = 79
# And how those seventy-nine divide.
WORKING_LIVES_MOVED = 40
# One of the forty had already left the class when his marriage followed his household, and still
# shared his neighbour's trade, which is why forty moved and forty are left out of seventy-nine.
OF_THOSE_ALREADY_OUT_OF_THE_CLASS = 1
LEFT_WHERE_THEY_ARE = 40
OF_THOSE_A_CHILD_OR_A_LIFE_THE_ILLNESS_DESCRIBES = 21
OF_THOSE_NOTHING_ELSE_IN_THE_CELL = 3
OF_THOSE_EVERY_ALTERNATIVE_MOVES_ANOTHER_LABEL = 4
OF_THOSE_WHAT_IS_LEFT_READS_WORSE_THAN_THE_TWIN = 12
# Where the class stands once the forty have moved.
# One more pair since: PT000640 and PT000033, two Rwandan women of 39 who sell vegetables at the market,
# differed only by the athlete's foot on PT000640's problem list, which `let_an_acute_illness_not_be_a_chronic_background`
# took off (an acute illness is not a long-term condition). The pair is left, as the class's residue is, rather than
# forced onto a trade her record does not suggest.
GROUPS_LEFT = 33
PATIENTS_LEFT = 76


class AsTheWorkingLifeShouldRead(NamedTuple):
    """One minted patient and the working life they take instead of the one they were copied."""

    mrn: str
    was: str
    instead: str


# Read one by one. Each `instead` is a working life the corpus already writes for somebody of that
# nationality and sex, of the same `WorkLife` as the `was` beside it, and held by nobody else in
# the record's own group.
AS_THE_WORKING_LIFE_SHOULD_READ: Tuple[AsTheWorkingLifeShouldRead, ...] = (
    # Office and professional work.
    AsTheWorkingLifeShouldRead("PT000663", "Bank officer", "Secondary school administrator"),
    AsTheWorkingLifeShouldRead("PT000679", "Accountant", "Civil servant (local government office)"),
    AsTheWorkingLifeShouldRead("PT001462", "Bank branch manager", "IT support technician"),
    AsTheWorkingLifeShouldRead("PT001465", "Senior accountant", "Architect"),
    AsTheWorkingLifeShouldRead("PT001466", "Primary school teacher", "Graphic designer"),
    AsTheWorkingLifeShouldRead("PT001477", "Clerk at a government office", "School administrator"),
    AsTheWorkingLifeShouldRead("PT001518", "Bank manager", "Lawyer"),
    # Retirement. A pension is small whatever it followed, so the income bracket stands.
    AsTheWorkingLifeShouldRead("PT001461", "Retired mine worker (former Gauteng gold mine employee)",
                               "Retired civil servant"),
    AsTheWorkingLifeShouldRead("PT001468", "Retired farm laborer", "Retired mineworker"),
    AsTheWorkingLifeShouldRead("PT001471", "Retired bank manager",
                               "Retired transport company manager"),
    AsTheWorkingLifeShouldRead("PT001472", "Retired farmer", "Retired fisherwoman"),
    AsTheWorkingLifeShouldRead("PT001473", "Retired seamstress", "Retired trader"),
    AsTheWorkingLifeShouldRead("PT001474", "Retired seamstress", "Retired civil servant"),
    AsTheWorkingLifeShouldRead("PT001479", "Retired bank manager", "Retired civil servant"),
    AsTheWorkingLifeShouldRead("PT001498", "Retired pharmacist", "Retired civil servant"),
    AsTheWorkingLifeShouldRead("PT001502", "Retired farm supervisor", "Retired mineworker"),
    AsTheWorkingLifeShouldRead("PT001503", "Retired farm supervisor", "Retired factory worker"),
    AsTheWorkingLifeShouldRead("PT001504", "Retired railway worker",
                               "Subsistence farmer (semi-retired)"),
    AsTheWorkingLifeShouldRead("PT001505", "Retired teacher", "Retired accountant"),
    AsTheWorkingLifeShouldRead("PT001506", "Retired teacher", "Retired civil servant"),
    AsTheWorkingLifeShouldRead("PT001511", "Retired bank executive", "Retired accountant"),
    AsTheWorkingLifeShouldRead("PT001513", "Retired trader", "Retired seamstress"),
    AsTheWorkingLifeShouldRead("PT001514", "Retired farmer", "Retired trader"),
    AsTheWorkingLifeShouldRead("PT001516", "Retired farmer", "Retired trader"),
    AsTheWorkingLifeShouldRead("PT001517", "Retired farmer", "Retired tailor"),
    AsTheWorkingLifeShouldRead("PT001522", "Retired factory worker", "Retired dockworker"),
    AsTheWorkingLifeShouldRead("PT001527", "Retired trader", "Retired civil servant"),
    AsTheWorkingLifeShouldRead("PT001531", "Retired teacher", "Retired bank manager"),
    # Trading.
    AsTheWorkingLifeShouldRead("PT000650", "Textile trader", "Auto spare parts trader"),
    AsTheWorkingLifeShouldRead("PT001458", "Informal market vendor (currently underemployed)",
                               "Fish trader (fishmonger)"),
    AsTheWorkingLifeShouldRead("PT001483", "Import-export businessman", "Shopkeeper"),
    AsTheWorkingLifeShouldRead("PT001484", "Import-export businessman", "Livestock trader"),
    AsTheWorkingLifeShouldRead("PT001490", "Shop owner", "Fishmonger"),
    AsTheWorkingLifeShouldRead("PT001529", "Petty trader", "Fish trader (fishmonger)"),
    AsTheWorkingLifeShouldRead("PT001530", "Petty trader",
                               "Was a market trader; currently struggling to maintain steady work"),
    # A manual or skilled trade.
    AsTheWorkingLifeShouldRead("PT001480", "Was a small restaurant owner, business has since closed",
                               "Day laborer, irregular work"),
    # Running a household.
    AsTheWorkingLifeShouldRead("PT001463", "Domestic worker", "Homemaker"),
    AsTheWorkingLifeShouldRead("PT001487", "Homemaker", "Domestic worker"),
    AsTheWorkingLifeShouldRead("PT001488", "Homemaker", "Homemaker, sells injera part-time"),
    # Farming or fishing.
    AsTheWorkingLifeShouldRead("PT001464", "Subsistence farmer", "Fisherwoman"),
)


def the_working_life_is_the_same(was: str, instead: str, age: float) -> bool:
    """Whether two occupations give a patient the same kind of day.

    This is the condition that lets an occupation move without stranding the prose written beside
    it: `COST_OF_IT` and `_PROMPTED_BY_WORK_LIFE` are drawn from the `WorkLife` and indexed by the
    segment, so the same `WorkLife` yields the same sentence.

    Args:
        was: The occupation the record holds.
        instead: The occupation it is to take.
        age: The patient's age, which decides the kind of day on its own below six and at school.

    Returns:
        Whether the two sort into the same `WorkLife`.
    """
    return work_life_of(was, age) is work_life_of(instead, age)


def the_record_allows(patient: Dict[str, Any], occupation: str) -> bool:
    """Whether a patient's own age and schooling admit an occupation.

    An occupation is read by more rules than one, and they are not the same rule.
    `check_occupation_education` asks whether the schooling reaches the post and ranks a school
    certificate high enough for an accountant, while `coherent_education` asks what schooling the
    post implies and wants a degree for one. Beyond those,
    `let_the_label_match_the_life_it_describes` reads an occupation for the training a trade takes,
    the clinical fluency clinical work implies and the income bracket a salaried or senior post
    reaches, and `relabelled` is the whole of that reading in one call -- which is why it is asked
    here rather than the five predicates behind it. An occupation it would relabel anything for is
    one this record cannot take, because the labels it would move are the persona this is not here
    to rewrite: the schooling, the bracket and the health literacy its own prose speaks in.

    Args:
        patient: The patient, read for their age, their schooling and every label beside them.
        occupation: The occupation to test.

    Returns:
        Whether every reading passes.
    """
    age = float(patient.get("age") or 0)
    schooling = str((patient.get("sociocultural") or {}).get("education_level") or "")
    if (check_age_occupation(age, occupation) is not None
            or check_occupation_education(occupation, schooling) is not None
            or coherent_education(age, occupation, schooling) != schooling):
        return False
    return not relabelled({**deepcopy(patient), "occupation": occupation})


def the_working_life_settled(patient: Dict[str, Any], row: AsTheWorkingLifeShouldRead) -> bool:
    """Write one record's occupation to a working life of its own, in place.

    Args:
        patient: The patient, corrected in place.
        row: The occupation it holds and the one it takes.

    Returns:
        Whether the occupation was written, which is `False` once it already reads the new one.

    Raises:
        ValueError: If the record holds neither occupation, or the move would change the kind of
            day the prose beside it was written for.
    """
    standing = str(patient.get("occupation") or "")
    if standing == row.instead:
        return False
    if standing != row.was:
        msg = f"{row.mrn}: occupation reads {standing!r}, not the one measured or the one settled"
        raise ValueError(msg)
    age = float(patient.get("age") or 0)
    if not the_working_life_is_the_same(row.was, row.instead, age):
        msg = (f"{row.mrn}: {row.instead!r} is a different working life from {row.was!r}, so the "
               f"prose drawn for the old one would be stranded")
        raise ValueError(msg)
    if not the_record_allows(patient, row.instead):
        msg = f"{row.mrn}: {row.instead!r} is not an occupation this record's age and schooling allow"
        raise ValueError(msg)
    patient["occupation"] = row.instead
    return True


def _train(dry_run: bool) -> Dict[str, int]:
    """Give each minted patient on the roster a working life of their own."""
    path = DATA_DIR / PATIENTS_FILE
    patients = read(path)
    by_mrn = {str(patient.get("mrn_no")): patient for patient in patients}
    settled = sum(the_working_life_settled(by_mrn[row.mrn], row)
                  for row in AS_THE_WORKING_LIFE_SHOULD_READ)
    if settled and not dry_run:
        write(path, patients)
    return {"a working life of their own": settled} if settled else {}


def main() -> None:
    """Let every minted patient lead a working life that is not their neighbour's."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({"train": _train(arguments.dry_run)}, indent=1))


if __name__ == "__main__":
    main()
