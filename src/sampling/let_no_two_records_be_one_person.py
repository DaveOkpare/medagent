"""
Stops two records describing the same person.

Four pairs of patients share a household address, and in one of those pairs -- PT000016 and PT000512
-- every field but the name is the same: both fourteen, both Rwandan, both secondary school students
in Nyagatare, the same weight, the same height, the same house. PT000512 was created by the
catastrophe dispersal to carry an illness away from PT000016, and the dispersal keeps the town, the
country and the means on purpose, so that the epidemiology survives the move; what it did not do is
make sure the house and the body were somebody else's. Two more pairs share a full name: two Sarah
Nabiryes in Uganda, two Juma Salums in Tanzania.

A corpus of a thousand patients will of course hold two women called Sarah, and in life two families
do live at one address. In a record it is a different thing: a reader cannot tell which record they
are looking at, a retrieval cannot tell which patient a name refers to, and a duplicate pair teaches
that two separate histories belong to one person.

So nobody shares a name, a street line or a body with a record already on file. The name is redrawn
from their own people, the street line is redrawn in their own town -- the town is where the illness
lives and does not move -- and the weight and height shift by a hair. Every mention of a name or a
street line the record speaks aloud moves with the field it came from, in the patient's own visits,
conversations, past session summaries and the pilot export.

This settles what the dispersals disturb rather than preventing it: a town holds only so many street
lines, so two draws from one town's pool will collide eventually, and the place to notice is here
where the whole corpus is in view.

Usage:
    python src/sampling/let_no_two_records_be_one_person.py [--dry-run]
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from data.geography import coordinates_for, locality_in, street_address
from data.naming_cultures import places_the_person
from sampling.audit_persona_realism import check_household_age
from sampling.give_each_name_one_people import with_these_words_changed
from sampling.let_a_household_suit_the_life_it_describes import (
    the_household_names_a_life_the_record_denies,
)
from sampling.let_the_marriage_match_the_household import (
    is_unpartnered,
    lives_with_a_spouse,
    the_household_denies_the_partner,
)
from sampling.share_out_the_catastrophes import a_name_among, what_the_corpus_knows

DATA_DIR = ROOT / "data"
# Every file that names a patient under their own record number, and how it is keyed.
COHORT_FILES = (("patients.json", "emr.json", "session_seeds.json"),
                ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json"))
SUMMARIES_FILE = "past_session_summaries.json"
PILOT_FILE = "eval_pilot_40_sessions.json"

# How many redraws a town's pool is given before the corpus admits it cannot house one more family.
A_TOWN_IS_SEARCHED = 40
# How far a body moves to stop being another patient's body: enough to tell two records apart on
# sight, little enough that no growth curve, dose or index notices.
A_BODY_DIFFERS_BY_KG = 0.4
A_BODY_DIFFERS_BY_CM = 0.6
# What makes two records one household rather than two: the same house full of people, the same
# height, in the same town. The phrasings themselves are shared on purpose -- ninety-three of them
# cover eight hundred patients -- so it is the three together that say the dispersal made a sibling
# of its source rather than a stranger in the same town.
A_HOUSEHOLD_IS_SHARED_WHEN = ("height_cm", "household_structure", "town")
# How near in age and of which sex somebody has to be before their household says anything about
# this one. A household is described in gendered, age-bound words -- "lives with his wife and one
# child", "lives with adult children who help provide care" -- so a phrasing drawn from the whole
# corpus would hand a woman a wife and a twenty-year-old grown-up children.
A_HOUSEHOLD_SUITS_AN_AGE_WITHIN = 12


def _the_body_of(patient: Dict[str, Any]) -> Tuple[Any, ...]:
    """What makes one patient's body the same body as another's."""
    return (patient.get("age"), patient.get("sex"), patient.get("weight_kg"),
            patient.get("height_cm"))


def the_town_of(patient: Dict[str, Any]) -> str:
    """The town a patient's address ends in, which is where their illness was sampled."""
    return str(patient.get("address") or "").split(",")[-1].strip()


def _the_household_of(patient: Dict[str, Any]) -> Tuple[Any, ...]:
    """What makes one patient's household the same household as another's."""
    return (patient.get("height_cm"),
            str((patient.get("sociocultural") or {}).get("household_structure") or ""),
            the_town_of(patient))


def the_households_of_people_like(patient: Dict[str, Any],
                                  described: Sequence[Tuple[str, Any, str]]) -> Tuple[str, ...]:
    """The ways the corpus describes the household of somebody of this patient's sex and age.

    Args:
        patient: The patient.
        described: Every (sex, age, phrasing) the corpus holds.

    Returns:
        The phrasings, in a settled order.
    """
    age = patient.get("age")
    sex = str(patient.get("sex") or "")
    near = {phrasing for held, years, phrasing in described
            if held == sex and isinstance(years, (int, float)) and isinstance(age, (int, float))
            and abs(float(years) - float(age)) <= A_HOUSEHOLD_SUITS_AN_AGE_WITHIN}
    anywhere = {phrasing for held, _, phrasing in described if held == sex}
    return tuple(sorted(phrasing for phrasing in (near or anywhere)
                        if the_household_suits(patient, phrasing)))


def the_household_suits(patient: Dict[str, Any], phrasing: str) -> bool:
    """Whether a household phrasing can be the household of this patient at all.

    A phrasing is gendered and age-bound, and it is also a statement about a marriage: a single
    sixty-two-year-old does not live with his wife, and an eight-year-old does not live with her
    husband, which is what a redraw from the whole corpus's phrasings by sex and age alone gave.

    A marriage is denied as easily as it is invented, and the first reading of this asked only one
    of the two questions: it refused a household that gave an unpartnered patient a spouse, and
    allowed one that took a married patient's spouse away. Thirty-six records came out of that
    half-reading. The household is also a statement about the life the patient leads -- who heads
    the house, whether they are at school -- and a phrasing drawn by sex and age alone contradicted
    that too, heading a household with a child of seven and putting a tour guide of twenty-seven in
    a room of students.

    Args:
        patient: The patient, read for their years, their marital status and their occupation.
        phrasing: A household as the corpus describes one.

    Returns:
        Whether the phrasing says nothing the patient's own record denies.
    """
    held = {**patient, "sociocultural": {**(patient.get("sociocultural") or {}),
                                         "household_structure": phrasing}}
    if is_unpartnered(str(patient.get("marital_status") or "")) and lives_with_a_spouse(held):
        return False
    if the_household_denies_the_partner(held):
        return False
    if the_household_names_a_life_the_record_denies(held):
        return False
    return check_household_age(float(patient.get("age") or 0), phrasing) is None


def a_household_nobody_holds(patient: Dict[str, Any], described: Sequence[Tuple[str, Any, str]],
                             taken: Set[Tuple[Any, ...]]) -> Dict[str, Any]:
    """A house full of people, and a height, that no record in this town already has.

    The house is tried first: two unrelated people in one town are often the same height, and far
    less often living the same life.

    Args:
        patient: The patient, read for the household they have.
        described: Every (sex, age, phrasing) the corpus holds, narrowed to people like this one.
        taken: Every household already on file.

    Returns:
        The fields to update, empty where nothing free was found.
    """
    culture = patient.get("sociocultural") or {}
    households = the_households_of_people_like(patient, described)
    draw = random.Random(f"{patient.get('mrn_no')}|household")
    for instead in draw.sample(list(households), k=min(len(households), A_TOWN_IS_SEARCHED)):
        if instead == culture.get("household_structure"):
            continue
        moved = {**culture, "household_structure": instead}
        if _the_household_of({**patient, "sociocultural": moved}) not in taken:
            return {"sociocultural": moved}
    height = patient.get("height_cm")
    if not isinstance(height, (int, float)):
        return {}
    for step in range(1, A_TOWN_IS_SEARCHED):
        moved = {"height_cm": round(height + A_BODY_DIFFERS_BY_CM * step, 1)}
        if _the_household_of({**patient, **moved}) not in taken:
            return moved
    return {}


def a_name_nobody_holds(patient: Dict[str, Any], known: Any, taken: Set[str]) -> Optional[str]:
    """A name of this patient's own people that no record on file carries.

    Args:
        patient: The patient, read for their people, country and sex.
        known: What the corpus shows about the names each people uses.
        taken: Every name already on file.

    Returns:
        The name, or `None` where the corpus knows no free name for their people.
    """
    culture = patient.get("sociocultural") or {}
    return a_name_among(places_the_person(str(patient.get("name") or "")),
                        (str(culture.get("ethnicity") or ""), str(patient.get("nationality") or ""),
                         str(patient.get("sex") or "F")),
                        known, random.Random(patient.get("mrn_no")), taken)


def an_address_nobody_holds(patient: Dict[str, Any], taken: Set[str]) -> Optional[str]:
    """A street line in this patient's own town that no record on file carries.

    The town stays: where somebody lives is what the illness was sampled for, and only the house is
    theirs alone.

    Args:
        patient: The patient, read for their town, country and kind of place.
        taken: Every address already on file.

    Returns:
        The address, or `None` where the town's pool holds nothing free.
    """
    culture = patient.get("sociocultural") or {}
    nationality = str(patient.get("nationality") or "")
    town = locality_in(str(patient.get("address") or ""))
    for salt in range(A_TOWN_IS_SEARCHED):
        drawn = street_address(nationality, str(culture.get("residence_type") or ""), town,
                              f"{patient.get('mrn_no')}|{salt}")
        if drawn not in taken:
            return drawn
    return None


def a_body_nobody_holds(patient: Dict[str, Any], taken: Set[Tuple[Any, ...]]) -> Dict[str, Any]:
    """The weight and height that stop this patient being another patient's twin.

    Args:
        patient: The patient, read for the body they have.
        taken: Every body already on file.

    Returns:
        The fields to update, empty where the body is already their own.
    """
    weight, height = patient.get("weight_kg"), patient.get("height_cm")
    if not isinstance(weight, (int, float)) or not isinstance(height, (int, float)):
        return {}
    for step in range(1, A_TOWN_IS_SEARCHED):
        moved = {"weight_kg": round(weight + A_BODY_DIFFERS_BY_KG * step, 1),
                 "height_cm": round(height + A_BODY_DIFFERS_BY_CM * step, 1)}
        if _the_body_of({**patient, **moved}) not in taken:
            return moved
    return {}


def settled(patient: Dict[str, Any], held: Dict[str, Set[Any]], known: Any) -> Dict[str, str]:
    """Give one patient a name, a house and a body nobody else has, in place.

    Args:
        patient: The patient, corrected in place.
        held: The names, addresses and bodies already on file, added to as each is settled.
        known: What the corpus shows about the names each people uses.

    Returns:
        Each word the record speaks aloud and what now replaces it.
    """
    changes: Dict[str, str] = {}
    name = str(patient.get("name") or "")
    if name in held["names"] and (wanted := a_name_nobody_holds(patient, known, held["names"])):
        changes.update(dict(zip(name.split(), wanted.split())))
        patient["name"] = wanted
    address = str(patient.get("address") or "")
    if address in held["addresses"] and (instead := an_address_nobody_holds(patient, held["addresses"])):
        changes[address.split(",")[0]] = instead.split(",")[0]
        patient["address"] = instead
        latitude, longitude = coordinates_for(instead, str(patient.get("nationality") or ""))
        patient["coordinates"] = {"lat": latitude, "lng": longitude}
    if _the_household_of(patient) in held["households"]:
        patient.update(a_household_nobody_holds(patient, held["phrasings"], held["households"]))
    if _the_body_of(patient) in held["bodies"]:
        patient.update(a_body_nobody_holds(patient, held["bodies"]))
    held["names"].add(str(patient.get("name") or ""))
    held["addresses"].add(str(patient.get("address") or ""))
    held["bodies"].add(_the_body_of(patient))
    held["households"].add(_the_household_of(patient))
    return {was: now for was, now in changes.items() if was and was != now}


def weighings_moved(encounters: List[Dict[str, Any]], was: Tuple[Any, ...],
                    now: Dict[str, Any]) -> int:
    """Move the visits that recorded the body the patient has just stopped having, in place.

    A patient's weight is the weight their most recent visit charted, so moving one without the other
    leaves the biodata disagreeing with the record it was read from. Only the visits carrying exactly
    the old figures move: those are the ones that were copied.

    Args:
        encounters: The patient's visits.
        was: The body the patient had, as `_the_body_of` reads it.
        now: The weight and height they have instead.

    Returns:
        How many visits were moved.
    """
    weight, height = was[2], was[3]
    moved = 0
    for encounter in encounters:
        vitals = encounter.get("vitals") or {}
        if vitals.get("weight_kg") == weight and vitals.get("height_cm") == height:
            vitals.update(now)
            moved += 1
    return moved


def _stores() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Every cohort's patients in corpus order, and every file that names one, by filename."""
    patients: List[Dict[str, Any]] = []
    stores: Dict[str, Any] = {}
    for patients_file, emr_file, seed_file in COHORT_FILES:
        for name in (patients_file, emr_file, seed_file):
            stores[name] = read(DATA_DIR / name)
        patients.extend(stores[patients_file])
    for name in (SUMMARIES_FILE, PILOT_FILE):
        stores[name] = read(DATA_DIR / name)
    return patients, stores


def _the_households_described(patients: Sequence[Dict[str, Any]]) -> Tuple[Tuple[str, Any, str], ...]:
    """Every household the corpus describes, with the sex and age of whoever lives in it.

    Nothing is invented: the phrasings are the corpus's own, so a redrawn household is a
    rearrangement of the sample rather than an addition to it.

    Args:
        patients: Every patient.

    Returns:
        One (sex, age, phrasing) per patient who has a household on file.
    """
    return tuple(sorted({(str(patient.get("sex") or ""), patient.get("age"), held)
                         for patient in patients
                         if (held := str((patient.get("sociocultural") or {})
                                         .get("household_structure") or ""))},
                        key=lambda row: (row[0], row[2], str(row[1]))))


def _the_visits_of(mrn: str, stores: Dict[str, Any]) -> List[Dict[str, Any]]:
    """One patient's visits, from whichever cohort's record store holds them."""
    for _, emr_file, _ in COHORT_FILES:
        if mrn in stores[emr_file]:
            return stores[emr_file][mrn]
    return []


def _spoken_as(mrn: str, changes: Dict[str, str], stores: Dict[str, Any]) -> None:
    """Rewrite every mention of a changed name or street line in one patient's records, in place."""
    for _, emr_file, seed_file in COHORT_FILES:
        for name in (emr_file, seed_file):
            if mrn in stores[name]:
                stores[name][mrn] = with_these_words_changed(stores[name][mrn], changes)
    summaries = stores[SUMMARIES_FILE]
    if mrn in summaries:
        summaries[mrn] = with_these_words_changed(summaries[mrn], changes)
    pilot = stores[PILOT_FILE]
    for position, session in enumerate(pilot):
        if session.get("mrn_no") == mrn:
            pilot[position] = with_these_words_changed(session, changes)


def main() -> None:
    """Let no two records describe one person."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    patients, stores = _stores()
    known = what_the_corpus_knows(patients, {})
    held: Dict[str, Any] = {"names": set(), "addresses": set(), "bodies": set(),
                            "households": set(), "phrasings": _the_households_described(patients)}
    tally = {"names redrawn": 0, "houses redrawn": 0, "households redrawn": 0, "bodies moved": 0}
    for patient in patients:
        before = (patient.get("name"), patient.get("address"), _the_body_of(patient),
                  _the_household_of(patient))
        changes = settled(patient, held, known)
        mrn = str(patient.get("mrn_no") or "")
        if patient.get("name") != before[0]:
            tally["names redrawn"] += 1
        if patient.get("address") != before[1]:
            tally["houses redrawn"] += 1
        if _the_household_of(patient) != before[3] and _the_body_of(patient) == before[2]:
            tally["households redrawn"] += 1
        if _the_body_of(patient) != before[2]:
            tally["bodies moved"] += 1
            tally["weighings moved"] = tally.get("weighings moved", 0) + weighings_moved(
                _the_visits_of(mrn, stores),
                before[2], {"weight_kg": patient["weight_kg"], "height_cm": patient["height_cm"]})
        if changes:
            _spoken_as(mrn, changes, stores)
    if not arguments.dry_run:
        for name, store in stores.items():
            write(DATA_DIR / name, store)
    print(json.dumps(tally, indent=1))


if __name__ == "__main__":
    main()
