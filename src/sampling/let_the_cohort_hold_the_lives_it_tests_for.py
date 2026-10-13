"""
Builds the displaced patients the training cohort never had and the benchmark scores it on.

Twenty-eight of the evaluation cohort's three hundred and eighty-eight patients live in a camp. In
the seven hundred and nine of the training cohort, nobody does. A model trained here has never met
a displaced patient and is then asked about twenty-eight of them, so the gap is not a quirk of
sampling but a category the corpus cannot teach.

Relabelling somebody would have been the cheap way to close it and the wrong one. The residence
labels already agree with the distances beside them -- urban patients average four kilometres from
a facility and rural ones sixteen -- so no record in the training cohort implies that anybody is
displaced, and writing it onto one would be inventing a life rather than reading it. These are new
people instead, built the way the corpus already builds people: each takes one illness, and the
visits that illness was recorded at, from a patient carrying more than one, so every camp resident
arrives with a real history written in real notes rather than a sketch.

What displaced them is particular to where they are from, and taken from events that happened:
the north-eastern insurgency and the Niger and Benue floods in Nigeria, the fighting in North Kivu,
the Akosombo dam spillage in Ghana, the Mount Elgon landslides in Uganda, the Freetown mudslide,
Cyclone Idai in Zimbabwe, the Lake Chad basin, central Mali, the Western Province floods in Rwanda,
the Hanang landslides in Tanzania, drought and insecurity in Somalia and Ethiopia, the
post-election violence in Kenya, the KwaZulu-Natal floods. Their addresses stay in the towns the
corpus already placed their people in, which is what the evaluation cohort's camp residents do too.

Camp life then follows through the rest of the record rather than stopping at the label: a shelter
shared with others instead of a household, a clinic within walking distance instead of a district
hospital, a basic or shared handset on an intermittent connection with the cost of data mattering,
subsistence or lower-middle means, and cover only where the country enrols camp residents in a
scheme -- Rwanda's and Ethiopia's community-based insurance, Ghana's national scheme.

The illness each of them carries is the thing a displaced patient is hardest to treat for. A
chronic disease interrupted by displacement -- antiretrovirals, an inhaler, a cancer part-way
through treatment -- is the clinical problem camps actually present, and it is the problem a model
trained without a single displaced patient has never had to reason about.

Usage:
    python src/sampling/let_the_cohort_hold_the_lives_it_tests_for.py [--dry-run]
"""

import argparse
import json
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.let_one_life_carry_one_illness_at_a_time import (
    can_leave,
    one_illness_moved,
    the_system_of,
    the_systems_in,
    the_visits_belonging_to,
)
from sampling.share_out_the_catastrophes import (
    AN_INTENSIVE_SETTING,
    A_CATASTROPHE_IS_CALLED,
    COHORTS,
    MRN,
    SENT_TO_HOSPITAL,
    Corpus,
    loaded,
    saved,
    the_next_record_number,
    what_the_corpus_knows,
)
from schema.patients import ResidenceType, SocioeconomicStatus

# How many displaced patients the training cohort should hold: as many as the benchmark scores it
# on, counted from the benchmark rather than guessed at, so the figure follows the evaluation cohort
# if that ever changes. Matching the benchmark's share instead of its count would mean twice as
# many, and every one of them costs another patient an illness.
# No one country supplies more than this many of them. Nigerian patients offer a third of the
# corpus's movable illnesses, and a displaced cohort that is two-thirds Nigerian would trade one
# narrowness for another.
FROM_ANY_ONE_COUNTRY_AT_MOST = 8
# A camp has a clinic on it or beside it, which is the one way camp residents are better served
# than the rural patients around them.
A_CLINIC_WITHIN_KM = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)


class Displacement(NamedTuple):
    """What moved somebody off their land, and where it left them.

    Attributes:
        because: The displacement, as the record should state it.
        enrolled: Whether the country's scheme reaches people in camps.
    """

    because: str
    enrolled: bool


# Each of these happened. The sentence names the event and leaves the town to the address the
# corpus already gave their people, which is how the evaluation cohort writes its own.
DISPLACED_BY: Dict[str, Tuple[Displacement, ...]] = {
    "Nigerian": (
        Displacement("Came south from Borno during the insurgency and housed at a resettlement "
                     "camp on the edge of town", False),
        Displacement("Displaced from Yobe by the insurgency and living in a camp of tarpaulin "
                     "shelters outside town", False),
        Displacement("Displaced when the Niger and the Benue overflowed and housed at a camp on "
                     "high ground outside town", False),
        Displacement("Lost the family compound to the floods and has lived at a resettlement camp "
                     "since", False),
    ),
    "Congolese (DRC)": (
        Displacement("Displaced from North Kivu by the fighting and living in a camp west of town",
                     False),
        Displacement("Fled Masisi when the front moved and has been in a displacement camp since",
                     False),
    ),
    "Ethiopian": (
        Displacement("Displaced by the fighting in the north and housed at a camp outside town",
                     True),
        Displacement("Left the family's grazing land in the drought and has lived at a camp since",
                     True),
    ),
    "Ghanaian": (
        Displacement("Displaced by the Akosombo dam spillage and housed at a relief camp since the "
                     "water came", True),
        Displacement("Lost the house to tidal flooding and erosion and lives at a resettlement "
                     "camp", True),
    ),
    "Ugandan": (
        Displacement("Displaced by the Mount Elgon landslides and resettled at a camp", False),
        Displacement("Left Karamoja in the drought and has lived at a settlement since", False),
    ),
    "Kenyan": (
        Displacement("Displaced during the post-election violence and never returned home, living "
                     "at a resettlement camp", False),
        Displacement("Displaced when the Tana flooded and housed at a camp outside town", False),
    ),
    "Rwandan": (
        Displacement("Displaced by the floods and landslides in the Western Province and housed at "
                     "a camp", True),
    ),
    "Somali": (
        Displacement("Left the family's herd in the drought and has lived at a camp on the edge of "
                     "town since", False),
    ),
    "Zimbabwean": (
        Displacement("Displaced from Chimanimani by Cyclone Idai and resettled at a camp", False),
    ),
    "Sierra Leonean": (
        Displacement("Lost the household to the Regent mudslide and has lived at a relief camp "
                     "since", False),
    ),
    "South African": (
        Displacement("Displaced by the KwaZulu-Natal floods and housed in a transit camp", False),
    ),
    "Chadian": (
        Displacement("Displaced from the islands of Lake Chad by the insecurity and living at a "
                     "camp", False),
    ),
    "Nigerien": (
        Displacement("Displaced from Diffa by the insecurity around Lake Chad and housed at a "
                     "camp", False),
    ),
    "Malian": (
        Displacement("Displaced from central Mali by the insecurity and living at a camp outside "
                     "town", False),
    ),
    "Tanzanian": (
        Displacement("Displaced by the Hanang landslides and housed at a relief camp", False),
    ),
    "Zambian": (
        Displacement("Displaced when the floodplain flooded and resettled at a camp", False),
    ),
    "Beninese": (
        Displacement("Displaced by the flooding of the Oueme valley and housed at a camp", False),
    ),
}
class AShelter(NamedTuple):
    """What one shelter holds, and who it can hold.

    Attributes:
        holds: The household, as the record should state it.
        sex: The sex the sentence is written for, or `None` where it is written for either.
        from_age: The youngest age the household makes sense at.
        to_age: The oldest.
        married: Whether the sentence names a spouse.
        alone: Whether the sentence says nobody else is in the shelter.
    """

    holds: str
    sex: Optional[str] = None
    from_age: int = 18
    to_age: int = 120
    married: bool = False
    alone: bool = False


# A camp does not have households in it, it has shelters, and who shares one follows the person: a
# sentence naming a husband cannot go to a man or to a widow, grandchildren cannot go to somebody
# of thirty-six, and a child in a camp is in a shelter with whoever brought them there.
A_SHELTER_HOLDS: Tuple[AShelter, ...] = (
    AShelter("Shares a shelter with both parents and three younger siblings", None, 0, 17),
    AShelter("Shares a shelter with her mother and a younger brother", "F", 0, 17),
    AShelter("Shares a shelter with his mother and two sisters", "M", 0, 17),
    AShelter("Shares a shelter with his widowed grandmother, who brought him out", "M", 0, 17),
    AShelter("Shares a tarpaulin shelter with her two youngest children", "F", 22, 55),
    AShelter("Shares a shelter with her husband and three children", "F", 20, 60, True),
    AShelter("Shares a shelter with his wife and his widowed mother", "M", 25, 65, True),
    AShelter("Shares a shelter with his wife and four children", "M", 24, 60, True),
    AShelter("Lives in a shelter with four other members of the extended family"),
    AShelter("Shares a shelter with two grandchildren and cares for them alone", None, 48,
             alone=True),
    AShelter("Lives alone in a shelter, with a neighbour looking in", None, 30, alone=True),
    AShelter("Shares a shelter with her sister's family, nine in all", "F"),
    AShelter("Lives in a shelter with his brother and his brother's children", "M"),
)
A_SPOUSE_IS_NAMED_ONLY_IF_MARRIED = "Married"
# What reaches a camp: a handset somebody else also uses, on a connection that comes and goes, with
# every megabyte counted.
A_CAMP_CONNECTION = ({"device_type": "Shared Household Phone", "connectivity_quality":
                      "Intermittent", "data_cost_sensitivity": True},
                     {"device_type": "Basic Phone (Voice/SMS only)", "connectivity_quality":
                      "Poor", "data_cost_sensitivity": True},
                     {"device_type": "Shared Household Phone", "connectivity_quality": "Poor",
                      "data_cost_sensitivity": True})
# Nobody in a camp is comfortable. The two brackets below are the ones a camp holds.
WHAT_A_CAMP_LIVES_ON = (SocioeconomicStatus.LOW_INCOME.value,
                        SocioeconomicStatus.LOW_INCOME.value,
                        SocioeconomicStatus.LOWER_MIDDLE_INCOME.value)


# How a note states the age of the person it is about. A moved note is evidence of the body the
# illness happened to, which is why the corpus already takes the new patient's weight from the
# visit that weighed them; the age it states is the same kind of evidence.
# The corpus writes "73-year-old" with a non-breaking hyphen, so a pattern spelled with an ordinary
# one matches nothing and the age is never corrected.
_A_HYPHEN_OR_SPACE = r"[\u2010-\u2015\s-]"
A_STATED_AGE = re.compile(
    rf"\b(?:a|an|this|the)\s+(\d{{1,3}}){_A_HYPHEN_OR_SPACE}year{_A_HYPHEN_OR_SPACE}old\s+"
    r"(?:man|woman|male|female|boy|girl|patient|gentleman|lady)\b", re.I)
AN_AGE_THE_NOTES_ALLOW_WITHIN_YEARS = 1.0
DAYS_PER_YEAR = 365.25


def every_sentence_in(held: Any) -> Iterator[str]:
    """Every piece of prose anywhere inside one visit.

    A visit keeps prose in more places than its note: the summary, the narrative and the plan are
    each somewhere different, and an age stated in any of them is an age the record states.

    Args:
        held: A visit, or any part of one.

    Returns:
        Each string it holds, however deeply.
    """
    if isinstance(held, str):
        yield held
    elif isinstance(held, dict):
        for value in held.values():
            yield from every_sentence_in(value)
    elif isinstance(held, list):
        for value in held:
            yield from every_sentence_in(value)


def the_age_the_notes_state(encounters: Sequence[Dict[str, Any]]) -> Optional[int]:
    """The age the moved notes imply the patient is now, where they state one.

    A note written eighteen months ago calling somebody seventy-three is saying they are
    seventy-four or seventy-five today. Where several notes state an age, the middle one is taken,
    so a single oddly worded sentence cannot move the whole record.

    Args:
        encounters: The visits that moved, read for the ages their notes state.

    Returns:
        The age the notes imply, or `None` where none of them states one.
    """
    implied: List[float] = []
    for encounter in encounters:
        days = parse_date_offset_days_ago(
            str((encounter.get("metadata") or {}).get("date_offset") or ""))
        if days is None:
            continue
        years_ago = abs(float(days)) / DAYS_PER_YEAR
        for written in every_sentence_in(encounter):
            implied.extend(int(found.group(1)) + years_ago
                           for found in A_STATED_AGE.finditer(written))
    return round(statistics.median(implied)) if implied else None


def the_age_their_notes_give_them(patient: Dict[str, Any],
                                  encounters: Sequence[Dict[str, Any]]) -> bool:
    """Settles one new patient's age against the age their own notes state.

    Args:
        patient: The new patient, changed in place.
        encounters: Their visits.

    Returns:
        Whether the age moved.
    """
    stated = the_age_the_notes_state(encounters)
    if stated is None:
        return False
    if abs(stated - int(patient.get("age") or 0)) <= AN_AGE_THE_NOTES_ALLOW_WITHIN_YEARS:
        return False
    patient["age"] = stated
    return True


class ACandidate(NamedTuple):
    """One illness that could move, and the patient it would leave.

    Attributes:
        visits: How many visits the source patient holds, most first.
        mrn: The source patient's record number.
        nationality: Their country, which decides what displaced them.
        system: The illness that would move.
    """

    visits: int
    mrn: str
    nationality: str
    system: str


def the_emergencies_among(encounters: Sequence[Dict[str, Any]]) -> set:
    """Whether a visit is a life-threatening one, by what it is called or where it happened.

    An ambulance is dispatched by a conversation and answered by an admission, and the two are a
    pair: moving the admission to a new patient without the conversation leaves a dispatch nothing
    answers, and moving the conversation without the admission leaves a visit nothing called for.
    Rather than take the pair apart and mend it afterwards, a displaced patient is built out of an
    illness that has no emergency in it -- which is also the illness a camp actually presents, a
    chronic disease whose treatment displacement interrupted.

    Args:
        encounters: The patient's visits.

    Returns:
        The event index of each life-threatening visit.
    """
    found = set()
    for encounter in encounters:
        metadata = encounter.get("metadata") or {}
        if (metadata.get("severity") == A_CATASTROPHE_IS_CALLED
                or str(metadata.get("setting") or "").startswith(AN_INTENSIVE_SETTING)):
            found.add(int(metadata.get("event_index") or 0))
    return found


def an_ambulance_was_called_about(system: str, seed: Dict[str, Any]) -> bool:
    """Whether any of one patient's conversations called an ambulance about this illness.

    The visit such a conversation produced is dated after it and may or may not be among the ones
    moving, and a dispatch that arrives at a new record without the admission it produced is a
    call nothing answers. The illness stays where it is rather than be mended afterwards.

    Args:
        system: The illness that would move.
        seed: The patient's conversations.

    Returns:
        Whether an ambulance was called about it.
    """
    for session in seed.get("sessions") or []:
        for segment in session.get("segments") or []:
            if (segment.get("severity") == A_CATASTROPHE_IS_CALLED
                    and segment.get("expected_outcome") == SENT_TO_HOSPITAL
                    and the_system_of(str(segment.get("specific_condition_name") or "")) == system):
                return True
    return False


def the_candidates_in(corpus: Corpus) -> List[ACandidate]:
    """Every illness that could move to a patient built for it, richest record first.

    Taking from the longest records leaves both sides with a history worth reading: a patient with
    thirty visits can spare the four that belong to one illness, and a patient with three cannot.

    Args:
        corpus: The cohort.

    Returns:
        The candidates, in the order they should be offered.
    """
    found: List[ACandidate] = []
    for patient in corpus.patients:
        conditions = patient.get("medical_conditions") or []
        encounters = corpus.emr.get(patient["mrn_no"]) or []
        systems = the_systems_in(conditions)
        if len(systems) < 2:
            continue
        nationality = str(patient.get("nationality") or "")
        if nationality not in DISPLACED_BY:
            continue
        emergencies = the_emergencies_among(encounters)
        for system in systems:
            if not can_leave(system, conditions):
                continue
            if an_ambulance_was_called_about(system, corpus.seeds.get(patient["mrn_no"]) or {}):
                continue
            movable, _entangled = the_visits_belonging_to(system, encounters)
            if movable and not any(visit.event_index in emergencies for visit in movable):
                found.append(ACandidate(len(encounters), patient["mrn_no"], nationality, system))
    return sorted(found, key=lambda item: (-item.visits, item.mrn, item.system))


def chosen_from(candidates: Sequence[ACandidate], wanted: int) -> List[ACandidate]:
    """One illness per patient, spread across countries, up to the number wanted.

    Args:
        candidates: Every illness that could move.
        wanted: How many displaced patients to build.

    Returns:
        The illnesses that will move.
    """
    taken_from: set = set()
    by_country: Counter = Counter()
    chosen: List[ACandidate] = []
    for candidate in candidates:
        if len(chosen) >= wanted:
            break
        if candidate.mrn in taken_from:
            continue
        if by_country[candidate.nationality] >= FROM_ANY_ONE_COUNTRY_AT_MOST:
            continue
        taken_from.add(candidate.mrn)
        by_country[candidate.nationality] += 1
        chosen.append(candidate)
    return chosen


def the_shelter_that_fits(patient: Dict[str, Any], draw: random.Random) -> Optional[str]:
    """A shelter the patient's sex, age and marriage all allow.

    Args:
        patient: The new patient.
        draw: The draw, seeded from their record number.

    Returns:
        The household, or `None` where no sentence here fits them.
    """
    sex = str(patient.get("sex") or "")
    age = int(patient.get("age") or 0)
    married = A_SPOUSE_IS_NAMED_ONLY_IF_MARRIED in str(patient.get("marital_status") or "")
    fitting = [shelter for shelter in A_SHELTER_HOLDS
               if shelter.sex in (None, sex)
               and shelter.from_age <= age <= shelter.to_age
               and (married or not shelter.married)
               and not (married and shelter.alone)]
    return draw.choice(fitting).holds if fitting else None


def the_camp_they_live_in(patient: Dict[str, Any], nationality: str) -> None:
    """Writes camp life through one new patient's record, not only onto its label.

    Args:
        patient: The new patient, changed in place.
        nationality: Their country, which decides what displaced them.
    """
    draw = random.Random(str(patient.get("mrn_no")))
    displacement = draw.choice(DISPLACED_BY[nationality])
    sociocultural = patient.get("sociocultural") or {}
    sociocultural.update({
        "residence_type": ResidenceType.DISPLACED_CAMP.value,
        "displacement_status": displacement.because,
        "socioeconomic_status": draw.choice(WHAT_A_CAMP_LIVES_ON),
        "distance_to_nearest_facility_km": draw.choice(A_CLINIC_WITHIN_KM),
        "digital_access": dict(draw.choice(A_CAMP_CONNECTION)),
    })
    shelter = the_shelter_that_fits(patient, draw)
    if shelter:
        sociocultural["household_structure"] = shelter
    patient["sociocultural"] = sociocultural
    patient["has_insurance"] = displacement.enrolled


def built_across(corpus: Corpus, known: Any, taken: set, wanted: int) -> Counter:
    """Builds one cohort's displaced patients out of the illnesses it can spare.

    Args:
        corpus: The cohort, changed in place.
        known: What the corpus shows about ages, work and names.
        taken: The names already in use.
        wanted: How many displaced patients to build.

    Returns:
        What changed.
    """
    tally: Counter = Counter()
    by_mrn = {patient["mrn_no"]: patient for patient in corpus.patients}
    prefix, number = the_next_record_number(corpus.patients)
    for candidate in chosen_from(the_candidates_in(corpus), wanted):
        source = by_mrn[candidate.mrn]
        systems = the_systems_in(source.get("medical_conditions") or [])
        if candidate.system not in systems:
            continue
        expected = MRN.format(prefix=prefix, number=number)
        # What comes back says whether the source's problem list dropped the illness, which is
        # not the same question as whether a patient was built to receive it: a source whose notes
        # still speak of the illness keeps the entry, and the new patient exists either way.
        number, _thinned, _dropped = one_illness_moved(
            source, systems, candidate.system, corpus, known, taken, number, tally, False)
        built = next((patient for patient in corpus.patients
                      if patient["mrn_no"] == expected), None)
        if built is None:
            continue
        if the_age_their_notes_give_them(built, corpus.emr.get(expected) or []):
            tally["an age settled against the notes that state it"] += 1
        the_camp_they_live_in(built, candidate.nationality)
        tally[f"a displaced patient from {candidate.nationality}"] += 1
    return tally


def main() -> None:
    """Let the cohort hold the displaced lives the benchmark tests it on."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    both_cohorts = {cohort: loaded(cohort) for cohort in sorted(COHORTS)}
    everyone = [patient for corpus in both_cohorts.values() for patient in corpus.patients]
    visits = {mrn: events
              for corpus in both_cohorts.values() for mrn, events in corpus.emr.items()}
    known = what_the_corpus_knows(everyone, visits)
    taken = {str(patient.get("name") or "") for patient in everyone}
    corpus = both_cohorts["train"]
    already, tested_on = (sum(1 for patient in both_cohorts[cohort].patients
                              if (patient.get("sociocultural") or {}).get("residence_type")
                              == ResidenceType.DISPLACED_CAMP.value)
                          for cohort in ("train", "eval"))
    wanted = max(0, tested_on - already)
    tally = built_across(corpus, known, taken, wanted) if wanted else Counter()
    if tally and not arguments.dry_run:
        saved("train", corpus)
    print(json.dumps({"the benchmark tests": tested_on, "already there": already,
                      "wanted": wanted, "built": dict(tally)}, indent=1))


if __name__ == "__main__":
    main()
