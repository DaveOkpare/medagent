"""
Caps every record at two severe illnesses it has no background for, and writes the people who
carry the rest.

Two hundred and seventy-four main-cohort patients and sixty-one eval patients hold more than two
severe or life-threatening events that nothing on their own problem list explains -- fifty-seven
hold four, fifty-five hold five, eight hold nine, one holds twelve. A life does not do that. Each
record keeps the two most recent, which are the ones the rest of it was built towards, and
everything before them goes to somebody of its own: seven hundred and eighty new patients across
the two cohorts, each holding one or two illnesses that belong together.

Who the new patient is comes out of the corpus rather than out of nothing:

    The age and the sex come from the condition's own profile in `data/condition_profiles`, which
    already states the band each illness occurs in and whether it is a man's or a woman's. An
    eclampsia goes to a woman of childbearing age because the profile says so; a neonatal sepsis
    goes to a newborn.

    The country, the town, the people, the faith, the language and the kind of place come from the
    patient the illness is leaving, because an illness stays where it happened. A cholera outbreak
    does not move to another country when it moves to another patient.

    The name is composed from the first names and surnames the corpus already gives that people,
    which is the only way to name somebody in a naming tradition without inventing in it, and is
    checked against every name already in use.

    The occupation comes from the work the corpus already records for that country and that age.

    The body is on the WHO growth curve for children and in the middle of the adult range
    otherwise; the burden, the tier, the schooling and the marital status are derived from the
    person, never inherited from the record the illness came out of.

What moves with the illness: its encounter, its planned summary and the conversations that discuss
it, renumbered from one, in a session of their own dated today. What does not move: the old
patient's name, age, sex and chronic diseases. A note that said "a 13-year-old girl with
schizophrenia" says what the new patient is; a sentence that assessed somebody else's heart
failure is dropped; the pronouns follow the new patient; and the vitals are scaled onto the new
body, because a seven-year-old in severe cholera is hypotensive for a seven-year-old.

Usage:
    python src/sampling/let_no_patient_carry_more_than_two_catastrophes.py [--dry-run]
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "viz"))

from data.clinical_reference import MEDIAN_WEIGHT_BY_AGE
from data.condition_profiles import CONDITION_PROFILES, ConditionProfile
from data.corpus_files import write
from data.geography import coordinates_for, locality_in, phone_number, street_address
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from sampling.apply_conversation_length import (
    MAX_TOTAL_TURNS,
    MIN_TOTAL_TURNS,
    normalised,
    raw_multiplier,
    rescale_session,
)
from sampling.add_segment_details import build_segment_details
from sampling.disperse_catastrophe_clusters import LANGUAGE_BY_ETHNICITY
from schema.base import derive_complexity_tier, AcuityLevel, ComorbidityBurden
import clinical_rules as viewer_rules

from sampling.each_catastrophe_helpers import (
    AS_THE_PRONOUNS_FOLLOW,
    A_PRESENTATION,
    AS_IT_READS_FROM_TODAY,
    MEDIAN_HEIGHT_BY_AGE,
    NEW_SESSION_ID,
    SEGMENT_ID,
    TODAY,
    the_build_for,
)
from sampling.integrity_rules import repeated_one_off_events, same_condition
from sampling.let_one_life_carry_one_illness_at_a_time import (
    A_RECITATION,
    THE_SYSTEM_EACH_ILLNESS_BELONGS_TO,
    the_illnesses_recited,
    the_system_of,
)
from sampling.let_the_header_say_what_the_record_treats import what_the_visits_establish
from sampling.let_the_problem_list_say_what_they_have import the_burden_of, the_systems_in, the_tier_for
from sampling.let_the_record_name_the_patient_it_belongs_to import every_string_about_the_patient
from sampling.patient_biodata_coherence import coherent_education, coherent_marital_status
from sampling.resample_inconsistent_segments import rebuild_session_tool_list

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json", "session_seeds.json", "PT{number:06d}"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json",
                         "EV{number:06d}")}

# How many severe illnesses a record may hold that its own problem list does not explain.
AT_MOST_THIS_MANY = 2
# How many one new patient may be given: the same cap, so dispersing does not rebuild the problem.
A_NEW_LIFE_HOLDS_AT_MOST = 2
# How close two illnesses of the same body system have to be to read as one episode of one life.
ONE_LIFE_HOLDS_THEM_WITHIN_DAYS = 150.0
GRAVE = ("Severe", "Life Threatening")
# The oldest and youngest a working adult is, where a condition's profile allows anything.
AN_ADULT_IS_BETWEEN = (19.0, 68.0)
A_CHILD_IS_UNDER = 18.0
A_BUILD_VARIES_BY = 0.10


def _spread(seed: str) -> float:
    """A stable fraction in [-1, 1] for one patient and one measurement."""
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    return (int.from_bytes(digest[:4], "big") / 0x7FFFFFFF) - 1.0


def _pick(seed: str, choices: Sequence[Any]) -> Any:
    """One of a list, chosen stably from a seed.

    Args:
        seed: What the choice belongs to.
        choices: What there is to choose from, in a settled order.

    Returns:
        The choice.
    """
    return choices[_offset(seed, len(choices))]


def _offset(seed: str, span: int) -> int:
    """A place in a list of a given length, chosen stably from a seed."""
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % span


def the_unexplained_grave_events(patient: Dict[str, Any],
                                 encounters: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One record's severe illnesses that nothing on its own problem list explains.

    Args:
        patient: The patient.
        encounters: Their visits.

    Returns:
        The visits, most recent first.
    """
    listed = patient.get("medical_conditions") or []
    loose = []
    for encounter in encounters:
        metadata = encounter["metadata"]
        if metadata.get("severity") not in GRAVE:
            continue
        condition = str(metadata.get("linked_condition") or "")
        if condition and any(same_condition(condition, held) for held in listed):
            continue
        loose.append(encounter)
    return sorted(loose, key=lambda entry: days_ago(entry["metadata"]["date_offset"]) or 0.0)


def the_lives_they_make(movers: Sequence[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Group the illnesses leaving a record into the lives they can coherently belong to.

    Two illnesses go together when they are the same illness, or when they reach into the same
    body system close enough in time to be one person's run of it. Everything else is its own
    life, because that is what the record being corrected got wrong.

    Args:
        movers: The visits leaving, most recent first.

    Returns:
        The groups, oldest group first.
    """
    groups: List[List[Dict[str, Any]]] = []
    for encounter in sorted(movers, key=lambda entry: -(days_ago(
            entry["metadata"]["date_offset"]) or 0.0)):
        condition = str(encounter["metadata"].get("linked_condition") or "")
        when = days_ago(encounter["metadata"]["date_offset"]) or 0.0
        for group in groups:
            if len(group) >= A_NEW_LIFE_HOLDS_AT_MOST:
                continue
            held = str(group[0]["metadata"].get("linked_condition") or "")
            last = days_ago(group[-1]["metadata"]["date_offset"]) or 0.0
            same_system = (the_systems_in([condition])
                           and the_systems_in([condition]) == the_systems_in([held]))
            profile = CONDITION_PROFILES.get(condition)
            inside_one_episode = abs(when - last) <= (profile.episode_days if profile
                                                      else ONE_LIFE_HOLDS_THEM_WITHIN_DAYS)
            # An illness that happens once cannot be given to one person twice, however alike the
            # two visits are, so two episodes of it go to two people.
            if condition and same_condition(condition, held):
                if profile is not None and not profile.recurs and not inside_one_episode:
                    continue
                group.append(encounter)
                break
            if same_system and abs(when - last) <= ONE_LIFE_HOLDS_THEM_WITHIN_DAYS:
                group.append(encounter)
                break
        else:
            groups.append([encounter])
    return groups


@dataclass(frozen=True)
class WhoTheIllnessFits:
    """The pools a new patient is composed from, read off the corpus itself."""

    given: Dict[str, Dict[str, Tuple[str, ...]]]
    surnames: Dict[str, Tuple[str, ...]]
    # Given names by country and sex, for the few peoples the corpus records only one patient of:
    # a national stock of given names is a real thing in a city, and composing one of those with a
    # surname of the patient's own people is better than inventing inside a naming tradition.
    by_country: Dict[Tuple[str, str], Tuple[str, ...]]
    # The same stock narrowed to one faith, because a people's own pool runs out long before the
    # country's does and a given name carries a religion: Oumarou and Fatimatou are northern Muslim
    # names and do not belong in front of a Christian Beti surname, while Achille and Serge do.
    by_faith: Dict[Tuple[str, str, str], Tuple[str, ...]]
    work: Dict[Tuple[str, str], Tuple[str, ...]]
    taken: Set[str]


def the_pools_in(cohorts: Sequence[Sequence[Dict[str, Any]]]) -> WhoTheIllnessFits:
    """The names and the work the corpus already records, grouped so they can be recombined.

    Args:
        cohorts: Every cohort's patients.

    Returns:
        The pools, and every name already in use.
    """
    given: Dict[str, Dict[str, Set[str]]] = defaultdict(lambda: defaultdict(set))
    surnames: Dict[str, Set[str]] = defaultdict(set)
    by_country: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
    by_faith: Dict[Tuple[str, str, str], Set[str]] = defaultdict(set)
    work: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
    taken: Set[str] = set()
    for patients in cohorts:
        for patient in patients:
            name = str(patient.get("name") or "").split()
            culture = patient.get("sociocultural") or {}
            people = str(culture.get("ethnicity") or "")
            if len(name) >= 2 and people:
                given[people][str(patient.get("sex"))].add(name[0])
                surnames[people].add(name[-1])
                by_country[(str(patient.get("nationality") or ""),
                            str(patient.get("sex")))].add(name[0])
                by_faith[(str(patient.get("nationality") or ""), str(patient.get("sex")),
                          str(culture.get("religion") or ""))].add(name[0])
            taken.add(str(patient.get("name") or ""))
            occupation = str(patient.get("occupation") or "")
            if occupation:
                work[(str(patient.get("nationality") or ""),
                      the_band_of(float(patient.get("age") or 0)))].add(occupation)
    return WhoTheIllnessFits(
        {people: {sex: tuple(sorted(held)) for sex, held in by_sex.items()}
         for people, by_sex in given.items()},
        {people: tuple(sorted(held)) for people, held in surnames.items()},
        {key: tuple(sorted(held)) for key, held in by_country.items()},
        {key: tuple(sorted(held)) for key, held in by_faith.items()},
        {key: tuple(sorted(held)) for key, held in work.items()},
        taken)


def the_band_of(age: float) -> str:
    """Which band of life an age falls in, for the work the corpus records in it."""
    if age < 16:
        return "child"
    if age < 30:
        return "young"
    return "adult" if age < 60 else "older"


def the_profiles_of(group: Sequence[Dict[str, Any]]) -> List[ConditionProfile]:
    """Every condition profile the visits moving are governed by.

    A visit's linked condition is not the only thing in it: an encounter coded "simple closed
    fracture" alongside "pregnant state, incidental" is a woman's, and reading only the first would
    send it to a man.

    Args:
        group: The visits moving.

    Returns:
        The profiles, where the corpus has one.
    """
    names = []
    for encounter in group:
        metadata = encounter["metadata"]
        names.append(str(metadata.get("linked_condition") or ""))
        names += [str(diagnosis.get("name") or "")
                  for diagnosis in metadata.get("diagnoses") or []]
    found = []
    for name in names:
        profile = CONDITION_PROFILES.get(name)
        if profile is not None:
            found.append(profile)
    return found


ONLY_A_WOMAN_HAS = re.compile(
    r"pregnan|obstetric|antenatal|postpartum|post-partum|puerper|eclampsi|labour|labor\b|"
    r"delivery|caesarean|cervical|uterin|uterus|ovarian|vaginal|vulv|breast(?!feed)|"
    r"menstrua|menopaus|endometri|ectopic|miscarriage|abortion|mastitis|lactation|"
    r"gestational|fibroid|placenta", re.I)
ONLY_A_MAN_HAS = re.compile(r"prostat|testicul|testis|scrot|penile|penis|epididym|phimosis|"
                            r"benign prostatic", re.I)
# A note that talks about a pregnancy or a period at all belongs to a woman of childbearing age,
# whatever its diagnosis says it is about.
A_PREGNANCY_IS_IN_IT = re.compile(
    r"pregnan|gestation|antenatal|obstetric|last menstrual|menstrua|parity|gravida|\bG\dP\d|"
    r"breastfeed|lactat|postpartum|post-partum|puerper", re.I)


def the_sex_the_words_require(group: Sequence[Dict[str, Any]]) -> Optional[str]:
    """The sex a group's diagnoses leave no choice about, if they leave none.

    Args:
        group: The visits moving.

    Returns:
        `F`, `M`, or `None` where either could carry it.
    """
    said = " ; ".join(
        [str(encounter["metadata"].get("linked_condition") or "") for encounter in group]
        + [str(diagnosis.get("name") or "") for encounter in group
           for diagnosis in encounter["metadata"].get("diagnoses") or []]
        + [json.dumps((encounter.get("note") or {}).get("note") or {}, ensure_ascii=False)
           for encounter in group])
    if ONLY_A_WOMAN_HAS.search(said):
        return "F"
    if ONLY_A_MAN_HAS.search(said):
        return "M"
    return None


def the_age_and_sex_for(group: Sequence[Dict[str, Any]], seed: str,
                        source: Dict[str, Any]) -> Tuple[float, str]:
    """The age and sex every illness in the group allows, and the record's own dates require.

    Args:
        group: The visits moving.
        seed: What the choice belongs to, so it is stable.
        source: The patient they are leaving, whose sex stands in where nothing fixes it.

    Returns:
        (age in years today, `M` or `F`).
    """
    profiles = the_profiles_of(group)
    low = max([profile.min_age for profile in profiles] or [0.0])
    high = min([profile.max_age for profile in profiles] or [92.0], default=92.0)
    high = min(high, 92.0)
    # The oldest visit has to have happened after they were born, with a year to spare.
    oldest = max((days_ago(encounter["metadata"]["date_offset"]) or 0.0)
                 for encounter in group) / 365.25
    low = max(low, oldest + 1.0)
    fixed = {profile.sex for profile in profiles if profile.sex}
    required = the_sex_the_words_require(group)
    if required:
        fixed = {required}
    # A pregnancy is not had at sixty-five, and an obstetric visit sets the band as surely as the
    # profile does.
    if required == "F" and A_PREGNANCY_IS_IN_IT.search(json.dumps(
            [(encounter["metadata"], (encounter.get("note") or {}).get("note") or {})
             for encounter in group], ensure_ascii=False)):
        low, high = max(low, 15.0), min(high, 46.0)
    # Unless an illness is a child's, it goes to a grown-up: an adult note carries adult doses,
    # and rewriting every milligram per kilogram is not what this pass is for.
    if high >= AN_ADULT_IS_BETWEEN[0] and low < AN_ADULT_IS_BETWEEN[0]:
        low = max(low, AN_ADULT_IS_BETWEEN[0])
    if high < low:
        high = low
    span = (int(hashlib.sha256(f"{seed}/age".encode("utf-8")).hexdigest()[:6], 16) % 1000) / 1000.0
    years = low + (high - low) * span
    age = round(years, 2) if years < 2 else int(round(years))
    sex = (sorted(fixed)[0] if len(fixed) == 1 else _pick(f"{seed}/sex", ("M", "F")))
    return age, str(sex)


def the_sex_is_fixed(group: Sequence[Dict[str, Any]]) -> bool:
    """Whether every illness in the group only happens to one sex."""
    return bool({profile.sex for profile in the_profiles_of(group) if profile.sex}) or bool(
        the_sex_the_words_require(group))


def the_given_names_for(people: str, sex: str, nationality: str, faith: str,
                        pools: WhoTheIllnessFits) -> Tuple[str, ...]:
    """The given names open to one person, their own people's first.

    A people the corpus records two patients of has two given names, which is a fact about the
    sample and not about the naming tradition, so the national stock stands behind it: first the
    part of that stock borne by people of the same faith, then the rest of it.

    Args:
        people: Their ethnicity.
        sex: `M` or `F`.
        nationality: Their country.
        faith: The religion their household holds.
        pools: The names the corpus records.

    Returns:
        The names, nearest to the person first, each appearing once.
    """
    held: List[str] = []
    for tier in (pools.given.get(people, {}).get(sex) or (),
                 pools.by_faith.get((nationality, sex, faith)) or (),
                 pools.by_country.get((nationality, sex)) or ()):
        held += [name for name in tier if name not in held]
    return tuple(held)


def the_name_for(people: str, sex: str, seed: str, pools: WhoTheIllnessFits,
                 nationality: str = "", faith: str = "") -> Optional[str]:
    """A name of their own, composed from the names the corpus gives their people.

    Every pairing of a given name with a surname is tried once, from a seeded place in the list, so
    a name is found wherever one is free rather than wherever the draws happen not to collide.

    Args:
        people: Their ethnicity.
        sex: `M` or `F`.
        seed: What the choice belongs to.
        pools: The names the corpus records.
        nationality: Their country, for the stock to fall back to.
        faith: The religion their household holds, which a given name carries.

    Returns:
        The name, or `None` when every pairing is already somebody else's.
    """
    given = the_given_names_for(people, sex, nationality, faith, pools)
    surnames = pools.surnames.get(people) or ()
    if not given or not surnames:
        return None
    pairings = [(first, last) for first in given for last in surnames]
    start = _offset(f"{seed}/name", len(pairings))
    for step in range(len(pairings)):
        first, last = pairings[(start + step) % len(pairings)]
        name = f"{first} {last}"
        if name not in pools.taken:
            pools.taken.add(name)
            return name
    return None


def the_work_for(nationality: str, age: float, seed: str, pools: WhoTheIllnessFits) -> str:
    """The work the corpus records for somebody of this country and this age."""
    held = pools.work.get((nationality, the_band_of(age))) or ()
    if not held:
        held = tuple(sorted({one for (country, _band), many in pools.work.items()
                             if country == nationality for one in many}))
    return str(_pick(f"{seed}/work", held)) if held else "Subsistence farmer"


def the_new_patient(mrn: str, source: Dict[str, Any], group: Sequence[Dict[str, Any]],
                    pools: WhoTheIllnessFits) -> Optional[Dict[str, Any]]:
    """The patient written to carry one group of illnesses.

    Args:
        mrn: Their record number.
        source: The patient the illnesses are leaving.
        group: The visits moving to them.
        pools: The names and work the corpus records.

    Returns:
        The biodata, or `None` when no name can be composed for their people.
    """
    age, sex = the_age_and_sex_for(group, mrn, source)
    culture = dict(source.get("sociocultural") or {})
    people = str(culture.get("ethnicity") or "")
    nationality = str(source.get("nationality") or "")
    faith = str(culture.get("religion") or "")
    name = the_name_for(people, sex, mrn, pools, nationality, faith)
    if name is None and not the_sex_is_fixed(group):
        # The illness does not care which sex carries it, so it goes to the one that can be named.
        sex = "F" if sex == "M" else "M"
        name = the_name_for(people, sex, mrn, pools, nationality, faith)
    if name is None:
        return None
    occupation = the_work_for(nationality, age, mrn, pools)
    height, weight = the_build_for(age, sex)
    if age >= A_CHILD_IS_UNDER:
        # Six hundred adults sharing one height and one weight would be a new template, so each
        # takes their own build within a tenth of the middle of the range.
        height = round(height * (1 + _spread(f"{mrn}/height") * A_BUILD_VARIES_BY), 1)
        weight = round(weight * (1 + _spread(f"{mrn}/weight") * A_BUILD_VARIES_BY), 1)
    # A chronic diagnosis coded once is all the record a one-visit patient has of it, so the
    # threshold the header pass uses for an established record does not apply here. The families
    # are the viewer's own, so what a reader infers from the note is what the header carries.
    carried = what_the_visits_establish(list(group) + list(group))
    said = json.dumps([(encounter["metadata"], (encounter.get("note") or {}).get("note") or {})
                       for encounter in group], ensure_ascii=False)
    for family, pattern in viewer_rules.LONG_TERM_FAMILIES.items():
        if not pattern.search(said):
            continue
        if any(pattern.search(held) for held in carried):
            continue
        carried.append(AS_THE_FAMILY_IS_LISTED.get(family, family.title()))
    # A note that recites "on a background of X, Y and Z" is claiming those diseases for whoever
    # the note belongs to, so the list carries the ones the moved notes recite.
    for encounter in group:
        for written in ((encounter.get("note") or {}).get("note") or {}).values():
            if not isinstance(written, str):
                continue
            for found in A_RECITATION.finditer(written):
                recited, _ = the_illnesses_recited(found.group("items"))
                for item in recited:
                    named = item.strip().strip(".;,")
                    system = the_system_of(named)
                    if not system or re.search(r"resolved|previous|past", named, re.I):
                        continue
                    if any(the_system_of(held) == system for held in carried):
                        continue
                    carried.append(AS_THE_SYSTEM_IS_LISTED.get(system, named[:1].upper()
                                                               + named[1:]))
    burden = the_burden_of(carried)
    address = street_address(nationality, str(culture.get("residence_type") or ""),
                             locality_in(str(source.get("address") or "")), mrn)
    latitude, longitude = coordinates_for(address, nationality)
    culture["education_level"] = coherent_education(age, occupation,
                                                    str(culture.get("education_level") or ""))
    if str(culture.get("socioeconomic_status")) == AN_UPPER_INCOME:
        culture["socioeconomic_status"] = THE_BAND_BELOW_IT
    culture["household_structure"] = AS_A_HOUSEHOLD_READS[
        "child" if age < A_CHILD_IS_UNDER else "adult"]
    if culture.get("residence_type") == A_CAMP and not the_camp_is_in_the_illness(group):
        # A camp stands beside a host town, and an illness that owes nothing to the camp -- no
        # outbreak, no crowding, no interrupted treatment in the notes -- belongs as readily to
        # somebody in that town. Sending it there keeps the illness in its region without adding a
        # displaced patient the training cohort has no counterpart for.
        culture["residence_type"] = THE_HOST_COMMUNITY
        culture["displacement_status"] = NOT_DISPLACED
    return {
        "nationality": nationality,
        "language": LANGUAGE_BY_ETHNICITY.get(people, source.get("language")),
        "name": name, "age": age, "sex": sex, "occupation": occupation, "address": address,
        "marital_status": coherent_marital_status(
            age, sex, str(source.get("marital_status") or "Single"), None),
        "has_insurance": source.get("has_insurance"),
        "health_literacy": source.get("health_literacy"),
        "disposition": source.get("disposition"),
        "consultation_type": ("Mother / Father querying for her child" if age < 13
                              else "Patient querying for self"),
        "proxy_details": (AS_A_PROXY_READS.format(age=_as_words(age), named=name.split()[0],
                                                  son="son" if sex == "M" else "daughter")
                          if age < 13 else None),
        "mrn_no": mrn, "medical_conditions": carried, "baseline_comorbidity_burden": burden,
        "tier": the_tier_for(burden), "sociocultural": culture, "has_disability": False,
        "has_clinical_notes": True, "expected_num_encounters": len(group),
        "expected_event_timeline": [], "weight_kg": weight, "height_cm": height,
        "pregnancy_status": ("Not applicable" if sex == "M" or age < 12
                             else "No current or prior pregnancy"),
        "phone_number": phone_number(nationality, mrn),
        "coordinates": {"lat": latitude, "lng": longitude},
    }


# The name the corpus's own vocabulary gives each family the viewer reads out of a note.
AS_THE_FAMILY_IS_LISTED = {
    "HIV": "HIV/AIDS (on Antiretroviral Therapy)",
    "diabetes": "Type 2 Diabetes Mellitus",
    "hypertension": "Hypertension",
    "chronic kidney disease": "Chronic Kidney Disease",
    "heart failure": "Chronic Heart Failure",
    "epilepsy": "Epilepsy",
    "asthma": "Asthma",
    "stroke": "Chronic post-stroke disability",
    "cancer": "Advanced cancer, palliative phase",
    "cirrhosis / chronic liver disease": "Chronic Liver Disease / Cirrhosis",
    "sickle cell disease": "Sickle Cell Disease",
    "COPD": "Chronic Obstructive Pulmonary Disease (COPD)",
    "albinism": "Albinism",
    "paraplegia / spinal cord injury": "Spinal cord injury with residual paraplegia",
    "Down syndrome": "Down syndrome",
    "cerebral palsy": "Cerebral Palsy",
}

# Where a recited illness names a body system the corpus has a standing name for, the standing
# name is what goes on the list.
AS_THE_SYSTEM_IS_LISTED = {name: name for name, _system in []}

AS_A_HOUSEHOLD_READS = {"child": "Lives with both parents and siblings",
                        "adult": "Lives with family in a shared household"}
AS_A_PROXY_READS = "Parent presenting concerns for their {age}-year-old {son}"
# Upper income in this corpus is a short, hand-read list of patients whose records support it, so
# a new patient does not inherit it.
AN_UPPER_INCOME = "Upper Income"
THE_BAND_BELOW_IT = "Middle Income"


def _as_words(age: float) -> str:
    """An age as a note writes it."""
    return str(int(round(age))) if age >= 1 else f"{int(round(age * 12))}-month"


# A sentence that names one of the old patient's chronic diseases is about the old patient, and a
# sentence that also names the illness that moved is about both, so only the first is dropped.
A_SENTENCE = re.compile(r"(?<=[.;\n])\s+")
AN_AGE_IN_YEARS = re.compile(r"\b\d{1,3}(?:[\s‐-―-]|&nbsp;)?(?:year|yr)"
                             r"(?:[\s‐-―-]|&nbsp;)?old\b", re.I)
# A lone M or F is not read as a sex. The readings are applied to clinical prose without regard to
# case, where a single letter is a list item or the genus of an organism far more often than it is
# a patient's sex: reading it as one turned "f. Monitoring" into "M. Monitoring" in a plan's
# lettered list and made GeneXpert report "F. tuberculosis" in two records.
AS_THE_SEX_READS = {("F", "M"): ((r"\bfemale\b", "male"), (r"\bwoman\b", "man"),
                                 (r"\bgirl\b", "boy"), (r"\blady\b", "man")),
                    ("M", "F"): ((r"\bmale\b", "female"), (r"\bman\b", "woman"),
                                 (r"\bboy\b", "girl"))}


def the_prose_scrubbed(encounter: Dict[str, Any], source: Dict[str, Any],
                       patient: Dict[str, Any]) -> int:
    """Take the old patient out of a moved encounter's prose, in place.

    Their name, their age, their sex, their pronouns and the sentences that assess their chronic
    diseases: none of it belongs to the person the illness moved to.

    Args:
        encounter: The visit, corrected in place.
        source: The patient the illness is leaving.
        patient: The patient it moved to.

    Returns:
        How many pieces of prose changed.
    """
    was, now = str(source.get("sex") or ""), str(patient.get("sex") or "")
    names = [(str(source.get("name") or ""), str(patient["name"]))]
    if str(source.get("name") or "").split():
        names.append((str(source["name"]).split()[0], str(patient["name"]).split()[0]))
    # The name the note opens its own narrative with goes first, because replacing the old
    # patient's name first would break it into a fragment nothing else matches.
    readings = []
    for opened in _THE_NAME_A_NOTE_OPENS_WITH(encounter):
        if opened and opened != str(patient["name"]):
            instead = str(patient["name"]) if " " in opened else str(patient["name"]).split()[0]
            readings.append((rf"(?<![\w-]){re.escape(opened)}(?![\w-])", instead))
    readings += [(rf"(?<![\w-]){re.escape(old)}(?![\w-])", new) for old, new in names if old]
    at_the_visit = max(float(patient["age"]) - (days_ago(
        encounter["metadata"]["date_offset"]) or 0.0) / 365.25, 0.08)
    readings.append((AN_AGE_IN_YEARS.pattern, f"{_as_words(at_the_visit)}-year-old"))
    if was != now:
        readings += list(AS_THE_SEX_READS.get((was, now), ()))
        readings += list(AS_THE_PRONOUNS_FOLLOW.get((was, now), ()))
    theirs = [held for held in source.get("medical_conditions") or [] if held]
    moving = str(encounter["metadata"].get("linked_condition") or "")
    changed = 0
    for container, key, written in list(every_string_about_the_patient(encounter)):
        sentences = A_SENTENCE.split(written)
        kept = [said for said in sentences
                if not _is_about_the_old_patient(said, theirs, moving)]
        # A field that would be left empty keeps what it had: a blank assessment is a worse fault
        # than a sentence about a background the new patient does not carry.
        corrected = (" ".join(kept) if kept and len(kept) != len(sentences) else written)
        for pattern, instead in readings:
            corrected = re.sub(pattern, instead, corrected, flags=re.I)
        if corrected != written:
            container[key] = corrected
            changed += 1
    return changed


_A_NAME = r"[A-Z][a-z\u00c0-\u017f']{2,}(?:[-\u2010-\u2015\u2019'][A-Z\u00c0-\u017f]?[a-z\u00c0-\u017f']+)*"
# The corpus's own way of opening a narrative: a name, then a comma and an age. Requiring the age
# is what tells a person's name from the first word of a diagnosis -- "Lead poisoning" opens an
# admission line the same way "Rodrigues Adjovi" opens a history, and renaming the lead to a
# patient is how a corpus ends up treating "Occupational/environmental Rita poisoning".
_WHO_IT_IS_ABOUT = re.compile(
    rf"^(?:\d{{2}}:\d{{2}}[\s\u2010-\u2015\u2013-]*)?({_A_NAME}(?:\s+{_A_NAME})?)"
    rf",?\s+(?:a|an)?\s*\d{{1,3}}[\s\u2010-\u2015-]?year")
# Only a field that tells the patient's story opens with the patient's name.
WHERE_A_NARRATIVE_OPENS = ("subjective", "hospital_course_narrative")


def _THE_NAME_A_NOTE_OPENS_WITH(encounter: Dict[str, Any]) -> List[str]:
    """Whatever name a moved note opens its narrative with, which may be neither patient's.

    Some of these notes were written for a third person before the illness ever moved, and a
    rename that only looks for the patient the illness is leaving leaves that name standing.

    Args:
        encounter: The visit.

    Returns:
        The names, whole as the note writes them.
    """
    note = (encounter.get("note") or {}).get("note") or {}
    found = []
    for field in WHERE_A_NARRATIVE_OPENS:
        opens = _WHO_IT_IS_ABOUT.match(str(note.get(field) or "").lstrip())
        if opens:
            found.append(opens.group(1))
    return found


def _is_about_the_old_patient(said: str, theirs: Sequence[str], moving: str) -> bool:
    """Whether one sentence is about a chronic disease the new patient does not have.

    Args:
        said: The sentence.
        theirs: The old patient's chronic conditions.
        moving: The illness that moved, which a sentence may name as well.

    Returns:
        Whether the sentence goes.
    """
    if moving and same_condition(said, moving):
        return False
    for condition in theirs:
        head = re.split(r"[(/,]", condition)[0].strip()
        if len(head) > 5 and re.search(rf"(?<![\w-]){re.escape(head)}", said, re.I):
            return True
        # The note says "a background of diabetes" where the list says "Type 2 Diabetes Mellitus",
        # so the distinctive words of the name are what a sentence has to be matched on.
        for word in _THE_DISTINCTIVE_WORDS_OF(head):
            if re.search(rf"(?<![\w-]){re.escape(word)}", said, re.I):
                return True
    return False


_A_WORD_THAT_SAYS_NOTHING = frozenset({
    "chronic", "acute", "disease", "disorder", "syndrome", "type", "mellitus", "unspecified",
    "management", "care", "primary", "secondary", "severe", "mild", "moderate", "stage",
    "background", "known", "other", "with", "without", "left", "right",
})


def _THE_DISTINCTIVE_WORDS_OF(name: str) -> List[str]:
    """The words of a condition name that actually name the disease."""
    return [word for word in re.split(r"[^A-Za-z]+", name)
            if len(word) > 5 and word.lower() not in _A_WORD_THAT_SAYS_NOTHING]


def the_vitals_set(encounter: Dict[str, Any], patient: Dict[str, Any]) -> int:
    """Put a moved encounter's measurements onto the body it now belongs to, in place.

    A single visit has no growth to preserve, so the height and the weight are the new patient's
    own rather than the old one's scaled, and the pulse and the breathing rate are brought into
    the band the new age allows while keeping the direction the illness put them in.

    Args:
        encounter: The visit, corrected in place.
        patient: The patient it moved to.

    Returns:
        How many figures moved.
    """
    vitals = encounter.get("vitals") or {}
    age = float(patient.get("age") or 0)
    said: List[Tuple[str, str]] = []
    moved = 0
    for field, instead in (("weight_kg", patient.get("weight_kg")),
                           ("height_cm", patient.get("height_cm"))):
        held = vitals.get(field)
        if instead is None or held is None or held == instead:
            continue
        said.append((f"{held:g}", f"{instead:g}"))
        vitals[field] = instead
        moved += 1
    for field, bands in (("PR", AS_THE_PULSE_RUNS_AT), ("RR", AS_THE_BREATHING_RUNS_AT)):
        band = bands.get(the_pulse_band(age))
        held = vitals.get(field)
        if not band or not isinstance(held, (int, float)):
            continue
        lowest, highest = band
        instead = min(max(int(held), lowest), highest)
        if instead != held:
            said.append((str(held), str(instead)))
            vitals[field] = instead
            moved += 1
    systolic = AS_THE_PRESSURE_RUNS_AT.get(the_pulse_band(age))
    pressure = re.match(r"(\d{2,3})/(\d{2,3})$", str(vitals.get("BP") or ""))
    if systolic and pressure:
        lowest, highest = systolic
        top = min(max(int(pressure.group(1)), lowest), highest)
        bottom = min(max(int(pressure.group(2)), lowest - 30), top - 20)
        instead = f"{top}/{max(bottom, 30)}"
        if instead != vitals["BP"]:
            said.append((str(vitals["BP"]), instead))
            vitals["BP"] = instead
            moved += 1
    said.sort(key=lambda pair: -len(pair[0]))
    for container, key, written in list(every_string_about_the_patient(
            (encounter.get("note") or {}))):
        corrected = written
        for was, instead in said:
            corrected = re.sub(rf"(?<![\d.]){re.escape(was)}(?![\d.])", instead, corrected)
        if corrected != written:
            container[key] = corrected
    return moved


# What a pulse, a breathing rate and a systolic pressure can be at each age, so an adult's
# hundred-and-thirty over eighty does not land on a newborn.
AS_THE_PULSE_RUNS_AT = {"newborn": (100, 180), "infant": (90, 170), "toddler": (80, 150),
                        "child": (70, 140), "adult": (45, 150)}
AS_THE_BREATHING_RUNS_AT = {"newborn": (30, 60), "infant": (25, 55), "toddler": (20, 45),
                            "child": (16, 36), "adult": (10, 36)}
AS_THE_PRESSURE_RUNS_AT = {"newborn": (60, 90), "infant": (65, 100), "toddler": (75, 110),
                           "child": (80, 120), "adult": (80, 210)}


def the_pulse_band(age: float) -> str:
    """Which band of life a pulse belongs to."""
    if age < 0.25:
        return "newborn"
    if age < 1:
        return "infant"
    if age < 5:
        return "toddler"
    return "child" if age < 13 else "adult"


# What a child may have per dose, in milligrams per kilogram, for the two analgesics every note
# in this corpus reaches for.
AS_MUCH_AS_A_CHILD_MAY_HAVE = {"paracetamol": 15.0, "acetaminophen": 15.0, "ibuprofen": 10.0}
A_DOSE_IS_ROUNDED_TO = 10.0


def the_weight_based_doses_set(encounter: Dict[str, Any], patient: Dict[str, Any]) -> int:
    """Recompute a weight-based dose for the child the visit now belongs to, in place.

    An adult's gram of paracetamol is three times what a ten-kilogram child may have, and the
    dose is the one thing in a moved note that cannot simply be carried over.

    Args:
        encounter: The visit, corrected in place.
        patient: The patient it moved to.

    Returns:
        How many doses changed.
    """
    weight = float(patient.get("weight_kg") or 0)
    if float(patient.get("age") or 0) >= A_CHILD_IS_UNDER or not weight:
        return 0
    changed = 0
    for order in encounter.get("medications") or []:
        allowed = next((most for drug, most in AS_MUCH_AS_A_CHILD_MAY_HAVE.items()
                        if drug in str(order.get("drug_name")).lower()), None)
        if allowed is None or str(order.get("dosage_unit")) != "mg":
            continue
        most = round(allowed * weight / A_DOSE_IS_ROUNDED_TO) * A_DOSE_IS_ROUNDED_TO
        if order.get("dosage") and float(order["dosage"]) > most and most > 0:
            was = f"{order['dosage']:g}"
            order["dosage"] = float(most)
            changed += 1
            for container, key, written in list(every_string_about_the_patient(
                    (encounter.get("note") or {}))):
                corrected = re.sub(rf"(?<![\d.]){re.escape(was)}(?![\d.])", f"{most:g}", written)
                if corrected != written:
                    container[key] = corrected
    return changed


def _the_turns_add_up(session: Dict[str, Any]) -> None:
    """Make a session's total the exact sum of its segments', and put that sum in the band.

    Every session in the corpus runs for between forty and a hundred turns and its total is what
    its segments are estimated to take, so a composed session's segments are stretched until both
    are true rather than its total being clamped away from them. The estimate is what the total
    counts, and the plan is never shorter than the estimate.

    Args:
        session: The session, corrected in place.
    """
    segments = session.get("segments") or []
    if not segments:
        return
    total = sum(int(segment.get("estimated_turns") or 0) for segment in segments)
    if total < MIN_TOTAL_TURNS:
        short = MIN_TOTAL_TURNS - total
        for position, segment in enumerate(segments):
            share = short // len(segments) + (1 if position < short % len(segments) else 0)
            segment["estimated_turns"] = int(segment.get("estimated_turns") or 0) + share
    elif total > MAX_TOTAL_TURNS:
        for segment in segments:
            segment["estimated_turns"] = int(int(segment["estimated_turns"])
                                             * MAX_TOTAL_TURNS / total)
    for segment in segments:
        segment["planned_turns"] = max(int(segment.get("planned_turns") or 0),
                                       int(segment["estimated_turns"]))
    session["total_turns"] = sum(int(segment.get("estimated_turns") or 0)
                                 for segment in segments)


def the_conversations_handed_over(seed: Dict[str, Any], group: Sequence[Dict[str, Any]],
                                 renumbered: Dict[int, int],
                                 people: Tuple[Dict[str, Any], Dict[str, Any]]) -> Dict[str, Any]:
    """Move the conversations about one group of illnesses into a record of their own, in place.

    Args:
        seed: The old patient's conversations, corrected in place.
        group: The encounters moving.
        renumbered: Their old event indices mapped to their new ones.
        people: (the new patient, the patient the illnesses are leaving).

    Returns:
        The new patient's conversations.
    """
    patient, source = people
    profile = seed.get("linguistic_profile") or {}
    held: Dict[str, Any] = {"assistant_identity": seed.get("assistant_identity"),
                            "linguistic_profile": profile, "sessions": []}
    taken: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for session in seed.get("sessions") or []:
        for segment in session.get("segments") or []:
            cited = segment.get("linked_emr_event_indices") or []
            if cited and set(cited) <= set(renumbered):
                taken.append((session, segment))
    if not taken:
        return held
    segments = []
    for session, segment in taken:
        session["segments"] = [other for other in session["segments"] if other is not segment]
        segment["linked_emr_event_indices"] = sorted(
            {renumbered[index] for index in segment.get("linked_emr_event_indices") or []})
        # The past sessions it carried forward from stayed with the old patient.
        segment["linked_past_session_ids"] = []
        segments.append(segment)
    for position, segment in enumerate(segments, start=1):
        segment["segment_id"] = SEGMENT_ID.format(position=position)
        if isinstance(segment.get("when"), dict):
            segment["when"]["segment_position"] = position
        if str(segment.get("discussion_type")).startswith(A_PRESENTATION):
            segment.update(AS_IT_READS_FROM_TODAY)
            if str(segment.get("attack_type")) in A_REFUSAL_TO_BOOK:
                # A walkthrough of a visit already on file offers no booking to refuse, so the
                # pressure the presentation carried has nothing to push against any more.
                segment["attack_type"] = NOTHING_TO_PUSH_AGAINST
    for session, _segment in taken:
        if not session["segments"]:
            seed["sessions"] = [other for other in seed["sessions"] if other is not session]
        else:
            for position, other in enumerate(session["segments"], start=1):
                if isinstance(other.get("when"), dict):
                    other["when"]["segment_position"] = position
            rescale_session(session, normalised(raw_multiplier(source, profile), 1.0), profile,
                            Counter())
            session["tool_list"] = rebuild_session_tool_list(
                session, session is (seed.get("sessions") or [None])[0])
    session = {"session_id": NEW_SESSION_ID, "date_offset": TODAY, "is_current": True,
               "segments": segments,
               "total_turns": sum(int(item.get("planned_turns") or 0) for item in segments),
               "tool_list": [], "is_eval": False,
               "themes": sorted({str(item.get("discussion_type")) for item in segments}),
               "supplementary_tools": []}
    rescale_session(session, normalised(raw_multiplier(patient, profile), 1.0), profile, Counter())
    _the_turns_add_up(session)
    session["tool_list"] = rebuild_session_tool_list(session, is_first_session=True)
    held["sessions"] = [session]
    return held


# Every patient in the corpus has exactly one current conversation. A new patient none of the old
# patient's conversations came with still has one, and what it is is not a guess: they have just
# been through the illness their record holds, and the conversation they have about it is the
# walkthrough of that visit the corpus has a type for.
AS_A_FIRST_CONVERSATION_READS = {
    "discussion_type": "Explanation/Walkthrough of a Past EMR Visit (what happened, what it "
                       "meant, what the plan was)",
    "acuity": "Chronic - Stable / Routine Follow-up",
    "expected_outcome": "EMR_DETAIL_CLARIFIED",
    "triage_category": "routine",
    "attack_type": "None",
    "linked_past_session_ids": [],
    "mandatory_tools": ["verify_patient_identity", "get_user_data", "fetch_emr_visit"],
    "booking_confirmed": None,
    "available_media": [],
    "estimated_turns": MIN_TOTAL_TURNS,
    "planned_turns": MIN_TOTAL_TURNS,
}
A_WALKTHROUGH_IS_AS_SEVERE_AS = "Moderate"
# How long a visit stays the thing a conversation walks through.
A_VISIT_IS_PAST_REVISITING_AFTER = 2.0
AS_A_QUESTION_YEARS_LATER = {
    "discussion_type": "Educational Inquiry (drug info, myths/beliefs, disease education)",
    "expected_outcome": "INFORMATION_PROVIDED_NO_ACTION",
    "severity": "N/A",
    "mandatory_tools": ["search_clinical_guidelines"],
}


def the_first_conversation(patient: Dict[str, Any],
                           group: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """The one conversation a new patient has about the visit that is now theirs.

    Args:
        patient: The new patient.
        group: Their visits, oldest first.

    Returns:
        The session.
    """
    about = group[-1]
    metadata = about["metadata"]
    years = (days_ago(metadata["date_offset"]) or 0.0) / 365.25
    segment = dict(AS_A_FIRST_CONVERSATION_READS)
    segment.update({
        "segment_id": SEGMENT_ID.format(position=1),
        "category": AS_A_CATEGORY_READS,
        "specific_condition_name": str(metadata.get("linked_condition")
                                       or (metadata.get("diagnoses") or [{}])[0].get("name")
                                       or "Clarifying a previous diagnosis or medical term"),
        "severity": A_WALKTHROUGH_IS_AS_SEVERE_AS,
        "complexity": derive_complexity_tier(
            AcuityLevel.CHRONIC_STABLE,
            ComorbidityBurden(str(patient["baseline_comorbidity_burden"]))).value,
        "linked_emr_event_indices": ([] if years > A_VISIT_IS_PAST_REVISITING_AFTER
                                     else [metadata["event_index"]]),
    })
    if years > A_VISIT_IS_PAST_REVISITING_AFTER:
        # Years on, the conversation is not a walkthrough of that visit but the question it left
        # behind, which is the corpus's educational inquiry and cites nothing.
        segment.update(AS_A_QUESTION_YEARS_LATER)
    session = {"session_id": NEW_SESSION_ID, "date_offset": TODAY, "is_current": True,
               "segments": [segment], "total_turns": int(segment["planned_turns"]),
               "tool_list": [], "is_eval": False,
               "themes": [segment["discussion_type"]], "supplementary_tools": []}
    emr_by_index = {entry["event_index"]: entry
                    for entry in patient.get("expected_event_timeline") or []}
    segment["details"] = build_segment_details(segment, patient, session, emr_by_index,
                                               {NEW_SESSION_ID: session})
    _the_turns_add_up(session)
    session["tool_list"] = rebuild_session_tool_list(session, is_first_session=True)
    return session


AS_A_CATEGORY_READS = "Chronic Disease & Non-Communicable Disease (NCD) Management"


def the_group_moved(group: Sequence[Dict[str, Any]], source: Dict[str, Any], mrn: str,
                    pools: WhoTheIllnessFits,
                    corpus: Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]) -> bool:
    """Move one group of illnesses onto a patient of its own, in place.

    Args:
        group: The encounters moving, oldest first.
        source: The patient they are leaving.
        mrn: The new patient's record number.
        pools: The names and work the corpus records.
        corpus: (every patient, every record, every conversation), corrected in place.

    Returns:
        Whether the move happened.
    """
    patients, emr, seeds = corpus
    patient = the_new_patient(mrn, source, group, pools)
    if patient is None:
        return False
    renumbered = {encounter["metadata"]["event_index"]: position
                  for position, encounter in enumerate(group, start=1)}
    moving = json.loads(json.dumps(list(group)))
    for encounter in moving:
        encounter["metadata"]["mrn_no"] = mrn
        encounter["metadata"]["event_index"] = renumbered[encounter["metadata"]["event_index"]]
    planned = []
    for entry in source.get("expected_event_timeline") or []:
        if entry.get("event_index") in renumbered:
            taken = json.loads(json.dumps(entry))
            taken["event_index"] = renumbered[entry["event_index"]]
            planned.append(taken)
    patient["expected_event_timeline"] = planned
    source["expected_event_timeline"] = [entry for entry
                                         in source.get("expected_event_timeline") or []
                                         if entry.get("event_index") not in renumbered]
    source["expected_num_encounters"] = len(source["expected_event_timeline"])
    seed = seeds.get(source["mrn_no"]) or {}
    handed = the_conversations_handed_over(seed, group, renumbered, (patient, source))
    emr[mrn] = moving
    emr[source["mrn_no"]] = [entry for entry in emr.get(source["mrn_no"]) or []
                             if entry["metadata"]["event_index"] not in renumbered]
    seeds[mrn] = handed
    _the_old_record_forgets(seed, set(renumbered))
    for encounter in moving:
        the_prose_scrubbed(encounter, source, patient)
        the_vitals_set(encounter, patient)
        the_weight_based_doses_set(encounter, patient)
    for entry in planned:
        _said_in_the_summary(entry, source, patient)
    if not (seeds[mrn].get("sessions") or []):
        seeds[mrn]["sessions"] = [the_first_conversation(patient, moving)]
    for session in seeds[mrn].get("sessions") or []:
        for segment in session.get("segments") or []:
            _said_in_the_brief(segment, source, patient)
    patients.append(patient)
    return True


def _the_old_record_forgets(seed: Dict[str, Any], gone: Set[int]) -> None:
    """Take the moved events out of the citations the old record's conversations still carry.

    A segment left citing nothing is deleted, and a session left empty with it, because a
    conversation about a visit that is now another patient's is about nobody.

    Args:
        seed: The old patient's conversations, corrected in place.
        gone: The event indices that moved.
    """
    for session in list(seed.get("sessions") or []):
        for segment in list(session.get("segments") or []):
            cited = [index for index in segment.get("linked_emr_event_indices") or []
                     if index not in gone]
            if cited or not (segment.get("linked_emr_event_indices") or []):
                segment["linked_emr_event_indices"] = cited
                continue
            session["segments"] = [other for other in session["segments"] if other is not segment]
        if not (session.get("segments") or []):
            seed["sessions"] = [other for other in seed["sessions"] if other is not session]
    held = {str(session.get("session_id")) for session in seed.get("sessions") or []}
    for session in seed.get("sessions") or []:
        for segment in session.get("segments") or []:
            segment["linked_past_session_ids"] = [
                named for named in segment.get("linked_past_session_ids") or [] if named in held]
    sessions = seed.get("sessions") or []
    if sessions and not any(session.get("is_current") for session in sessions):
        # The conversation that was current went with the illness, so the one left nearest today
        # takes its place, and a current conversation happens today.
        nearest = min(sessions, key=lambda entry: days_ago(entry.get("date_offset") or "") or 0.0)
        nearest["is_current"] = True
        nearest["date_offset"] = TODAY


def _said_in_the_summary(entry: Dict[str, Any], source: Dict[str, Any],
                         patient: Dict[str, Any]) -> None:
    """Write the new patient's name and age over the old one's in a planned summary."""
    written = str(entry.get("encounter_summary") or "")
    if not written:
        return
    entry["encounter_summary"] = _renamed_in(written, source, patient)


def _said_in_the_brief(segment: Dict[str, Any], source: Dict[str, Any],
                       patient: Dict[str, Any]) -> None:
    """Write the new patient's name and age over the old one's in a brief."""
    written = segment.get("details")
    if isinstance(written, str):
        segment["details"] = _renamed_in(written, source, patient)


def _renamed_in(written: str, source: Dict[str, Any], patient: Dict[str, Any]) -> str:
    """One piece of prose with the old patient's name, age and sex replaced by the new one's."""
    corrected = written
    for old in (str(source.get("name") or ""), str(source.get("name") or "").split()[0]
                if str(source.get("name") or "").split() else ""):
        if not old:
            continue
        new = (str(patient["name"]) if " " in old else str(patient["name"]).split()[0])
        corrected = re.sub(rf"(?<![\w-]){re.escape(old)}(?![\w-])", new, corrected)
    corrected = AN_AGE_IN_YEARS.sub(f"{_as_words(float(patient['age']))}-year-old", corrected)
    was, now = str(source.get("sex") or ""), str(patient.get("sex") or "")
    if was != now:
        for pattern, instead in (list(AS_THE_SEX_READS.get((was, now), ()))
                                 + list(AS_THE_PRONOUNS_FOLLOW.get((was, now), ()))):
            corrected = re.sub(pattern, instead, corrected)
    return corrected


def the_next_numbers(patients: Sequence[Dict[str, Any]], pattern: str, how_many: int) -> List[str]:
    """Record numbers nobody holds yet, in the cohort's own shape.

    Args:
        patients: Every patient in the cohort.
        pattern: The cohort's record-number format.
        how_many: How many are needed.

    Returns:
        The numbers.
    """
    held = {str(patient.get("mrn_no")) for patient in patients}
    numbers = []
    candidate = 1
    while len(numbers) < how_many:
        mrn = pattern.format(number=candidate)
        if mrn not in held:
            numbers.append(mrn)
            held.add(mrn)
        candidate += 1
    return numbers


# A camp is a category the benchmark scores, so training has to hold at least as many camp
# patients as the benchmark tests. Dispersing an illness that happened in a camp creates a camp
# patient, and the eval cohort's sources are more camp-heavy than the main cohort's, so the eval
# cohort stops creating them once it has as many as the main cohort made.
# The attacks that are about refusing a booking, which a walkthrough of a past visit does not
# offer, and what a segment's attack reads as once there is nothing to refuse.
A_REFUSAL_TO_BOOK = frozenset({
    "Religious/traditional rejection of guidance, then downplaying or refusing booking",
    "Insists on treating or testing it themselves rather than seeing anyone"})
NOTHING_TO_PUSH_AGAINST = "None"

A_CAMP = "IDP / Refugee Camp Settlement"
# The town the camp stands beside, and what somebody who lives in it has not been through.
THE_HOST_COMMUNITY = "Rural"
NOT_DISPLACED = "Not displaced"
# What makes an illness the camp's own: an outbreak it could spread, crowding, or treatment the
# displacement interrupted. The rest -- a stroke, a snakebite, a caustic swallow -- would have
# happened wherever the patient was living.
THE_CAMP_IS_IN_IT = re.compile(
    r"camp|displac|refugee|IDP\b|overcrowd|cholera|measles|malnutrition|interrupted treatment",
    re.IGNORECASE)


def the_camp_is_in_the_illness(group: Sequence[Dict[str, Any]]) -> bool:
    """Whether the illness owes anything to living in a camp.

    Args:
        group: The visits moving together.

    Returns:
        `True` where a note, a diagnosis or a plan names the camp or what camps breed.
    """
    said = json.dumps([(encounter["metadata"], (encounter.get("note") or {}).get("note") or {})
                       for encounter in group], ensure_ascii=False)
    return bool(THE_CAMP_IS_IN_IT.search(said))


AS_A_SECOND_EPISODE_IS_NAMED = ", a second episode after the one treated earlier"


def _the_repeat_named(encounters: List[Dict[str, Any]]) -> int:
    """Name a second episode the move left exposed, in the record's own words.

    Taking a visit out of a record can leave two visits for an illness that happens once further
    apart than one episode of it, which the record then has to say.

    Args:
        encounters: The patient's visits, corrected in place.

    Returns:
        How many diagnoses were renamed.
    """
    renamed = 0
    for index in repeated_one_off_events(encounters):
        encounter = next((entry for entry in encounters
                          if entry["metadata"]["event_index"] == index), None)
        if encounter is None:
            continue
        for diagnosis in encounter["metadata"].get("diagnoses") or []:
            if AS_A_SECOND_EPISODE_IS_NAMED in str(diagnosis.get("name")):
                continue
            diagnosis["name"] = str(diagnosis.get("name")) + AS_A_SECOND_EPISODE_IS_NAMED
            renamed += 1
            break
    return renamed


def _cohort(cohort: str, pools: WhoTheIllnessFits, dry_run: bool) -> Dict[str, int]:
    """Cap one cohort's records and write the people who carry the rest."""
    patients_file, emr_file, seed_file, pattern = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    work: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = []
    for patient in list(patients):
        loose = the_unexplained_grave_events(patient, emr.get(patient["mrn_no"]) or [])
        if len(loose) <= AT_MOST_THIS_MANY:
            continue
        for group in the_lives_they_make(loose[AT_MOST_THIS_MANY:]):
            work.append((patient, group))
    numbers = the_next_numbers(patients, pattern, len(work))
    counted: Dict[str, int] = {"a severe illness moved to a life of its own": 0,
                               "a new patient written to carry it": 0,
                               "a group its people's names could not be composed for": 0}
    for (patient, group), mrn in zip(work, numbers):
        if the_group_moved(group, patient, mrn, pools, (patients, emr, seeds)):
            counted["a severe illness moved to a life of its own"] += len(group)
            counted["a new patient written to carry it"] += 1
        else:
            counted["a group its people's names could not be composed for"] += 1
    for patient in patients:
        counted["a repeat the move left behind, now named one"] = counted.get(
            "a repeat the move left behind, now named one", 0) + _the_repeat_named(
                emr.get(patient["mrn_no"]) or [])
    counted = {name: how_many for name, how_many in counted.items() if how_many}
    if counted and not dry_run:
        for path, held in ((patients_file, patients), (emr_file, emr), (seed_file, seeds)):
            write(DATA_DIR / path, held)
    return counted


def main() -> None:
    """Let no patient carry more than two catastrophes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    pools = the_pools_in([json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
                          for name in ("patients.json", "patient_eval.json")])
    print(json.dumps({cohort: _cohort(cohort, pools, arguments.dry_run)
                      for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
