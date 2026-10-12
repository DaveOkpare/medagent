"""
Gives every patient's surplus catastrophes to the people they should have happened to.

A hundred and four patients carry more than one life-threatening illness inside a single year with
no chronic disease to explain it: a healthy woman takes cholera, an acute abdomen and typhoid inside
eight months, and nothing in her record says why she and not her neighbour. The illnesses are real
and the corpus exists to cover them. The patient is what is wrong.

So each patient keeps at most two -- the one their own problem list explains, and otherwise the most
recent, which the rest of their record was built towards -- and never two inside one year. Every
other catastrophe moves to a patient of its own, created for it: the same country, the same town, the
same people, the same means, because the epidemiology the corpus was sampled for has to survive the
move. The name, the age and the work are their own, and the age is one the illness actually occurs
at, read off the ages the corpus already gives it rather than guessed.

What the visit recorded beside the catastrophe becomes the new patient's background, because a
pregnancy or a diabetes charted at that visit is theirs: a record cannot move an illness and leave
the body it happened to behind. Then every name and age the moved notes and conversations speak
aloud is the new patient's, since a note that calls them by the old patient's name has moved nobody.

Deleting the surplus instead would take real presentations out of the corpus. Spreading them across
one patient's record would leave one unlucky person with every catastrophe in the sample.

Usage:
    python src/sampling/share_out_the_catastrophes.py [--dry-run] [--cohort train|eval]
"""

import argparse
import json
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.condition_profiles import CONDITION_PROFILES, ConditionKind, profile_for
from data.naming_cultures import NAMES_OF_A_PEOPLE, places_the_person
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.apply_conversation_length import normalised, raw_multiplier, rescale_session
from sampling.disperse_catastrophe_clusters import Recipient, biodata, moved_segments, session_for
from sampling.let_the_chat_follow_the_visit import THE_SAME_ILLNESS_SHARES, TOO_COMMON

DATA_DIR = ROOT / "data"
COHORTS = {"train": ("patients.json", "emr.json", "session_seeds.json"),
           "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

# What makes a visit a catastrophe: the record calls it life-threatening, or it happened in intensive
# care, which is the same statement made by where the patient was put.
A_CATASTROPHE_IS_CALLED = "Life Threatening"
AN_INTENSIVE_SETTING = "ICU"
# How much of a life one catastrophe is allowed to account for. Two are a hard year; two inside one
# year, with nothing chronic underneath, is a record rather than a life.
A_PATIENT_CARRIES_AT_MOST = 2
AND_NEVER_TWO_WITHIN_DAYS = 365.0
# How long after a conversation the hospital visit it dispatched the patient to may be.
A_DISPATCH_IS_ANSWERED_WITHIN = 14.0
# How much of a word identifies an illness: enough to tell anaphylaxis from anaemia, and not so much
# that anaphylaxis and anaphylactic become different diseases.
A_STEM_IS = 6
# What a conversation records when it has called an ambulance.
SENT_TO_HOSPITAL = "EMERGENCY_DISPATCH"
# What makes the pile-up worth undoing: two unrelated catastrophes inside one year, on somebody whose
# problem list does not already account for a run of severe illness.
A_CLUSTER_IS = 2
A_PROBLEM_LIST_THAT_EXPLAINS_IT = 1
# How far a new patient's age may fall from the age of the patient the illness is leaving, before the
# ages the illness actually occurs at are allowed to override it.
AN_AGE_NEARBY_WITHIN_YEARS = 8
# How near in age somebody has to be before their occupation says anything about this one.
AN_OCCUPATION_SUITS_AN_AGE_WITHIN = 6
# How close another patient's weight has to be before their age says anything about this body.
A_WEIGHT_PLACES_AN_AGE_WITHIN = 0.12
DAYS_PER_YEAR = 365.25
# Nobody attends a clinic on the day they are born, and a record that starts at birth is a record
# about a birth.
A_YEAR_OF_LIFE_BEFORE_THE_FIRST_VISIT = 1
A_PLAUSIBLE_AGE = (1, 94)
# Below this a patient does not hold their own consultation, and a parent holds it for them. These
# are the ages the corpus's own records keep to.
A_CHILD_DOES_NOT_CONSULT_UNDER = 13
A_PARENT_STOPS_CONSULTING_AT = 18
SPEAKING_FOR_THEMSELVES = "Patient querying for self"
A_PARENT_SPEAKING = "Mother / Father querying for her child"
A_PARENT_SPEAKING_OF = "Mother presenting concerns for her {age}-year-old {child}"
A_CHILD_IS = {"M": "son", "F": "daughter"}
# Where the old record files nothing, an admission is filed under the category the corpus files
# admissions under.
A_CATEGORY_FOR_AN_ADMISSION = "Emergency, Trauma & Urgent Care"
# What the record says about pregnancy for somebody it cannot arise in.
PREGNANCY_DOES_NOT_ARISE = "Not applicable"
# What a problem list is for: the diagnoses that do not end.
A_PROBLEM_LIST_CARRIES = frozenset({ConditionKind.CHRONIC, ConditionKind.CONGENITAL})
# A name the catalogue does not know, that names an episode rather than a standing diagnosis. A
# ketoacidosis is a crisis of a diabetes and the diabetes is what the problem list carries; without
# this, matching "diabetic ketoacidosis" against a list that says "diabetes" puts the crisis on it.
AN_EPISODE_RATHER_THAN_A_DIAGNOSIS = re.compile(
    r"^(?:acute|severe|decompensated|suspected)\b|"
    r"\b(?:crisis|ketoacidosis|shock|injury|flare|exacerbation|attack|poisoning|envenomation|"
    r"haemorrhage|hemorrhage|arrest|sepsis|coma)\b", re.I)

# A record number is written as its cohort writes them: the training cohort numbers PT000001 and the
# evaluation cohort EV000001, and a new person belongs to the cohort they were created in.
MRN = "{prefix}{number:06d}"
A_RECORD_NUMBER = re.compile(r"^([A-Za-z]*)(\d+)$")

# How a patient is spoken of in a note or a conversation, where moving the illness has to move the
# person too. An age is written half a dozen ways and all of them are the same number.
AN_AGE_SPOKEN = r"\b{age}\b(?=\s*[-‑– ]?\s*(?:year|yr|yo\b|y/o\b))|(?<=aged )\b{age}\b|\b{age}(?=\s?[MF]\b)"


@dataclass(frozen=True)
class Episode:
    """One life-threatening visit, and when it happened."""

    days: float
    event_index: int
    condition: str
    weight_kg: Optional[float]


def catastrophes_of(encounters: Sequence[Dict[str, Any]]) -> List[Episode]:
    """Every life-threatening visit in one record, most recent first."""
    found = []
    for encounter in encounters:
        metadata = encounter.get("metadata") or {}
        days = parse_date_offset_days_ago(str(metadata.get("date_offset") or ""))
        if days is None:
            continue
        setting = str(metadata.get("setting") or "")
        if metadata.get("severity") != A_CATASTROPHE_IS_CALLED and not setting.startswith(AN_INTENSIVE_SETTING):
            continue
        named = " | ".join(item.get("name") or "" for item in metadata.get("diagnoses") or [])
        found.append(Episode(days, int(metadata.get("event_index") or 0), named,
                             (encounter.get("vitals") or {}).get("weight_kg")))
    return sorted(found, key=lambda episode: episode.days)


def is_clustered(patient: Dict[str, Any], episodes: Sequence[Episode]) -> bool:
    """Whether this patient's catastrophes pile up in a way no life explains.

    Two life-threatening illnesses inside one year is the pile-up; a problem list with more than one
    chronic disease on it is the explanation, and a patient who has one is left alone.

    Args:
        patient: The patient, read for their problem list.
        episodes: Their catastrophes.

    Returns:
        Whether the surplus should be shared out.
    """
    if len(patient.get("medical_conditions") or []) > A_PROBLEM_LIST_THAT_EXPLAINS_IT:
        return False
    for start in episodes:
        within = {_bare(other.condition) for other in episodes
                  if 0 <= abs(other.days - start.days) <= AND_NEVER_TWO_WITHIN_DAYS}
        if len(within) >= A_CLUSTER_IS:
            return True
    return False


def _explained_by(patient: Dict[str, Any], episode: Episode) -> bool:
    """Whether the patient's own problem list accounts for this catastrophe."""
    listed = {_bare(str(item)) for item in patient.get("medical_conditions") or []}
    spoken = _bare(episode.condition)
    return any(word and word in spoken for word in listed)


def _bare(text: str) -> str:
    """One label with its punctuation and casing taken off, for comparing to another."""
    return re.sub(r"[^a-z0-9 ]+", " ", text.lower()).strip()


def _far_enough_from(episode: Episode, others: Iterable[Episode]) -> bool:
    """Whether this catastrophe is a clear year from every one already kept."""
    return all(abs(episode.days - other.days) >= AND_NEVER_TWO_WITHIN_DAYS for other in others)


def dispatched_to(seed: Dict[str, Any], episodes: Sequence[Episode]) -> List[Episode]:
    """The catastrophes a conversation sent this patient to, which are therefore theirs.

    A chat that calls an ambulance and an admission a week later are one event told twice. Moving
    the admission leaves the chat calling an ambulance to nowhere, so an admission a conversation
    reached is anchored where it is.

    Args:
        seed: The patient's conversations.
        episodes: Their catastrophes.

    Returns:
        The ones a conversation reached.
    """
    anchored = []
    for session in seed.get("sessions") or []:
        when = parse_date_offset_days_ago(str(session.get("date_offset") or ""))
        if when is None:
            continue
        for segment in session.get("segments") or []:
            for episode in episodes:
                if not 0 <= when - episode.days <= A_DISPATCH_IS_ANSWERED_WITHIN:
                    continue
                # Either the conversation called an ambulance, and this is the admission that
                # answered it, or it named this illness by name.
                if _asks_about(segment, episode):
                    anchored.append(episode)
    return anchored


def _sends_them_in(segment: Dict[str, Any]) -> bool:
    """Whether this conversation ends by sending the patient to hospital."""
    return (str(segment.get("severity") or "") == A_CATASTROPHE_IS_CALLED
            and str(segment.get("expected_outcome") or "") == SENT_TO_HOSPITAL)


def _asks_about(segment: Dict[str, Any], episode: Episode) -> bool:
    """Whether this conversation names this catastrophe."""
    asked = _words_of(str(segment.get("specific_condition_name") or ""))
    return bool(asked) and any(len(asked & _words_of(name)) >= min(THE_SAME_ILLNESS_SHARES, len(asked))
                               for name in episode.condition.split(" | "))


def kept_by(patient: Dict[str, Any], episodes: Sequence[Episode],
            anchored: Sequence[Episode] = ()) -> List[Episode]:
    """The catastrophes this patient keeps: the ones a life explains.

    The patient's own problem list speaks first -- an illness their chronic disease accounts for is
    genuinely theirs -- and the most recent speaks next, because the rest of the record was written
    towards it.

    Args:
        patient: The patient, read for their problem list.
        episodes: Their catastrophes, most recent first.
        anchored: The ones a conversation sent them to, which stay regardless of the cap.

    Returns:
        The ones that stay, in the order they were chosen.
    """
    explained = [episode for episode in episodes if _explained_by(patient, episode)]
    kept: List[Episode] = list(anchored)
    for episode in list(explained) + list(episodes):
        if len(kept) >= A_PATIENT_CARRIES_AT_MOST:
            break
        if episode not in kept and _far_enough_from(episode, kept):
            kept.append(episode)
    return kept


def shared_out(surplus: Sequence[Episode]) -> List[List[Episode]]:
    """The surplus catastrophes grouped into the patients that will carry them.

    One person may carry two, a clear year apart, and no more. Anything else needs a person of their
    own.

    Args:
        surplus: The catastrophes leaving one record, most recent first.

    Returns:
        One list of catastrophes per new patient.
    """
    groups: List[List[Episode]] = []
    for episode in surplus:
        room = next((group for group in groups
                     if len(group) < A_PATIENT_CARRIES_AT_MOST and _far_enough_from(episode, group)), None)
        if room is None:
            groups.append([episode])
        else:
            room.append(episode)
    return groups


# ---- who the illness is given to -------------------------------------------------------------------


@dataclass(frozen=True)
class WhoTheCorpusKnows:
    """What the corpus already shows about an illness and a country, which a new person is drawn from.

    Nothing here is invented. The ages are the ages the corpus's own patients have this illness at,
    and the work is work its own patients of that nationality do, so a new person is a rearrangement
    of the sample rather than an addition to it.
    """

    ages_by_condition: Dict[str, Tuple[int, int]]
    ages_by_weight: Tuple[Tuple[float, int], ...]
    everyone: Tuple["Somebody", ...]
    chronic_names: Tuple[str, ...]

    def names_for(self, nationality: str, sex: str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
        """The given names people of this country and sex carry, and the family names they carry."""
        return self._names_held_by([person for person in self.everyone
                                    if person.nationality == nationality], sex)

    def names_among(self, ethnicity: str, sex: str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
        """The given names this people's men or women carry, and the family names they carry.

        A country is not a naming system. Drawing a Nigerian name from the country's pool crosses
        Hausa given names with Igbo family ones, which is nobody's name; drawing it from the people
        keeps the two halves together.
        """
        return self._names_held_by([person for person in self.everyone
                                    if person.ethnicity and person.ethnicity == ethnicity], sex)

    @staticmethod
    def _names_held_by(here: List["Somebody"], sex: str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
        """The given names one group's men or women carry, and the family names the group carries."""
        theirs = [person for person in here if person.sex == sex] or here
        return (tuple(sorted({person.given for person in theirs if person.given})),
                tuple(sorted({person.family for person in here if person.family})))

    def work_at(self, nationality: str, age: int) -> Tuple[str, ...]:
        """The work people of this country do at about this age.

        An occupation belongs to an age before it belongs to a country: a ten-year-old is not a
        tailor anywhere, and the corpus's own records say so by never giving one the job.
        """
        here = [person for person in self.everyone if person.nationality == nationality]
        near = [person.occupation for person in (here or self.everyone)
                if person.occupation and abs(person.age - age) <= AN_OCCUPATION_SUITS_AN_AGE_WITHIN]
        if near:
            return tuple(sorted(set(near)))
        anywhere = [person.occupation for person in self.everyone
                    if person.occupation and abs(person.age - age) <= AN_OCCUPATION_SUITS_AN_AGE_WITHIN]
        return tuple(sorted(set(anywhere)))


@dataclass(frozen=True)
class Somebody:
    """One patient the corpus already has, read only for what a new person can be drawn from."""

    nationality: str
    sex: str
    age: int
    given: str
    family: str
    occupation: str
    ethnicity: str = ""


def what_the_corpus_knows(patients: Sequence[Dict[str, Any]], emr: Dict[str, Any]) -> WhoTheCorpusKnows:
    """Read the ages each illness occurs at and the work each country's patients do.

    Args:
        patients: Every patient.
        emr: Every patient's visits.

    Returns:
        The two tables a new person's age and work are drawn from.
    """
    ages: Dict[str, List[int]] = {}
    everyone: List[Somebody] = []
    by_mrn = {patient["mrn_no"]: patient for patient in patients}
    for patient in patients:
        parts = str(patient.get("name") or "").split()
        if len(parts) < 2 or not isinstance(patient.get("age"), (int, float)):
            continue
        everyone.append(Somebody(str(patient.get("nationality") or ""), str(patient.get("sex") or ""),
                                 int(patient["age"]), parts[0], parts[-1],
                                 str(patient.get("occupation") or "").strip(),
                                 str((patient.get("sociocultural") or {}).get("ethnicity") or "")))
    for mrn, encounters in emr.items():
        patient = by_mrn.get(mrn)
        if patient is None or not isinstance(patient.get("age"), (int, float)):
            continue
        for encounter in encounters:
            for item in (encounter.get("metadata") or {}).get("diagnoses") or []:
                ages.setdefault(_bare(str(item.get("name") or "")), []).append(int(patient["age"]))
    return WhoTheCorpusKnows(
        {name: (min(seen), max(seen)) for name, seen in ages.items() if seen},
        tuple(sorted((float(patient["weight_kg"]), int(patient["age"])) for patient in patients
                     if patient.get("weight_kg") and isinstance(patient.get("age"), (int, float)))),
        tuple(everyone),
        tuple(sorted({str(item).strip() for patient in patients
                      for item in patient.get("medical_conditions") or [] if item}
                     | {name for name, profile in CONDITION_PROFILES.items()
                        if profile.kind in A_PROBLEM_LIST_CARRIES})))


def an_age_the_illness_occurs_at(episodes: Sequence[Episode], source_age: int,
                                 known: WhoTheCorpusKnows, draw: random.Random,
                                 weight_kg: Optional[float] = None) -> int:
    """An age near the patient the illness is leaving, that the illness and the body both allow.

    A Wilms tumour does not move to a fifty-year-old however near her the original patient's age
    was, and an admission that weighed eight kilograms did not happen to a six-year-old. The
    condition catalogue says what ages an illness occurs at, and the weight the visit recorded says
    what ages that body can be; the nearby age is taken only where both allow it.

    Args:
        episodes: The catastrophes moving to this person.
        source_age: The age of the patient they are leaving.
        known: What the corpus shows, used for illnesses the catalogue does not name.
        draw: The source of the small difference from the original age.
        weight_kg: What the moved visit weighed, where it weighed anybody.

    Returns:
        The age.
    """
    low, high = _the_band_the_illness_allows(episodes, known)
    if weight_kg is not None:
        low, high = _narrowed_to(_the_band_the_body_allows(weight_kg, known), (low, high))
    low = max(low, _old_enough_for(episodes))
    nearby = source_age + draw.randint(-AN_AGE_NEARBY_WITHIN_YEARS, AN_AGE_NEARBY_WITHIN_YEARS)
    return max(low, min(max(low, high), nearby))


def _old_enough_for(episodes: Sequence[Episode]) -> int:
    """The least age somebody can be and still have been alive at the oldest visit moving to them."""
    oldest = max((episode.days for episode in episodes), default=0.0)
    return int(oldest // DAYS_PER_YEAR) + A_YEAR_OF_LIFE_BEFORE_THE_FIRST_VISIT


def _narrowed_to(band: Optional[Tuple[int, int]], within: Tuple[int, int]) -> Tuple[int, int]:
    """Two age bands overlapped, or the second alone where they do not meet."""
    if band is None:
        return within
    low, high = max(band[0], within[0]), min(band[1], within[1])
    return (low, high) if low <= high else band


def _the_band_the_illness_allows(episodes: Sequence[Episode],
                                 known: WhoTheCorpusKnows) -> Tuple[int, int]:
    """The ages every illness on the moved visits occurs at."""
    low, high = A_PLAUSIBLE_AGE
    for episode in episodes:
        for name in episode.condition.split(" | "):
            profile = _catalogued(name.strip())
            band = ((int(profile.min_age), int(profile.max_age)) if profile
                    else known.ages_by_condition.get(_bare(name)))
            low, high = _narrowed_to(band, (low, high))
    return low, high


def _the_band_the_body_allows(weight_kg: float, known: WhoTheCorpusKnows) -> Optional[Tuple[int, int]]:
    """The ages the corpus's own patients are at roughly this weight."""
    near = [age for weighed, age in known.ages_by_weight
            if abs(weighed - weight_kg) <= max(weight_kg * A_WEIGHT_PLACES_AN_AGE_WITHIN, 1.0)]
    return (min(near), max(near)) if near else None


def a_name_among(people: Optional[str], who: Tuple[str, str, str], known: WhoTheCorpusKnows,
                 draw: random.Random, taken: Iterable[str]) -> Optional[str]:
    """A name of the same people, or failing that of the same country, that nobody carries.

    The people come before the country, because a country is not a naming system: Nigeria's pool
    crosses Hausa given names with Igbo family ones and names nobody. Where the corpus knows too few
    of a people's names, its names for the country are drawn from instead, and failing that the
    curated table for the people the old patient's own name places them among.

    Args:
        people: The people the old patient's name places them among, where it places them.
        who: (their people, their country, their sex), which the names are drawn by.
        known: What the corpus shows, read for its names.
        draw: The source of the draw.
        taken: The names the cohort already uses.

    Returns:
        The name, or `None` where no table knows enough names.
    """
    ethnicity, nationality, sex = who
    # The corpus's own names come before the curated table either way: a people's name table says
    # nothing about which names a man is given and which a woman is, and a record that calls a boy
    # Beatrice has named nobody.
    pools = [known.names_among(ethnicity, sex), known.names_for(nationality, sex)]
    own = NAMES_OF_A_PEOPLE.get(people or "")
    if own and len(own) >= 2:
        pools.append((own, own))
    unused = set(taken)
    for givens, families in pools:
        if not givens or not families:
            continue
        pairs = [(given, family) for given in givens for family in families if given != family]
        draw.shuffle(pairs)
        for given, family in pairs:
            name = f"{given.title()} {family.title()}"
            if name not in unused:
                return name
    return None


def work_in(where: Tuple[str, int], known: WhoTheCorpusKnows, draw: random.Random,
            unlike: str) -> str:
    """Work somebody of this country and age does, which is not the old patient's work.

    Args:
        where: (their country, their age).
        known: What the corpus shows about who does what.
        draw: The source of the draw.
        unlike: The old patient's work, which is theirs.

    Returns:
        The occupation.
    """
    pool = [item for item in known.work_at(*where) if item != unlike]
    return draw.choice(pool) if pool else unlike


def background_from(encounters: Sequence[Dict[str, Any]], episodes: Sequence[Episode],
                    source: Dict[str, Any], known: WhoTheCorpusKnows) -> List[str]:
    """What the moved visits recorded beside the catastrophe, which is the new patient's background.

    A pregnancy, a diabetes or an HIV charted at the visit belongs to the body the catastrophe
    happened to, so it moves with it rather than being guessed at afterwards.

    Args:
        encounters: The visits moving to the new patient.
        episodes: Those visits' catastrophes, whose own names are not background.
        source: The patient the illness is leaving, whose chronic diseases the moved notes may
            already speak of as present.

    Returns:
        The background conditions, in the order the visits name them.
    """
    background: List[str] = []
    for encounter in encounters:
        for item in (encounter.get("metadata") or {}).get("diagnoses") or []:
            named = str(item.get("name") or "").strip()
            if not named:
                continue
            # The catastrophe itself contributes nothing, but a catastrophe that is an episode of a
            # lasting disease contributes that disease, which is what the problem list is for.
            carried = _what_a_problem_list_carries(named, known)
            if carried and carried not in background:
                background.append(carried)
    return background + _what_the_notes_already_assume(encounters, background, source)


def _the_standing_disease_in(name: str, known: WhoTheCorpusKnows) -> Optional[str]:
    """The lasting disease a diagnosis names, written the way the corpus's problem lists write it.

    A decompensated cirrhosis is an episode of a cirrhosis, and a diabetic ketoacidosis an episode
    of a diabetes. The episode does not belong on a problem list and the disease underneath it
    does, so the disease is looked up rather than the words of the episode copied across.

    Args:
        name: The diagnosis as the visit wrote it.
        known: What the corpus shows, read for the diseases its problem lists carry.

    Returns:
        The corpus's own name for that disease, or `None` where the diagnosis names none.
    """
    spoken = _words_of(name)
    # Every word of the disease has to be in the diagnosis, not merely one of them. A single shared
    # stem makes a dehydration an anaemia and a breathlessness a diabetes: "hypertension" is inside
    # "essential primary hypertension" and nothing is inside "acute breathlessness".
    matching = [listed for listed in known.chronic_names
                if (words := _words_of(listed)) and words <= spoken]
    return max(matching, key=len) if matching else None


def _catalogued(name: str) -> Optional[Any]:
    """The catalogue's entry for a condition, however the record capitalised it."""
    for written in (name, name.title(), name.capitalize()):
        profile = profile_for(written)
        if profile is not None:
            return profile
    return None


def _what_a_problem_list_carries(name: str, known: WhoTheCorpusKnows) -> Optional[str]:
    """What this diagnosis puts on a problem list, which may be the disease under it or nothing.

    The condition catalogue answers first. Where it does not know the wording -- "Essential
    (primary) hypertension" against its "Hypertension" -- the corpus's own problem lists answer,
    and a diagnosis that names an episode contributes the disease that episode is an episode of.

    Args:
        name: The diagnosis as the visit wrote it.
        known: What the corpus shows.

    Returns:
        What goes on the list, or `None` where nothing does.
    """
    profile = _catalogued(name)
    if profile is not None:
        return name if profile.kind in A_PROBLEM_LIST_CARRIES else None
    standing = _the_standing_disease_in(name, known)
    if standing is None:
        return None
    return standing if AN_EPISODE_RATHER_THAN_A_DIAGNOSIS.search(name) else name


def _is_long_term(name: str, known: WhoTheCorpusKnows) -> bool:
    """Whether a diagnosis is one a problem list carries, rather than an episode that ends."""
    profile = _catalogued(name)
    if profile is not None:
        return profile.kind in A_PROBLEM_LIST_CARRIES
    return not AN_EPISODE_RATHER_THAN_A_DIAGNOSIS.search(name) and _is_named_by(name, known)


def _is_named_by(name: str, known: WhoTheCorpusKnows) -> bool:
    """Whether the corpus's own problem lists carry a disease this diagnosis names."""
    return _the_standing_disease_in(name, known) is not None


def _what_the_notes_already_assume(encounters: Sequence[Dict[str, Any]], background: Sequence[str],
                                   source: Dict[str, Any]) -> List[str]:
    """The old patient's chronic diseases that the moved notes speak of as already present.

    A note that opens "known hypertensive, on amlodipine" has stated a fact about the body it was
    written about. Moving the note without the fact leaves a record describing a disease its patient
    does not have, so the disease moves too.

    Args:
        encounters: The visits moving, read for their written notes.
        background: What the visits' own diagnoses already give.
        source: The patient the illness is leaving.

    Returns:
        The further conditions the notes assume.
    """
    written = " ".join(str(value) for encounter in encounters
                       for value in ((encounter.get("note") or {}).get("note") or {}).values()
                       if isinstance(value, str)).lower()
    already = {_bare(item) for item in background}
    spoken_of = _words_of(written)
    found = []
    for condition in source.get("medical_conditions") or []:
        # Every word that names the disease, not the first word: the first word of "Chronic
        # Hepatitis B" is "chronic", which is in every note ever written.
        wanted = _words_of(str(condition))
        if wanted and wanted <= spoken_of and _bare(str(condition)) not in already:
            found.append(str(condition))
    return found


# ---- making the moved record speak the new patient's name ------------------------------------------


def how_they_are_named(source: Dict[str, Any], recipient: Recipient) -> List[Tuple[str, str]]:
    """Every way the old patient is spoken of, and what the new patient is called instead.

    The whole name goes first: rewriting the given name first would leave the family name standing
    beside a stranger's.

    Args:
        source: The patient the illness is leaving.
        recipient: The patient it is going to.

    Returns:
        (pattern, replacement) pairs, longest name first.
    """
    was, now = str(source.get("name") or "").split(), recipient.name.split()
    if not was or not now:
        return []
    spoken = [(re.escape(" ".join(was)), recipient.name)]
    for old, new in ((was[0], now[0]), (was[-1], now[-1])):
        if len(old) > 2 and old != new:
            spoken.append((rf"\b{re.escape(old)}\b", new))
    age = source.get("age")
    if isinstance(age, (int, float)):
        spoken.append((AN_AGE_SPOKEN.format(age=int(age)), str(recipient.age)))
    return spoken


def spoken_as(text: str, named: Sequence[Tuple[str, str]]) -> str:
    """One passage with the old patient's name and age replaced by the new patient's."""
    for pattern, replacement in named:
        text = re.sub(pattern, replacement, text)
    return text


def _rewritten_in_place(holder: Dict[str, Any], named: Sequence[Tuple[str, str]]) -> int:
    """Rewrite every string this mapping holds, however deeply it is nested."""
    rewritten = 0
    for key, value in list(holder.items()):
        if isinstance(value, str):
            if (settled := spoken_as(value, named)) != value:
                holder[key] = settled
                rewritten += 1
        elif isinstance(value, dict):
            rewritten += _rewritten_in_place(value, named)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    rewritten += _rewritten_in_place(item, named)
    return rewritten


# ---- moving the record ------------------------------------------------------------------------------

THE_FIRST_VISIT = 1
A_SESSION = "S-{position:03d}"
# A conversation that calls an ambulance happens the day before the admission it leads to.
A_DAY_BEFORE_THE_ADMISSION = 1
# Where a moved conversation remembers the date it came from, until it is given a session.
CAME_FROM = "_came_from"


def _moved_encounters(encounters: Sequence[Dict[str, Any]], episodes: Sequence[Episode],
                      mrn: str) -> Tuple[List[Dict[str, Any]], Dict[int, int]]:
    """The visits that are moving, renumbered from the start of the new record.

    Returns:
        The visits, and what each one's old index has become.
    """
    wanted = [episode.event_index for episode in sorted(episodes, key=lambda item: -item.days)]
    taken, renumbered = [], {}
    for position, old in enumerate(wanted, start=THE_FIRST_VISIT):
        found = next((item for item in encounters
                      if (item.get("metadata") or {}).get("event_index") == old), None)
        if found is None:
            continue
        moved = json.loads(json.dumps(found))
        moved["metadata"]["mrn_no"] = mrn
        moved["metadata"]["event_index"] = position
        taken.append(moved)
        renumbered[old] = position
    return taken, renumbered


def _sent_them_to(segment: Dict[str, Any], when: Optional[float],
                  episodes: Sequence[Episode]) -> bool:
    """Whether this conversation called the ambulance that one of these catastrophes answered."""
    if when is None or not _sends_them_in(segment):
        return False
    return any(0 <= when - episode.days <= A_DISPATCH_IS_ANSWERED_WITHIN for episode in episodes)


def _speaks_of(segment: Dict[str, Any], episodes: Sequence[Episode]) -> bool:
    """Whether a conversation that cites nothing is nonetheless about one of these catastrophes."""
    asked = _words_of(str(segment.get("specific_condition_name") or ""))
    if not asked or segment.get("linked_emr_event_indices"):
        return False
    return any(len(asked & _words_of(name)) >= min(THE_SAME_ILLNESS_SHARES, len(asked))
               for episode in episodes for name in episode.condition.split(" | "))


def _words_of(text: str) -> set:
    """What an illness's name is recognisable by: the stems of the words that say which illness.

    Stems rather than whole words, because one record codes an anaphylaxis and the next codes an
    anaphylactic shock, and a conversation about the first is a conversation about the second.
    """
    return {word[:A_STEM_IS] for word in re.findall(r"[a-z]{4,}", text.lower())
            if word not in TOO_COMMON}


def _conversations_moved(seed: Dict[str, Any], renumbered: Dict[int, int],
                         episodes: Sequence[Episode] = ()) -> List[Dict[str, Any]]:
    """Take out the conversations that are only about the visits that are leaving.

    A conversation about a visit that is leaving and a visit that is staying is about the patient who
    is staying, so it stays, and only its link to the departed visit goes.

    Args:
        seed: The old patient's conversations, corrected in place.
        renumbered: What each moved visit's index has become.

    Returns:
        The conversations that moved, with their links renumbered.
    """
    moved = []
    for old in renumbered:
        for session, segment in moved_segments(seed, old):
            linked = set(segment.get("linked_emr_event_indices") or [])
            if linked - set(renumbered):
                segment["linked_emr_event_indices"] = sorted(linked - set(renumbered))
                continue
            if segment in session["segments"]:
                session["segments"] = [other for other in session["segments"] if other is not segment]
            segment["linked_emr_event_indices"] = sorted(renumbered[index] for index in linked)
            segment[CAME_FROM] = session.get("date_offset")
            moved.append(segment)
    # A conversation that called an ambulance and the admission a fortnight later are one event
    # told twice, so the conversation travels with the admission. Leaving it behind leaves a record
    # calling an ambulance for a visit it no longer has.
    for session in list(seed.get("sessions") or []):
        when = parse_date_offset_days_ago(str(session.get("date_offset") or ""))
        for segment in list(session.get("segments") or []):
            if not (_speaks_of(segment, episodes) or _sent_them_to(segment, when, episodes)):
                continue
            segment["linked_emr_event_indices"] = sorted(
                renumbered[index] for index in (segment.get("linked_emr_event_indices") or [])
                if index in renumbered)
            session["segments"] = [other for other in session["segments"] if other is not segment]
            segment[CAME_FROM] = session.get("date_offset")
            moved.append(segment)
    for segment in moved:
        # The sessions it referred back to belong to a record it has left.
        segment["linked_past_session_ids"] = []
    return moved


def _sessions_for(moved: Sequence[Dict[str, Any]], patient: Dict[str, Any],
                  profile: Dict[str, Any], visits: Dict[int, float]) -> List[Dict[str, Any]]:
    """One session per date the moved conversations came from, the latest of them current.

    Args:
        moved: The conversations moving, each remembering the date it came from.
        patient: The new patient, whose way of talking sets how long a session runs.
        profile: Their chat style.
        visits: How many days ago each of their visits was, by visit number.

    Returns:
        The sessions, oldest first.
    """
    by_date: Dict[str, List[Dict[str, Any]]] = {}
    for segment in moved:
        by_date.setdefault(str(segment.pop(CAME_FROM, "") or "-1 month"), []).append(segment)
    dated = sorted(((_answered_by(when, segments, visits), segments)
                    for when, segments in by_date.items()),
                   key=lambda item: -_days_ago(item[0]))
    sessions = []
    for position, (when, segments) in enumerate(dated, start=1):
        for segment in segments:
            _stops_citing_what_has_not_happened(segment, _days_ago(when), visits)
        session = session_for(segments, when, (patient, profile))
        session["session_id"] = A_SESSION.format(position=position)
        _put_on_the_clock(session, patient["mrn_no"])
        sessions.append(session)
    if sessions:
        sessions[-1]["is_current"] = True
    return sessions


def _put_on_the_clock(session: Dict[str, Any], mrn: str) -> None:
    """Give every segment in a session the weekday and hour its new session puts it at.

    A conversation carries the clock of the session it was in. Moved into another patient's record,
    on another date, that clock describes a moment that no longer exists.
    """
    from sampling.segment_clock import clock_record, segment_end_points

    points = segment_end_points(mrn, session)
    for position, (segment, point) in enumerate(zip(session.get("segments") or [], points), start=1):
        segment["when"] = clock_record(point, position)


def _stops_citing_what_has_not_happened(segment: Dict[str, Any], asked: float,
                                        visits: Dict[int, float]) -> None:
    """Take out a conversation's citations of visits that had not happened when it took place.

    A conversation that calls an ambulance happens before the admission, so it cannot cite it. In
    the old record it cited a visit that stayed behind; here it cites what it can see.
    """
    segment["linked_emr_event_indices"] = sorted(
        index for index in segment.get("linked_emr_event_indices") or []
        if visits.get(index, 0.0) >= asked)


def _answered_by(when: str, segments: Sequence[Dict[str, Any]], visits: Dict[int, float]) -> str:
    """When a conversation happened, moved if the admission that answers it is now out of reach.

    A conversation that calls an ambulance is answered by the admission a fortnight later. In the
    old record another visit answered it and that visit stayed behind, so here it is put back where
    the admission it moved with can answer it.

    Args:
        when: The date it had in the old record.
        segments: The conversations it holds.
        visits: How many days ago each visit moving to this patient was, by visit number.

    Returns:
        The date offset, written as the corpus writes them.
    """
    asked, days = _days_ago(when), list(visits.values())
    if not days or not any(_sends_them_in(segment) for segment in segments):
        return when
    if any(0 <= asked - visit <= A_DISPATCH_IS_ANSWERED_WITHIN for visit in days):
        return when
    answering = [visit for visit in days if visit <= asked] or days
    return f"-{max(answering) + A_DAY_BEFORE_THE_ADMISSION:g} days"


def _a_conversation_of_their_own(patient: Dict[str, Any], moved: Sequence[Dict[str, Any]],
                                 seed: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The one conversation a new patient has when none came across with their admission.

    Every other patient in the corpus is being talked to, and a record with nobody talking to it is
    a shape nothing else in the corpus has. The conversation is built the way the corpus builds the
    one for any patient whose whole record is a single admission.

    Args:
        patient: The new patient.
        moved: Their visits, the first of which is asked about.
        seed: The old patient's conversations, read for the category and the way they speak.

    Returns:
        The session, or none where there is no admission to ask about.
    """
    from sampling.settle_dispersed_patients import session_about_the_admission

    if not moved:
        return []
    session = session_about_the_admission(patient, moved[0], _the_category_of(seed),
                                          seed.get("linguistic_profile") or {})
    _put_on_the_clock(session, patient["mrn_no"])
    return [session]


def _the_category_of(seed: Dict[str, Any]) -> str:
    """The clinical category the old record files most of its conversations under."""
    filed = Counter(str(segment.get("category") or "") for session in seed.get("sessions") or []
                    for segment in session.get("segments") or [] if segment.get("category"))
    return filed.most_common(1)[0][0] if filed else A_CATEGORY_FOR_AN_ADMISSION


def _days_ago(offset: str) -> float:
    """How long ago an offset is, for putting sessions in order."""
    return parse_date_offset_days_ago(str(offset)) or 0.0


@dataclass
class Corpus:
    """One cohort's three files, corrected together."""

    patients: List[Dict[str, Any]]
    emr: Dict[str, Any]
    seeds: Dict[str, Any]

    def names_taken(self) -> set:
        """Every name the cohort already uses, so a new person does not take one."""
        return {str(patient.get("name") or "") for patient in self.patients}


def a_person_for(source: Dict[str, Any], episodes: Sequence[Episode], mrn: str,
                 known: WhoTheCorpusKnows, taken: Iterable[str]) -> Optional[Recipient]:
    """Somebody for one or two catastrophes to have happened to, or `None` where nobody fits.

    Args:
        source: The patient the illness is leaving, whose country, people and means are kept.
        episodes: The catastrophes moving to them.
        mrn: Their record number, which is also what every draw here is seeded from.
        known: What the corpus shows about the ages each illness occurs at and the work people do.
        taken: The names the cohort already uses.

    Returns:
        The new patient, or `None` where the corpus knows no names for their people.
    """
    draw = random.Random(mrn)
    nationality, sex = str(source.get("nationality") or ""), str(source.get("sex") or "F")
    sociocultural = source.get("sociocultural") or {}
    ethnicity = str(sociocultural.get("ethnicity") or "")
    name = a_name_among(places_the_person(str(source.get("name") or "")),
                        (ethnicity, nationality, sex), known, draw, taken)
    if name is None:
        return None
    weighed = next((episode.weight_kg for episode in episodes if episode.weight_kg), None)
    age = an_age_the_illness_occurs_at(episodes, int(source.get("age") or 30), known, draw, weighed)
    return Recipient(mrn, name, age, sex,
                     work_in((nationality, age), known, draw, str(source.get("occupation") or "")),
                     ethnicity,
                     str(sociocultural.get("household_structure") or ""))


def _the_new_patient(recipient: Recipient, source: Dict[str, Any],
                     moved: Sequence[Dict[str, Any]], episodes: Sequence[Episode],
                     known: WhoTheCorpusKnows) -> Dict[str, Any]:
    """The new patient's biodata: the old patient's circumstances, their own person and history."""
    patient = biodata(recipient, source)
    # Ethnicity is kept, so the languages of the house are kept with it.
    patient["language"] = source.get("language")
    patient["medical_conditions"] = background_from(moved, episodes, source, known)
    patient["expected_num_encounters"] = len(moved)
    patient["pregnancy_status"] = (source.get("pregnancy_status") if recipient.sex == "F"
                                   else PREGNANCY_DOES_NOT_ARISE)
    patient["sociocultural"] = {**(source.get("sociocultural") or {}),
                                "household_structure": recipient.household}
    patient.update(_the_body_the_visit_weighed(moved, source))
    patient.update(_who_holds_the_consultation(recipient, source))
    return patient


def _the_body_the_visit_weighed(moved: Sequence[Dict[str, Any]],
                                source: Dict[str, Any]) -> Dict[str, Any]:
    """The weight and height the moved visit recorded, which is the body the illness happened to.

    A new patient's age is the age the illness occurs at, so an admission that moves from an adult
    to a child has to take the child's body with it. The visit itself weighed somebody, and that
    somebody is the new patient.

    Args:
        moved: The visits moving, read for their vitals.
        source: The patient the illness is leaving, used where no visit weighed anybody.

    Returns:
        The weight and height fields.
    """
    for encounter in moved:
        vitals = encounter.get("vitals") or {}
        if vitals.get("weight_kg"):
            return {"weight_kg": vitals.get("weight_kg"),
                    "height_cm": vitals.get("height_cm") or source.get("height_cm")}
    return {"weight_kg": source.get("weight_kg"), "height_cm": source.get("height_cm")}


def _who_holds_the_consultation(recipient: Recipient, source: Dict[str, Any]) -> Dict[str, Any]:
    """Who speaks for this patient.

    Whoever spoke in the old record speaks here too, because the conversations moving across were
    written in that voice -- unless the new patient's age forbids it, and a child too young to hold
    their own consultation has a parent hold it instead.

    Args:
        recipient: The new patient.
        source: The patient the illness is leaving, whose voice the moved conversations use.

    Returns:
        The consultation fields.
    """
    if recipient.age < A_CHILD_DOES_NOT_CONSULT_UNDER:
        return {"consultation_type": A_PARENT_SPEAKING,
                "proxy_details": A_PARENT_SPEAKING_OF.format(
                    age=recipient.age, child=A_CHILD_IS.get(recipient.sex, "child"))}
    inherited = str(source.get("consultation_type") or SPEAKING_FOR_THEMSELVES)
    if inherited == A_PARENT_SPEAKING and recipient.age >= A_PARENT_STOPS_CONSULTING_AT:
        return {"consultation_type": SPEAKING_FOR_THEMSELVES, "proxy_details": None}
    return {"consultation_type": inherited, "proxy_details": source.get("proxy_details")}


def _timeline_handed_over(source: Dict[str, Any], patient: Dict[str, Any],
                          renumbered: Dict[int, int]) -> None:
    """Give the new patient the planned visits that moved, and take them off the old plan."""
    planned = source.get("expected_event_timeline") or []
    patient["expected_event_timeline"] = [{**json.loads(json.dumps(item)),
                                           "event_index": renumbered[item.get("event_index")]}
                                          for item in planned if item.get("event_index") in renumbered]
    source["expected_event_timeline"] = [item for item in planned
                                         if item.get("event_index") not in renumbered]
    source["expected_num_encounters"] = max(0, int(source.get("expected_num_encounters") or 0)
                                            - len(renumbered))


def given_away(source: Dict[str, Any], episodes: Sequence[Episode], recipient: Recipient,
               corpus: Corpus, known: WhoTheCorpusKnows) -> int:
    """Move one group of catastrophes onto a patient created for them.

    Args:
        source: The patient the illness is leaving.
        episodes: The catastrophes moving.
        recipient: Who they are moving to.
        corpus: The cohort, corrected in place.

    Returns:
        How many visits moved.
    """
    mrn = source["mrn_no"]
    moved, renumbered = _moved_encounters(corpus.emr.get(mrn) or [], episodes, recipient.mrn)
    if not moved:
        return 0
    seed = corpus.seeds.get(mrn) or {}
    conversations = _conversations_moved(seed, renumbered, episodes)
    patient = _the_new_patient(recipient, source, moved, episodes, known)
    _timeline_handed_over(source, patient, renumbered)
    named = how_they_are_named(source, recipient)
    for item in moved + conversations:
        _rewritten_in_place(item, named)
    corpus.patients.append(patient)
    corpus.emr[recipient.mrn] = moved
    corpus.emr[mrn] = [item for item in corpus.emr[mrn]
                       if (item.get("metadata") or {}).get("event_index") not in renumbered]
    when_each_visit_was = {position: episode.days for episode, position
                           in zip(sorted(episodes, key=lambda item: -item.days), renumbered.values())}
    sessions = (_sessions_for(conversations, patient, seed.get("linguistic_profile") or {},
                              when_each_visit_was)
                or _a_conversation_of_their_own(patient, moved, seed))
    corpus.seeds[recipient.mrn] = {"assistant_identity": seed.get("assistant_identity"),
                                   "linguistic_profile": seed.get("linguistic_profile"),
                                   "sessions": sessions}
    _tidy_the_old_record(seed, source, seed.get("linguistic_profile") or {})
    return len(moved)


def _renumbered(segments: Sequence[Dict[str, Any]]) -> None:
    """Count each remaining segment's position from the start of the session it is now in."""
    for position, segment in enumerate(segments, start=1):
        when = segment.get("when")
        if isinstance(when, dict):
            when["segment_position"] = position


def _tidy_the_old_record(seed: Dict[str, Any], patient: Dict[str, Any],
                         profile: Dict[str, Any]) -> None:
    """Drop the sessions a move emptied, renegotiate the ones it shortened, and leave one current.

    Args:
        seed: The old patient's conversations, corrected in place.
        patient: The old patient, whose way of talking sets how long a session runs.
        profile: Their chat style.
    """
    from sampling.move_the_unrelated_chats_out import the_last_session_is_current

    sessions = [session for session in seed.get("sessions") or [] if session.get("segments")]
    if not sessions:
        return
    seed["sessions"] = sessions
    for session in sessions:
        _renumbered(session.get("segments") or [])
        rescale_session(session, normalised(raw_multiplier(patient, profile), 1.0), profile, Counter())
        _put_on_the_clock(session, str(patient.get("mrn_no") or ""))
    remaining = {session.get("session_id") for session in sessions}
    for session in sessions:
        for segment in session.get("segments") or []:
            segment["linked_past_session_ids"] = [item for item in
                                                  segment.get("linked_past_session_ids") or []
                                                  if item in remaining]
    if not any(session.get("is_current") for session in sessions):
        the_last_session_is_current(seed)


def the_next_record_number(patients: Sequence[Dict[str, Any]]) -> Tuple[str, int]:
    """How this cohort writes a record number, and the first one nobody in it holds.

    Args:
        patients: The cohort's patients.

    Returns:
        (the prefix the cohort uses, the first free number).
    """
    written = [A_RECORD_NUMBER.match(str(patient.get("mrn_no") or "")) for patient in patients]
    found = [match for match in written if match]
    prefix = Counter(match.group(1) for match in found).most_common(1)
    return (prefix[0][0] if prefix else "PT"), max((int(m.group(2)) for m in found), default=0) + 1


def shared_out_across(corpus: Corpus, known: WhoTheCorpusKnows,
                      taken: Optional[set] = None) -> Counter:
    """Give every patient's surplus catastrophes to people created for them, in place.

    Args:
        corpus: The cohort, corrected in place.
        known: What the whole corpus shows about ages, work and the names each country uses.
        taken: Names and record numbers already in use across both cohorts, so a new person in one
            cohort cannot be given a name or a number somebody in the other already has.

    Returns:
        Counter of patients thinned, visits moved and people created.
    """
    taken = corpus.names_taken() if taken is None else taken
    prefix, number = the_next_record_number(corpus.patients)
    tally: Counter = Counter()
    for source in list(corpus.patients):
        episodes = catastrophes_of(corpus.emr.get(source["mrn_no"]) or [])
        if not is_clustered(source, episodes):
            continue
        anchored = dispatched_to(corpus.seeds.get(source["mrn_no"]) or {}, episodes)
        kept = kept_by(source, episodes, anchored)
        surplus = [episode for episode in episodes if episode not in kept]
        if not surplus:
            continue
        for group in shared_out(surplus):
            recipient = a_person_for(source, group, MRN.format(prefix=prefix, number=number), known, taken)
            if recipient is None:
                tally["catastrophes left where they were"] += len(group)
                continue
            if given_away(source, group, recipient, corpus, known):
                taken.add(recipient.name)
                number += 1
                tally["people created"] += 1
                tally["catastrophes moved"] += len(group)
        tally["patients thinned"] += 1
    return tally


def loaded(cohort: str) -> Corpus:
    """One cohort's patients, visits and conversations.

    Args:
        cohort: Which cohort to read, as `COHORTS` names it.

    Returns:
        The cohort's three files, ready to correct together.
    """
    patients_file, emr_file, seeds_file = COHORTS[cohort]
    return Corpus(json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")),
                  json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")),
                  json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8")))


def saved(cohort: str, corpus: Corpus) -> None:
    """Write one cohort's three files back.

    Args:
        cohort: Which cohort was corrected, as `COHORTS` names it.
        corpus: The corrected files.
    """
    patients_file, emr_file, seeds_file = COHORTS[cohort]
    write(DATA_DIR / patients_file, corpus.patients)
    write(DATA_DIR / emr_file, corpus.emr)
    write(DATA_DIR / seeds_file, corpus.seeds)


def main() -> None:
    """Give every surplus catastrophe the patient it should have happened to."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    both_cohorts = {cohort: loaded(cohort) for cohort in sorted(COHORTS)}
    # A country's names, the work its people do and the ages an illness occurs at are facts about
    # the corpus, not about one half of it: a cohort on its own knows two Guinean names.
    everyone = [patient for corpus in both_cohorts.values() for patient in corpus.patients]
    visits = {mrn: events
              for corpus in both_cohorts.values() for mrn, events in corpus.emr.items()}
    known = what_the_corpus_knows(everyone, visits)
    taken = {str(patient.get("name") or "") for patient in everyone}
    report = {}
    for cohort, corpus in both_cohorts.items():
        report[cohort] = dict(shared_out_across(corpus, known, taken))
        if not arguments.dry_run:
            saved(cohort, corpus)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
