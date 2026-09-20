"""
Finds and repairs encounters whose prose describes somebody other than the patient who
owns the record.

Earlier passes renamed patients (for nationality fit) and rebuilt biodata without
rewriting the notes those patients already had, so a Rwandan woman's chart can still
open "Fatima Idris, 60-year-old Sudanese woman, presents with ...". The clinical content
of such a note is sound; only the identity references in it are stale. This module
repairs those references in place -- the name the note narrates, the age it states, and
the nationality it attributes -- and leaves the medicine untouched.

A capitalized token counts as a person reference only where a note would actually name
someone: a known patient name standing before a verb, before a known surname, or right
after a proxy verb. That keeps `Alpha-Fetoprotein` and `Grace period` out of the rename
while catching `Abena presents with ...` and `brought Fatima in`.
"""

import re
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Iterable, Iterator, List, Sequence, Set, Tuple

from jobs.common.date_offsets import parse_date_offset_days_ago

DAYS_PER_YEAR = 365.25
STATED_AGE_TOLERANCE_YEARS = 1.5

_HYPHENS = r"\-‐‑‒–—"
_NAME = r"[A-Z][a-zà-ÿ]+(?:[%s][A-Z][a-zà-ÿ]+)*" % _HYPHENS
_PROXY_VERBS = r"(?:brought|accompanied|assists?|assisted|reminds?|witnessed|found)"
_STATED_AGE = re.compile(r"(\d{1,3})\s*[%s]?\s*(?:year|yr)s?\s*[%s]?\s*old" % (_HYPHENS, _HYPHENS))

# Where a note names a person: as the subject of a clause, before a surname, or as the
# object of a proxy's verb. Each alternative captures the name in group "name".
_POSSESSIVE = r"['\u2019]s\b"
_PERSON_REFERENCE_PATTERNS = (
    re.compile(r"(?<![%s\w])(?P<name>%s)(?=\s+[a-z])" % (_HYPHENS, _NAME)),
    re.compile(r"(?<![%s\w])(?P<name>%s)(?=%s)" % (_HYPHENS, _NAME, _POSSESSIVE)),
    re.compile(r"(?<![%s\w])(?P<name>%s)(?=,\s+[a-z])" % (_HYPHENS, _NAME)),
    re.compile(r"(?<![%s\w])(?P<name>%s)(?=\s+%s\s*[,.(]|\s+%s\s+[a-z])" % (_HYPHENS, _NAME, _NAME, _NAME)),
    re.compile(r"%s\s+(?P<name>%s)(?![%s\w])" % (_PROXY_VERBS, _NAME, _HYPHENS)),
)
_ORDINARY_WORD = re.compile(r"\b[a-z]{3,}\b")


@dataclass(frozen=True)
class Identity:
    """Who a record belongs to, as a note would refer to them."""

    first_name: str
    surname: str
    sex: str
    nationality: str
    age: float

    @property
    def full_name(self) -> str:
        return f"{self.first_name} {self.surname}".strip()

    def age_on(self, days_ago: float) -> float:
        """The patient's age at an encounter that happened `days_ago` days before today."""
        return max(0.0, self.age - days_ago / DAYS_PER_YEAR)


def identity_of(patient: Dict[str, Any]) -> Identity:
    """The identity a patient's notes should describe.

    Args:
        patient: One `PatientBiodata` record.

    Returns:
        The patient's identity.
    """
    first, *rest = patient["name"].split()
    return Identity(first_name=first, surname=" ".join(rest), sex=patient["sex"],
                    nationality=patient["nationality"], age=float(patient["age"]))


class NameVocabulary:
    """Every name the cohorts use, minus the ones a note means as something other than a person.

    This corpus names patients `Fall`, `Faith` and `Zulu`, and its notes use all three as
    ordinary words -- a fall risk, a patient's faith, a language an information leaflet is
    printed in. A name is excluded when the corpus itself shows that other use: the notes
    write it in lower case, or a patient's ethnicity or language is that word.
    """

    def __init__(self, patients: Iterable[Dict[str, Any]], ordinary_words: FrozenSet[str]):
        def usable(names: Iterable[str]) -> Set[str]:
            return {name for name in names if name.lower() not in ordinary_words}

        self._names: Set[str] = usable(token for patient in patients for token in patient["name"].split())
        self._given_names: Set[str] = usable(patient["name"].split()[0] for patient in patients)

    def __contains__(self, token: str) -> bool:
        return token in self._names

    def is_given_name(self, token: str) -> bool:
        """Whether the corpus uses a name as somebody's first name, not only as a surname."""
        return token in self._given_names

    def with_clinicians(self, events: Sequence[Dict[str, Any]]) -> "AuthoredNames":
        """The vocabulary paired with the clinicians who authored a particular timeline."""
        clinicians = {str(((event.get("note") or {}).get("author_role") or {}).get("name", "")).strip()
                      for event in events}
        return AuthoredNames(self, frozenset(name for name in clinicians if name))


_CLINICIAN_MASK = "\x01"


@dataclass(frozen=True)
class AuthoredNames:
    """The name vocabulary plus the clinicians who may legitimately appear in one patient's notes."""

    vocabulary: NameVocabulary
    clinicians: FrozenSet[str]

    def foreign_to(self, identity: Identity, token: str) -> bool:
        """Whether a name belongs to somebody other than the patient who owns the record.

        A double-barrelled given name counts when its first half is a given name the corpus
        uses, so `Jean-Claude` is recognised on a corpus that only ever wrote `Jean-Pierre`.
        The first half has to be a given name rather than any name, or the `Kato-Katz` stool
        test would be read as a patient called Kato.
        """
        own = set(identity.full_name.split()) | set(re.split(f"[{_HYPHENS}]", identity.first_name))
        parts = re.split(f"[{_HYPHENS}]", token)
        known = token in self.vocabulary or (len(parts) > 1 and self.vocabulary.is_given_name(parts[0]))
        return known and token not in own and not any(part in own for part in parts)

    def masked(self, text: str) -> Tuple[str, Dict[str, str]]:
        """The passage with its clinicians' names hidden, and what to put back afterwards.

        A clinician is drawn from the same name pool as the patients, so `Dr. Sipho Mkhize`
        in a chart would otherwise make every bare `Sipho` in it look legitimate. Hiding the
        clinician where they are actually named leaves the bare name to be judged on its own,
        and keeps a rename from reaching into the clinician's own name.

        Args:
            text: A note field or encounter summary.

        Returns:
            (the masked passage, the mask tokens mapped back to what they hide).
        """
        mentions = sorted({mention
                           for clinician in self.clinicians
                           for mention in (clinician, clinician.replace("Dr.", "").strip())
                           if mention}, key=len, reverse=True)
        restore: Dict[str, str] = {}
        for position, mention in enumerate(mentions):
            if mention in text:
                token = f"{_CLINICIAN_MASK}{position}{_CLINICIAN_MASK}"
                restore[token] = mention
                text = text.replace(mention, token)
        return text, restore


def note_texts(event: Dict[str, Any]) -> Iterator[Tuple[str, str]]:
    """The free-text fields of an encounter note, whatever note type it uses.

    Args:
        event: One EMR event.

    Yields:
        (field name, text) for every non-empty prose field.
    """
    body = (event.get("note") or {}).get("note")
    if isinstance(body, dict):
        for field, text in body.items():
            if isinstance(text, str) and text:
                yield field, text


_ADJACENT_NAMES = re.compile(r"(?<![%s\w])(%s)\s+(%s)(?![%s\w])" % (_HYPHENS, _NAME, _NAME, _HYPHENS))


def drifted_names(text: str, identity: Identity, authored: AuthoredNames) -> Set[str]:
    """The names in one passage that refer to somebody other than the patient.

    A full name is returned whole, so that renaming `Thabo Mokoena` does not leave the
    stranger's given name attached to the patient's own.

    Args:
        text: A note field or encounter summary.
        identity: Who the record belongs to.
        authored: The cohort's name vocabulary and this timeline's clinicians.

    Returns:
        The foreign names found in person-reference position.
    """
    masked, _ = authored.masked(text)
    single = {match.group("name")
              for pattern in _PERSON_REFERENCE_PATTERNS
              for match in pattern.finditer(masked)
              if authored.foreign_to(identity, match.group("name"))}
    spans = {match.group(0) for match in _ADJACENT_NAMES.finditer(masked) if set(match.groups()) & single}
    return single | spans


def _renamed(text: str, wrong: str, identity: Identity) -> str:
    """Replace every occurrence of one wrong name with the patient's own.

    A full name gives way to the patient's full name and a bare one to their given name,
    whichever class the stranger's name belongs to elsewhere in the corpus: a note that
    writes one name where the patient is the subject is using it as a given name.
    """
    replacement = identity.full_name if " " in wrong else identity.first_name
    pattern = r"(?<![%s\w])%s(?![%s\w])" % (_HYPHENS, re.escape(wrong).replace(r"\ ", r"\s+"), _HYPHENS)
    return re.sub(pattern, replacement, text)


def _corrected_age(text: str, age_at_visit: float) -> str:
    """Bring every stated age in a passage into line with the patient's age at the visit."""
    stated = f"{round(age_at_visit)}"

    def replace(match: re.Match) -> str:
        if abs(int(match.group(1)) - age_at_visit) <= STATED_AGE_TOLERANCE_YEARS:
            return match.group(0)
        return match.group(0).replace(match.group(1), stated, 1)

    return _STATED_AGE.sub(replace, text)


def repaired_text(text: str, identity: Identity, authored: AuthoredNames, age_at_visit: float,
                  names: "CohortNames") -> str:
    """One passage with its identity references brought back to the patient who owns it.

    Args:
        text: A note field or encounter summary.
        identity: Who the record belongs to.
        authored: The cohort's name vocabulary and this timeline's clinicians.
        age_at_visit: The patient's age on the encounter date.
        names: The cohort's name and nationality vocabularies.

    Returns:
        The passage with foreign names, stated ages and nationalities corrected.
    """
    masked, restore = authored.masked(text)
    for wrong in sorted(drifted_names(text, identity, authored), key=len, reverse=True):
        masked = _renamed(masked, wrong, identity)
    masked = _corrected_age(masked, age_at_visit)
    for nationality in names.nationalities - {identity.nationality}:
        masked = re.sub(r"\b%s\b" % re.escape(nationality), identity.nationality, masked)
    for token, mention in restore.items():
        masked = masked.replace(token, mention)
    return masked


def _ordinary_words(patients: Sequence[Dict[str, Any]], notes: Iterable[str]) -> FrozenSet[str]:
    """Name-shaped words the corpus uses for something other than a person."""
    name_tokens = {token.lower() for patient in patients for token in patient["name"].split()}
    written_lowercase = {word for text in notes for word in _ORDINARY_WORD.findall(text)} & name_tokens
    peoples = {word.lower()
               for patient in patients
               for field in ((patient.get("sociocultural") or {}).get("ethnicity"), patient.get("language"))
               for word in str(field or "").replace("/", " ").split()}
    return frozenset(written_lowercase | (peoples & name_tokens))


@dataclass(frozen=True)
class CohortNames:
    """The name and nationality vocabularies the whole corpus draws on."""

    vocabulary: NameVocabulary
    nationalities: FrozenSet[str]

    @classmethod
    def of(cls, patients: Iterable[Dict[str, Any]], notes: Iterable[str] = ()) -> "CohortNames":
        """Build the vocabularies from every patient in the corpus.

        Args:
            patients: Every patient record in both cohorts.
            notes: Every note passage in both cohorts, which shows which names double as
                ordinary words.

        Returns:
            The cohort's vocabularies.
        """
        patients = list(patients)
        ordinary = _ordinary_words(patients, notes)
        return cls(vocabulary=NameVocabulary(patients, ordinary),
                   nationalities=frozenset(patient["nationality"] for patient in patients))


def repair_event(event: Dict[str, Any], identity: Identity, authored: AuthoredNames, names: CohortNames) -> int:
    """Correct the identity references in one encounter's note, in place.

    Args:
        event: The EMR event to repair.
        identity: Who the record belongs to.
        authored: The cohort's name vocabulary and this timeline's clinicians.
        names: The cohort's name and nationality vocabularies.

    Returns:
        How many note fields changed.
    """
    days_ago = parse_date_offset_days_ago(event["metadata"]["date_offset"]) or 0.0
    age_at_visit = identity.age_on(days_ago)
    body = event["note"]["note"]
    changed = 0
    for field, text in list(note_texts(event)):
        repaired = repaired_text(text, identity, authored, age_at_visit, names)
        if repaired != text:
            body[field] = repaired
            changed += 1
    return changed


def repair_plan_item(plan_item: Dict[str, Any], identity: Identity, authored: AuthoredNames,
                     names: CohortNames) -> bool:
    """Correct the identity references in one `EncounterPlanItem` summary, in place.

    Args:
        plan_item: An entry of the patient's `expected_event_timeline`.
        identity: Who the record belongs to.
        authored: The cohort's name vocabulary and this timeline's clinicians.
        names: The cohort's name and nationality vocabularies.

    Returns:
        `True` when the summary changed.
    """
    summary = plan_item.get("encounter_summary") or ""
    days_ago = parse_date_offset_days_ago(plan_item["planned_date_offset"]) or 0.0
    repaired = repaired_text(summary, identity, authored, identity.age_on(days_ago), names)
    if repaired == summary:
        return False
    plan_item["encounter_summary"] = repaired
    return True


def event_drift(event: Dict[str, Any], identity: Identity, authored: AuthoredNames) -> List[str]:
    """What is wrong with one encounter's identity references.

    Args:
        event: One EMR event.
        identity: Who the record belongs to.
        authored: The cohort's name vocabulary and this timeline's clinicians.

    Returns:
        One description per drifted name or contradicted age found.
    """
    days_ago = parse_date_offset_days_ago(event["metadata"]["date_offset"]) or 0.0
    age_at_visit = identity.age_on(days_ago)
    drift = []
    for _, text in note_texts(event):
        drift.extend(f"names {name}" for name in sorted(drifted_names(text, identity, authored)))
        drift.extend(f"states age {match.group(1)}" for match in _STATED_AGE.finditer(text)
                     if abs(int(match.group(1)) - age_at_visit) > STATED_AGE_TOLERANCE_YEARS)
    return drift
