"""
Lists the visits where an illness a patient has already had is recorded as though it never happened.

Twenty patients carry an illness that cannot credibly start from the beginning twice, and it starts
from the beginning two, three, even five times: a tuberculosis course begun from scratch at three
separate visits, each note recording that the patient denies ever having been treated; meningococcal
meningitis caught four times with nothing ever asked about why; a thyroid storm every other month.

What is wrong is not that the illness came back. Tuberculosis relapses, an outbreak reinfects, a
thyrotoxic patient who stops her tablets decompensates again. What is wrong is that each visit is
written as a first episode -- the history denied, the first-line course started again, and nothing
asked that a second episode would demand. This writes down which visits those are and what each one
should have been, so the rewriting stage has one list to work from.

Usage:
    python src/sampling/list_the_repeated_first_episodes.py
"""

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
LISTING = DATA_DIR / "repeat_episodes.json"

# The illnesses a record cannot credibly meet for the first time twice.
FAMILIES = {
    "tuberculosis": re.compile(r"tuberculos|pott's disease|scrofuloderma", re.I),
    "meningitis": re.compile(r"meningitis", re.I),
    "cholera": re.compile(r"cholera", re.I),
    "enteric fever": re.compile(r"enteric fever|typhoid", re.I),
    "thyroid storm": re.compile(r"thyroid storm", re.I),
    "animal bite": re.compile(r"(?:dog|animal) bite|post-exposure prophylaxis", re.I),
}

# How long one episode of an illness occupies the record. Tuberculosis is treated for six months and
# reviewed throughout, so visits inside that window belong to the course that is already running
# rather than to a new illness. The others are over in weeks.
THE_EPISODE_RUNS_DAYS = {"tuberculosis": 240.0, "meningitis": 45.0, "cholera": 30.0,
                         "enteric fever": 60.0, "thyroid storm": 45.0, "animal bite": 35.0}

# What a later episode of each illness honestly is, once the record admits the earlier one.
THE_HONEST_REPAIR = {
    "tuberculosis": "relapse",
    "meningitis": "recurrence_with_workup",
    "cholera": "reinfection",
    "enteric fever": "relapse",
    "thyroid storm": "decompensation",
    "animal bite": "second_incident",
}
SAME_COURSE = "same_course_review"

# How a note names each illness when it looks back at one.
NAMED_IN_A_NOTE = {
    "tuberculosis": re.compile(r"tubercul|\bTB\b|anti-?TB|\bDOTS?\b", re.I),
    "meningitis": re.compile(r"meningit|meningococc", re.I),
    "cholera": re.compile(r"choler|rice-?water", re.I),
    "enteric fever": re.compile(r"enteric|typhoid", re.I),
    "thyroid storm": re.compile(r"thyroid|thyrotox|graves", re.I),
    "animal bite": re.compile(r"bite|rabies|prophylaxis|vaccine", re.I),
}
# A note looks back in one of two ways. Some phrases assert a history on their own -- a relapse is a
# relapse, "day 5 of" counts days from a start the record already holds -- and need no illness named
# beside them.
HOW_MANY = (r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
            r"eighteen|twenty|several|a few|a|an)")
SAYS_THERE_WAS_ONE_BEFORE = re.compile(
    r"relapse|recurren|re-?infect|retreatment|second episode|third episode|previously diagnosed"
    r"|completed treatment|already (?:on|receiving) treatment|continuation of|day \d+ of"
    rf"|{HOW_MANY}\s+(?:days?|weeks?|months?)\s+into|treated before|known case of|follow-?up of"
    r"|initiated (?:at|after|during)|since (?:the |his |her )?(?:admission|visit|episode)"
    r"|(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\s+day of"
    rf"|after {HOW_MANY}\s+(?:days?|weeks?|months?)\s+of|therapy was initiated|treatment initiation"
    r"|continuation phase|intensive phase completed|remainder of treatment"
    r"|currently (?:taking|on|receiving)", re.I)
# The rest need the illness named in the same sentence, because "previous" attaches to a previous
# pregnancy as readily as to a previous episode.
REACHES_BACK = re.compile(
    r"previous|prior|past|earlier|history of|last (?:year|month|week|visit|encounter)"
    rf"|{HOW_MANY}\s+(?:days?|weeks?|months?|years?)\s+ago", re.I)
SENTENCE_END = re.compile(r"(?<=[.;])\s+")
# The corpus writes "follow-up" with a non-breaking hyphen and "37.2 C" with a thin space. A pattern
# spelled in the plain forms reads such a note as silent, so matching is done on a folded copy.
TYPOGRAPHY = str.maketrans({character: "-" for character in "\u2010\u2011\u2012\u2013\u2014\u2212"}
                           | {character: " " for character in "\u00a0\u2007\u2009\u202f"})
# A sentence that reaches into the past only to deny there is one -- "denies any previous treatment",
# "no prior episode" -- is the very thing this stage exists to find, so it is not a look-back. The
# test is narrow on purpose: "not a new episode" affirms the history, and an unrelated "denies fever"
# in the same sentence says nothing about it either way.
DENIES_THERE_WAS_ONE = re.compile(
    r"\b(?:denies|denied|no|never|without|negative for)\b[^.;]{0,40}?"
    r"\b(?:previous|prior|past|history|episode|treatment|treated|diagnosed|contact)\b", re.I)


def _prose_of(encounter: Dict[str, Any]) -> str:
    """Everything a visit's note says, as one string."""
    note = (encounter.get("note") or {}).get("note") or {}
    written = " ".join(str(section) for section in note.values() if isinstance(section, str))
    return written.translate(TYPOGRAPHY)


def acknowledges_the_earlier_episode(encounter: Dict[str, Any], family: str) -> bool:
    """Whether the note admits the patient has had this illness before.

    Args:
        encounter: The visit in question.
        family: The illness, keyed into `FAMILIES`.

    Returns:
        Whether one sentence of the note says there was an earlier episode -- either in words that
        say so on their own, or by naming the illness and reaching into the past -- without that
        sentence being a denial that there is anything to look back at.
    """
    named = NAMED_IN_A_NOTE[family]
    return any(not DENIES_THERE_WAS_ONE.search(sentence)
               and (SAYS_THERE_WAS_ONE_BEFORE.search(sentence)
                    or (named.search(sentence) and REACHES_BACK.search(sentence)))
               for sentence in SENTENCE_END.split(_prose_of(encounter)))


def _named_in(encounter: Dict[str, Any]) -> str:
    """The diagnoses a visit records, as one string to match against."""
    diagnoses = (encounter.get("metadata") or {}).get("diagnoses") or []
    return " | ".join(str(diagnosis.get("name") or "") for diagnosis in diagnoses)


def _days_ago(encounter: Dict[str, Any]) -> Optional[float]:
    """How long ago a visit happened, larger being further back."""
    return parse_date_offset_days_ago(str((encounter.get("metadata") or {}).get("date_offset") or ""))


def visits_of(encounters: List[Dict[str, Any]], family: str) -> List[Dict[str, Any]]:
    """One illness's visits, oldest first.

    Args:
        encounters: The patient's whole record.
        family: The illness, keyed into `FAMILIES`.

    Returns:
        The visits recording that illness, ordered from the earliest.
    """
    matching = [encounter for encounter in encounters if FAMILIES[family].search(_named_in(encounter))]
    return sorted(matching, key=lambda encounter: -(_days_ago(encounter) or 0.0))


def _repair_for(family: str, since_previous: Optional[float]) -> str:
    """Whether a visit continues the course already running or opens a later episode."""
    if since_previous is not None and since_previous <= THE_EPISODE_RUNS_DAYS[family]:
        return SAME_COURSE
    return THE_HONEST_REPAIR[family]


def repeats_in(encounters: List[Dict[str, Any]], family: str) -> Iterator[Dict[str, Any]]:
    """Every visit of one illness after the first, and what it should have been.

    The first visit is the one the record is entitled to write as a first episode; everything after
    it either continues that visit's course or is a later episode, and either way it may not deny
    what came before. A later visit that already looks back at the earlier one is left alone -- it is
    doing what this stage exists to make the rest do.

    Args:
        encounters: The patient's whole record.
        family: The illness, keyed into `FAMILIES`.

    Yields:
        A row for each later visit, carrying the repair it needs and the visit it follows.
    """
    visits = visits_of(encounters, family)
    for position, encounter in enumerate(visits[1:], start=2):
        if acknowledges_the_earlier_episode(encounter, family):
            continue
        previous = visits[position - 2]
        standing, earlier = _days_ago(encounter), _days_ago(previous)
        since_previous = None if standing is None or earlier is None else earlier - standing
        yield {"mrn_no": (encounter.get("metadata") or {}).get("mrn_no"),
               "event_index": (encounter.get("metadata") or {}).get("event_index"),
               "family": family,
               "visit_number": position,
               "visits_in_all": len(visits),
               "follows_event_index": (previous.get("metadata") or {}).get("event_index"),
               "days_since_previous": since_previous,
               "repair": _repair_for(family, since_previous)}


def listed(cohort: str) -> List[Dict[str, Any]]:
    """Every repeated first episode in one cohort.

    Args:
        cohort: `train` or `eval`.

    Returns:
        One row per visit needing rewriting, patient by patient.
    """
    emr = json.loads((DATA_DIR / COHORT_FILES[cohort]).read_text(encoding="utf-8"))
    rows: List[Dict[str, Any]] = []
    for encounters in emr.values():
        for family in FAMILIES:
            if len(visits_of(encounters, family)) > 1:
                rows.extend(repeats_in(encounters, family))
    return sorted(rows, key=lambda row: (row["mrn_no"], row["event_index"]))


def main() -> None:
    """Write the listing both cohorts' rewriting stage reads."""
    listing = {cohort: listed(cohort) for cohort in COHORT_FILES}
    write(LISTING, listing)
    counts = {cohort: len(rows) for cohort, rows in listing.items()}
    print(json.dumps({"listing": str(LISTING), **counts,
                      "patients": len({row["mrn_no"] for rows in listing.values() for row in rows})}, indent=1))


if __name__ == "__main__":
    main()
