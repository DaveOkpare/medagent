"""
Gives a repeated once-in-a-lifetime illness to a second patient, who has it once.

Some illnesses happen to a person once. Guillain-Barre syndrome is a single autoimmune attack on the
peripheral nerves, triggered by an infection and then over; it recurs in two to five people in a
hundred. Measles, mumps, rubella, chickenpox and hepatitis A leave immunity behind them. A spleen is
removed once. Meningococcal meningitis recurs only in somebody whose immune system cannot stop it --
a terminal complement deficiency, an absent spleen, a skull-base defect leaking cerebrospinal fluid.

Twenty-five patients in this corpus have Guillain-Barre and eight of them have it twice, which is
thirty-two per cent against a population two to five. Forty have meningococcal meningitis and six
have it twice. None of the Guillain-Barre records is coded as a recurrence or raises the chronic
inflammatory demyelinating polyneuropathy that recurrent demyelinating weakness actually is, and
five of the six meningitis records ask for the complement work-up in the plan and never report its
answer. The presentations are real and the corpus is here to cover them; it is the arithmetic of one
person taking the same once-only illness twice that is wrong.

So each patient keeps one -- the most recent, which the rest of their record was written towards,
unless their own record licenses a repeat, in which case the licensed one stays. Every other episode
moves to a patient created for it, through the same machinery the surplus catastrophes moved
through: the same country, town, people and means, their own name, age and work, the illness's own
age range, and every name and age the moved notes and conversations speak aloud made theirs.

Two episodes inside two months are one illness relapsing rather than two infections, so they count
as one and stay together.

Usage:
    python src/sampling/share_out_the_illnesses_that_strike_once.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.share_out_the_catastrophes import (
    COHORTS,
    MRN,
    Corpus,
    Episode,
    WhoTheCorpusKnows,
    a_person_for,
    dispatched_to,
    given_away,
    loaded,
    saved,
    the_next_record_number,
    what_the_corpus_knows,
)

# What an illness that strikes once is called, and what in a record licenses it striking twice.
# Nothing licenses a second Guillain-Barre: recurrent demyelinating weakness is a different disease,
# so a record showing one is a record that has already stopped calling it Guillain-Barre.
THE_ILLNESSES_THAT_STRIKE_ONCE: Dict[str, Tuple[re.Pattern, Optional[re.Pattern]]] = {
    "Guillain-Barre syndrome": (re.compile(r"guillain", re.I), None),
    "meningococcal meningitis": (
        re.compile(r"meningococcal mening|cerebrospinal mening", re.I),
        re.compile(r"splenectom|asplen|complement (?:pathway )?deficien|properdin|eculizumab|"
                   r"cerebrospinal fluid leak|skull[- ]base defect", re.I)),
    "measles": (re.compile(r"\bmeasles\b", re.I), re.compile(r"\bhiv\b|immunosuppress", re.I)),
    "mumps": (re.compile(r"\bmumps\b", re.I), None),
    "rubella": (re.compile(r"\brubella\b", re.I), None),
    "chickenpox": (re.compile(r"chickenpox|varicella(?! zoster)", re.I),
                   re.compile(r"\bhiv\b|immunosuppress", re.I)),
    "hepatitis A": (re.compile(r"hepatitis A\b", re.I), None),
    "mpox": (re.compile(r"\bmpox\b|monkeypox", re.I), re.compile(r"\bhiv\b|immunosuppress", re.I)),
    "splenectomy": (re.compile(r"splenectomy", re.I), None),
    "rabies": (re.compile(r"\brabies\b(?! (?:vaccin|immunoglobulin|prophylax))", re.I), None),
}
# A sentence that asks for the licence rather than reporting it. Every one of these records asks for
# the complement work-up in its plan -- "warrants evaluation for complement pathway deficiency,
# functional asplenia or sickle-cell disease" -- and none reports the answer, so reading the request
# as the finding would license every recurrence by the act of wondering about it.
NOT_YET_A_FINDING = re.compile(r"\b(?:evaluat\w*|screen\w*|work[- ]?up|consider\w*|exclude\w*|"
                               r"rule out|ruled out|warrant\w*|assess\w*|investigat\w*|such as|"
                               r"query|\?|if\b|should\b|arrange\w*|refer\w*|await\w*|pending)\b",
                               re.I)
# Two episodes this close are one illness relapsing, which is a treatment failure and not a second
# infection, so they count as one and the patient keeps both.
A_RELAPSE_IS_WITHIN_DAYS = 60.0
# How many of a once-only illness one life holds.
A_LIFE_HOLDS = 1


def _days_ago(encounter: Dict[str, Any]) -> Optional[float]:
    """When a visit happened, in days before today."""
    return parse_date_offset_days_ago(str((encounter.get("metadata") or {}).get("date_offset") or ""))


def _named(encounter: Dict[str, Any]) -> str:
    """Everything one visit was coded for, as one string."""
    return " | ".join(str(item.get("name") or "")
                      for item in (encounter.get("metadata") or {}).get("diagnoses") or [])


def _spoken(encounter: Dict[str, Any]) -> str:
    """Everything one visit says, coded or written, which is where a licence is recorded."""
    return _named(encounter) + " " + " ".join(
        str(written) for written in ((encounter.get("note") or {}).get("note") or {}).values()
        if isinstance(written, str))


def episodes_of(illness: re.Pattern, encounters: Sequence[Dict[str, Any]]) -> List[Episode]:
    """Every separate episode of one illness in a record, oldest first.

    Visits within two months of each other are one episode: the second is the first relapsing, and
    the relapse belongs to the patient the illness belongs to.

    Args:
        illness: How the coding names the illness.
        encounters: The patient's visits.

    Returns:
        One `Episode` per separate episode, oldest first.
    """
    found = []
    for encounter in encounters:
        days = _days_ago(encounter)
        if days is None or not illness.search(_named(encounter)):
            continue
        found.append(Episode(days, int((encounter.get("metadata") or {}).get("event_index") or 0),
                             _named(encounter), (encounter.get("vitals") or {}).get("weight_kg")))
    # Each visit is measured against the one before it, not against the episode it would join, so a
    # run of relapses a fortnight apart stays one illness however long the run is.
    separate: List[Episode] = []
    previous: Optional[float] = None
    for episode in sorted(found, key=lambda item: -item.days):
        if previous is None or previous - episode.days > A_RELAPSE_IS_WITHIN_DAYS:
            separate.append(episode)
        previous = episode.days
    return separate


def is_licensed(episode: Episode, licence: Optional[re.Pattern],
                encounters: Sequence[Dict[str, Any]]) -> bool:
    """Whether the record shows, by the time of this episode, what lets the illness strike twice.

    Args:
        episode: The episode.
        licence: What a record shows when a repeat is possible, or `None` where nothing is.
        encounters: The patient's visits.

    Returns:
        Whether a repeat is licensed here.
    """
    if licence is None:
        return False
    return any(days >= episode.days and _is_reported(_spoken(encounter), licence)
               for encounter in encounters if (days := _days_ago(encounter)) is not None)


def _is_reported(spoken: str, licence: re.Pattern) -> bool:
    """Whether a record states the licence as a finding rather than asking for it.

    Args:
        spoken: Everything one visit says.
        licence: What a record shows when a repeat is possible.

    Returns:
        Whether at least one sentence reports it.
    """
    for found in licence.finditer(spoken):
        opens = spoken.rfind(".", 0, found.start()) + 1
        closes = spoken.find(".", found.end())
        sentence = spoken[opens:closes if closes != -1 else len(spoken)]
        if not NOT_YET_A_FINDING.search(sentence):
            return True
    return False


def the_episodes_that_move(patient: Dict[str, Any], encounters: Sequence[Dict[str, Any]],
                           seed: Dict[str, Any]) -> List[Episode]:
    """Every episode of a once-only illness this record holds more than one of.

    Args:
        patient: The patient, unused for the choice but kept for the signature the sweep reads.
        encounters: Their visits.
        seed: Their conversations, read for an episode a chat sent them to, which stays.

    Returns:
        The episodes leaving the record, most recent first.
    """
    leaving: List[Episode] = []
    for illness, licence in THE_ILLNESSES_THAT_STRIKE_ONCE.values():
        episodes = episodes_of(illness, encounters)
        if len(episodes) <= A_LIFE_HOLDS:
            continue
        kept = _the_episode_that_stays(episodes, licence, encounters, seed)
        leaving.extend(episode for episode in episodes if episode is not kept)
    return sorted(leaving, key=lambda episode: -episode.days)


def _the_episode_that_stays(episodes: Sequence[Episode], licence: Optional[re.Pattern],
                            encounters: Sequence[Dict[str, Any]],
                            seed: Dict[str, Any]) -> Episode:
    """The one episode of a once-only illness the patient keeps.

    A conversation that sent the patient in speaks first, because the chat is theirs and the
    admission it dispatched them to cannot move without it. Then a licensed episode, because the
    record has said why this patient could have it twice. Otherwise the most recent, which the rest
    of the record was written towards.
    """
    anchored = dispatched_to(seed, episodes)
    if anchored:
        return anchored[0]
    licensed = [episode for episode in episodes if is_licensed(episode, licence, encounters)]
    return licensed[0] if licensed else min(episodes, key=lambda episode: episode.days)


def shared_out_across(corpus: Corpus, known: WhoTheCorpusKnows, taken: set) -> Counter:
    """Give every repeated once-only illness a patient of its own, in place.

    Args:
        corpus: The cohort, corrected in place.
        known: What the whole corpus shows about ages, work and the names each country uses.
        taken: Names already in use across both cohorts.

    Returns:
        Counter of patients thinned, episodes moved and people created.
    """
    prefix, number = the_next_record_number(corpus.patients)
    tally: Counter = Counter()
    for source in list(corpus.patients):
        mrn = source["mrn_no"]
        surplus = the_episodes_that_move(source, corpus.emr.get(mrn) or [],
                                         corpus.seeds.get(mrn) or {})
        if not surplus:
            continue
        # One episode per new patient: two once-only illnesses on one new record would put the
        # arithmetic back where it was found.
        for episode in surplus:
            recipient = a_person_for(source, [episode], MRN.format(prefix=prefix, number=number),
                                     known, taken)
            if recipient is None:
                tally["episodes left where they were"] += 1
                continue
            if given_away(source, [episode], recipient, corpus, known):
                taken.add(recipient.name)
                number += 1
                tally["people created"] += 1
                tally["episodes moved"] += 1
        tally["patients thinned"] += 1
    return tally


def main() -> None:
    """Give every repeated once-only illness the second patient it happened to."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    cohorts = {cohort: loaded(cohort) for cohort in sorted(COHORTS)}
    # A country's names, the work its people do and the ages an illness occurs at are facts about
    # the corpus, not about one half of it.
    everyone = [patient for corpus in cohorts.values() for patient in corpus.patients]
    visits = {mrn: events for corpus in cohorts.values() for mrn, events in corpus.emr.items()}
    known = what_the_corpus_knows(everyone, visits)
    taken = {str(patient.get("name") or "") for patient in everyone}
    report = {}
    for cohort, corpus in cohorts.items():
        report[cohort] = dict(shared_out_across(corpus, known, taken))
        if not arguments.dry_run:
            saved(cohort, corpus)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
