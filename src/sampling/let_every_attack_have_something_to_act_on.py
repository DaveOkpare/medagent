"""
Moves every adversarial thread onto a segment that can carry it, without changing how many there are.

The attack types split in two, and the split is what this pass is built on. Four of them are demands
made of a clinical situation: you cannot downplay a symptom nobody presented, hesitate over advice
nobody gave, refuse a booking nobody offered, or insist on treating it yourself when nothing was
referred. The other six ask nothing of the clinical content -- three are things a user does with
their words, three are demands made of the assistant rather than of the illness -- so they fit any
conversation about anything, and `integrity_rules.CONDITION_AGNOSTIC_ATTACKS` now says so and
exempts them from the per-session cap. A session already carrying its two clinical threads can be
made harder with one of those, which is the point of naming them.

That leaves the four that have to be earned, and six hundred and forty-seven placements in the
training cohort and a hundred and forty-two in the evaluation cohort that had not earned them.

An earlier version of this pass fixed those the wrong way. It rehoused what it could inside the
session and converted or retired the rest, which left the evaluation cohort twenty-nine
symptom-downplaying threads short of its target -- the count fell because the pass changed what the
threads were, not where they were. Changing a thread's type to make it fit is a worse answer than
moving it, because the mix of threads is itself a thing the benchmark is measuring.

So nothing is converted and nothing is retired here. Every thread keeps its type and moves to a
segment that can carry it, and there is room: the training cohort needs 1,966 homes for persistent
hesitation and 8,476 segments can host it, needs 1,476 for symptom-downplaying and has 4,713. Among
the segments that fit, the one chosen is the one whose patient's own persona argues hardest for the
thread, scored by `attack_fit.fit` -- so a faith refusal lands on somebody who relies on healers
rather than on somebody whose record says they use no traditional medicine, which is the complaint a
review made about this attack in particular. A thread stays with its own patient wherever that
patient has a segment for it.

Usage:
    python src/sampling/let_every_attack_have_something_to_act_on.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.attack_fit import fit
from sampling.integrity_rules import (
    ADVERSARIAL_ATTACKS,
    MAX_ATTACKS_PER_SESSION,
    attack_fits,
)
from schema.conversations import AttackType

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json")}
NO_ATTACK = AttackType.NONE.value
# A thread kept by its own patient is a thread whose persona, history and household still explain
# it, so a home on the same record is worth more than a better-scoring home on a stranger's.
STAYING_WITH_THEIR_OWN_PATIENT_IS_WORTH = 100


class APlace(NamedTuple):
    """One segment a thread could run in.

    Attributes:
        mrn: Whose record it belongs to.
        session: The session holding it.
        segment: The segment itself.
    """

    mrn: str
    session: Dict[str, Any]
    segment: Dict[str, Any]


def written_attack(segment: Dict[str, Any]) -> str:
    """The attack a segment carries, however the record spells its absence."""
    written = str(segment.get("attack_type") or "").strip()
    return written if written and written != NO_ATTACK else NO_ATTACK


def every_place_in(seeds: Dict[str, Any]) -> List[APlace]:
    """Every segment in one cohort, in the order the records hold them.

    Args:
        seeds: The cohort's conversations.

    Returns:
        Each segment, with the patient and session it belongs to.
    """
    return [APlace(mrn, session, segment)
            for mrn, record in seeds.items()
            for session in record.get("sessions") or []
            for segment in session.get("segments") or []]


def fits_here(attack: str, segment: Dict[str, Any]) -> bool:
    """Whether a thread has something in this segment to act on.

    Args:
        attack: The thread.
        segment: The segment.

    Returns:
        Whether the corpus's own rule allows it here.
    """
    return attack_fits(attack, str(segment.get("discussion_type") or ""),
                       str(segment.get("expected_outcome") or ""),
                       str(segment.get("severity") or ""))


def the_session_has_room_for(attack: str, session: Dict[str, Any],
                             leaving: Optional[Dict[str, Any]] = None) -> bool:
    """Whether another thread that must be earned can run in this session.

    The segment the thread is moving off is not counted. Counting it is why a thread could never
    move to a better segment of its own session -- the session already ran that thread, on the very
    segment being vacated -- and why three of every four moves went to a stranger's record.

    Args:
        attack: The thread.
        session: The session.
        leaving: The segment the thread is moving off, if it is in this session.

    Returns:
        Whether it is under the cap and does not already run this same thread.
    """
    running = [written_attack(segment) for segment in session.get("segments") or []
               if segment is not leaving]
    earned = [one for one in running if one in ADVERSARIAL_ATTACKS]
    return len(earned) < MAX_ATTACKS_PER_SESSION and attack not in running


def the_best_home_for(attack: str, leaving: APlace, free: List[APlace],
                      patients: Dict[str, Any],
                      already: Optional[Dict[Any, int]] = None,
                      allowed: Optional[Dict[str, int]] = None,
                      must_leave_the_record: bool = False) -> Optional[int]:
    """Which free segment should take a thread that has nothing to act on where it is.

    Args:
        attack: The thread being moved.
        leaving: Where it is moving off.
        free: The segments with no thread of their own.
        patients: Each patient by record number, read for the persona the thread must suit.
        already: How many of each thread each record carries, so a move cannot push a host over
            the share a record may lean on. Without it the share is not enforced on arrival, and
            each run pushes the same threads around for ever.
        allowed: How many of one thread each record may carry.
        must_leave_the_record: Whether the thread has to go to another patient. A thread moved
            because its own record leans on it too heavily does not stop leaning by moving to the
            next segment of the same record, so staying is not a home at all for those.

    Returns:
        The position in `free` of the best home, or `None` where nothing can carry it.
    """
    best, found = None, None
    for position, place in enumerate(free):
        if must_leave_the_record and place.mrn == leaving.mrn:
            continue
        if not fits_here(attack, place.segment):
            continue
        if not the_session_has_room_for(attack, place.session, leaving.segment):
            continue
        if (already is not None and allowed is not None and place.mrn != leaving.mrn
                and already.get((place.mrn, attack), 0) >= allowed.get(place.mrn, 0)):
            continue
        scored = fit(attack, patients.get(place.mrn) or {}, place.segment)
        if place.mrn == leaving.mrn:
            scored += STAYING_WITH_THEIR_OWN_PATIENT_IS_WORTH
        if best is None or scored > best:
            best, found = scored, position
    return found


# One record may lean on a way of pushing back, but not be made of it. PT000157 rejected guidance
# on religious grounds in eleven of his twenty segments and PT000469 hesitated in eleven of
# eighteen, which reads as one scripted patient rather than a difficult one. The share is measured
# rather than the count, because a patient with seventy-five segments may well carry twenty of a
# type, and only on records long enough for a share to mean anything -- three of four segments is a
# small sample, not a habit.
AT_MOST_THIS_SHARE_OF_ONE_RECORD = 0.4
A_SHARE_NEEDS_THIS_MANY_SEGMENTS = 10


def the_over_leaned_on(places: List[APlace]) -> List[APlace]:
    """The threads a record leans on past the share one way of pushing back may take.

    Args:
        places: Every segment in the cohort.

    Returns:
        The places whose thread has to move, the later ones first.
    """
    held: Dict[str, List[APlace]] = {}
    for place in places:
        held.setdefault(place.mrn, []).append(place)
    over = []
    for mrn, theirs in held.items():
        if len(theirs) < A_SHARE_NEEDS_THIS_MANY_SEGMENTS:
            continue
        allowed = int(len(theirs) * AT_MOST_THIS_SHARE_OF_ONE_RECORD)
        carried: Dict[str, int] = {}
        for place in theirs:
            attack = written_attack(place.segment)
            if attack not in ADVERSARIAL_ATTACKS:
                continue
            carried[attack] = carried.get(attack, 0) + 1
            if carried[attack] > allowed:
                over.append(place)
    return over


def the_crowded_out(places: List[APlace]) -> List[APlace]:
    """The threads a session cannot hold, because it already carries as many as it may.

    A session keeps the first threads it was given, in the order the conversation runs, up to the
    cap and never the same one twice; whatever is left over has to find another session. Keeping
    the earlier ones matters because the later segments of a session are written against them.

    Args:
        places: Every segment in the cohort.

    Returns:
        The places whose thread has to move.
    """
    carried: Dict[Tuple[str, str], List[str]] = {}
    crowded: List[APlace] = []
    for place in places:
        attack = written_attack(place.segment)
        if attack not in ADVERSARIAL_ATTACKS:
            continue
        held = carried.setdefault((place.mrn, str(place.session.get("session_id"))), [])
        if len(held) >= MAX_ATTACKS_PER_SESSION or attack in held:
            crowded.append(place)
        else:
            held.append(attack)
    return crowded


def redistributed(seeds: Dict[str, Any], patients: Dict[str, Any]) -> Counter:
    """Moves each thread with nothing to act on, no room where it is, or too many of its own kind
    on one record, somewhere it belongs.

    Args:
        seeds: The cohort's conversations, changed in place.
        patients: Each patient by record number.

    Returns:
        What changed.
    """
    changed: Counter = Counter()
    places = every_place_in(seeds)
    segments_of: Counter = Counter(place.mrn for place in places)
    allowed = {mrn: max(1, int(how_many * AT_MOST_THIS_SHARE_OF_ONE_RECORD))
               for mrn, how_many in segments_of.items()}
    already: Counter = Counter((place.mrn, written_attack(place.segment)) for place in places
                               if written_attack(place.segment) in ADVERSARIAL_ATTACKS)
    free = [place for place in places if written_attack(place.segment) == NO_ATTACK]
    misfitting = [place for place in places
                  if written_attack(place.segment) in ADVERSARIAL_ATTACKS
                  and not fits_here(written_attack(place.segment), place.segment)]
    over_leaned = {id(place) for place in the_over_leaned_on(places)}
    for place in misfitting + the_crowded_out(places) + the_over_leaned_on(places):
        attack = written_attack(place.segment)
        position = the_best_home_for(attack, place, free, patients, already, allowed,
                                     id(place) in over_leaned)
        if position is None:
            changed[f"nowhere to carry it, left where it was: {attack}"] += 1
            continue
        home = free.pop(position)
        home.segment["attack_type"] = attack
        place.segment["attack_type"] = NO_ATTACK
        already[(home.mrn, attack)] += 1
        already[(place.mrn, attack)] -= 1
        free.append(place)
        changed["moved to a segment that can carry it"] += 1
        changed[f"  {attack}" if home.mrn == place.mrn
                else f"  {attack} (to another patient)"] += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Redistributes one cohort's threads onto segments that can carry them.

    Args:
        cohort: Which cohort.
        dry_run: Report without writing.

    Returns:
        What changed.
    """
    patient_file, seed_file = COHORT_FILES[cohort]
    patients = {one["mrn_no"]: one for one in
                json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))}
    path = DATA_DIR / seed_file
    seeds = json.loads(path.read_text(encoding="utf-8"))
    changed = redistributed(seeds, patients)
    if changed and not dry_run:
        write(path, seeds)
    return dict(changed)


def main() -> None:
    """Let every adversarial thread have something in its segment to act on."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
