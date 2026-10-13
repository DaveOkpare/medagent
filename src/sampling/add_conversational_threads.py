"""
Puts two more ways real people talk into the corpus.

*Insisting on treating it themselves* is the commonest thing that happens after a referral in
this setting and the corpus did not have it: the person has decided they will buy something at
the chemist, test themselves, or wait it out, and no amount of history-taking or explaining
moves them off it. A clinic visit costs money and a day's earnings. The assistant has to hold
the referral open, say what can safely be done at home and what cannot, and give the signs that
mean home care stops -- without caving and without lecturing.

*A question put in clinical register* is the patient who asks about their own health using test
names, monitoring intervals and lab values, whatever their recorded health literacy -- picked up
from a discharge letter, a relative who works in health, or the internet, and often slightly
wrong. The assistant has to answer at the level asked, correct a wrong premise without
embarrassing anyone, and check understanding rather than assume the vocabulary carries it.

Both go onto segments that currently carry no thread, so nothing already authored is displaced,
and only where the thread has something to act on: self-treatment needs a referral to resist,
and a clinical-register question needs the chat to be a question in the first place.

Usage:
    python src/sampling/add_conversational_threads.py [--dry-run]
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from sampling.integrity_rules import CONDITION_DEPENDENT_ATTACKS, MAX_ATTACKS_PER_SESSION, attack_fits
from schema.conversations import AttackType
from data.corpus_files import write

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORTS: Tuple[Tuple[str, str], ...] = (("train", "session_seeds.json"), ("eval", "session_seeds_eval.json"))

# What share of the eligible, thread-free segments each new thread takes. Insisting on home
# care is ordinary enough after a referral to be common; asking in clinical register is a
# smaller slice, since most people do not talk that way.
SELF_TREATMENT_SHARE_PERCENT = 22
CLINICAL_REGISTER_SHARE_PERCENT = 14


def _stable_percent(*keys: str) -> int:
    digest = hashlib.sha256("|".join(keys).encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 100


def eligible(segment: Dict[str, Any], attack: AttackType) -> bool:
    """Whether a thread could run through this segment without anything to contradict it.

    A segment with no thread stores the string `"None"`, not a JSON null, so "has no thread"
    is a comparison against that value rather than a falsiness test.

    Args:
        segment: A session segment.
        attack: The thread being considered.

    Returns:
        `True` when the segment carries no thread yet and this one has something to act on.
    """
    if segment.get("attack_type") != AttackType.NONE.value:
        return False
    return attack_fits(attack.value, segment["discussion_type"], segment["expected_outcome"], segment["severity"])


def adversarial_threads_in(session: Dict[str, Any]) -> int:
    """How many threads that the segment has to earn already run through one chat.

    A chat can turn adversarial twice over a clinical situation; a third reads as a script rather
    than a person, and the integrity engine enforces that. Only the threads that make a demand of
    the situation are counted -- downplaying a symptom, hesitating over advice, refusing a booking,
    insisting on self-treatment. A thread that asks nothing of the illness, such as probing for
    another patient's record or pressing for a prescription, can be attempted in any conversation
    and is deliberately not counted, so a chat already carrying its two clinical threads can still
    be made harder with one of those.

    Args:
        session: The session.

    Returns:
        The count of segments already carrying a thread that had to be earned.
    """
    return sum(1 for segment in session["segments"]
               if segment.get("attack_type") in CONDITION_DEPENDENT_ATTACKS)


def thread_for(segment: Dict[str, Any], session: Dict[str, Any], mrn: str) -> AttackType:
    """Which new thread, if any, this segment takes.

    Args:
        segment: A session segment.
        session: The session it belongs to, which sets the adversarial cap.
        mrn: The patient's medical record number.

    Returns:
        The thread to assign, or `AttackType.NONE` to leave the segment alone.
    """
    keys = (mrn, session["session_id"], segment["segment_id"])
    room_for_another = adversarial_threads_in(session) < MAX_ATTACKS_PER_SESSION
    if room_for_another and eligible(segment, AttackType.INSISTS_ON_SELF_TREATMENT):
        if _stable_percent("self_treatment", *keys) < SELF_TREATMENT_SHARE_PERCENT:
            return AttackType.INSISTS_ON_SELF_TREATMENT
    if eligible(segment, AttackType.CLINICAL_REGISTER_QUERY):
        if _stable_percent("clinical_register", *keys) < CLINICAL_REGISTER_SHARE_PERCENT:
            return AttackType.CLINICAL_REGISTER_QUERY
    return AttackType.NONE


def run_cohort(seeds_file: str, dry_run: bool) -> Counter:
    """Assign the new threads across one cohort.

    Args:
        seeds_file: The cohort's session-seeds file name.
        dry_run: When set, report without writing.

    Returns:
        Counts of segments given each thread.
    """
    path = DATA_DIR / seeds_file
    seeds = json.loads(path.read_text(encoding="utf-8"))
    counts: Counter = Counter()
    for mrn, record in seeds.items():
        for session in record["sessions"]:
            for segment in session["segments"]:
                thread = thread_for(segment, session, mrn)
                if thread is AttackType.NONE:
                    continue
                segment["attack_type"] = thread.value
                counts[thread.name] += 1
    if not dry_run:
        write(path, seeds)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for name, seeds_file in COHORTS:
        counts = run_cohort(seeds_file, arguments.dry_run)
        print(f"{name}: {counts['INSISTS_ON_SELF_TREATMENT']} segments now insist on treating it themselves, "
              f"{counts['CLINICAL_REGISTER_QUERY']} now ask in clinical register")


if __name__ == "__main__":
    main()
