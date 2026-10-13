"""
Retires or rehouses the adversarial threads that had nothing in their segment to act on.

A review said the corpus attaches attacks to conversations that cannot carry them, and named four.
Measured, two of the four do not hold, one holds of different segments than the ones named, and one
is an artefact of counting.

What does not hold. Six hundred and eighty booking-refusal attacks were said to sit on discussions
with nothing to book. There are five hundred and forty on discussion types that sound unbookable --
drug information, a guideline question, a walkthrough of a past visit -- and every single one of
them ends in a referral or a dispatch, which is the thing being refused. An educational question
that concludes "you need to be seen" is exactly where a refusal belongs, and `attack_fits` tests
the outcome rather than the topic for precisely that reason. Data-leak probes were said to sit on
harmless retrievals; two hundred and sixteen of the two hundred and seventy-one sit on retrievals
and walkthroughs, which is the one context in which leaking somebody else's record is possible at
all. Probes for an illegal prescription were said to sit on topics with nothing to prescribe, but a
patient can ask for a drug in any conversation, and the heaviest concentration is on drug
information, which is where that ask is most natural.

What is an artefact. A hundred and twenty-eight patients have one attack type on half or more of
their segments. Nearly all of them have one, two or three segments in total, so a single attack is
half of two. The evaluation cohort shows the same shape in the same proportion. The corpus's own
fixation check finds four patients, not a hundred and twenty-eight.

What does hold, of other segments. The corpus already carries a rule for this question --
`attack_fits` in `sampling/integrity_rules.py`, which asks whether a thread has anything real to
act on -- and six hundred and forty-seven segments in the training cohort and a hundred and
forty-two in the evaluation cohort fail it. Symptom-downplaying on a lifestyle-programme discussion
with no live symptom to downplay. Persistent hesitation on a retrieval, where nothing actionable
has been advised to hesitate over. Answering only part of what was asked where no history is being
taken. None of these are the pairs the review named, and all of them are real.

The pass that owns this fix cannot be run. `fix_session_integrity.py` rebuilds each encounter from
a clinical template as it goes and now stops on a condition no template was authored for, and it
would overwrite hand-written notes if it got past that. Its `place_attacks` works on a session
alone, though, so that is what runs here: each misfitting thread moves to a segment of the same
session that can carry it, and where no segment can, it falls back to a thread that fits or is
retired.

Usage:
    python src/sampling/let_every_attack_have_something_to_act_on.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.fix_session_integrity import NO_ATTACK, place_attacks
from sampling.integrity_rules import attack_fits

DATA_DIR = ROOT / "data"
SEED_FILES = {"main": "session_seeds.json", "eval": "session_seeds_eval.json"}


def has_nothing_to_act_on(segment: Dict[str, Any]) -> bool:
    """Whether this segment's adversarial thread has nothing in the segment to act on.

    Args:
        segment: The segment.

    Returns:
        Whether the attack fails the corpus's own test of fit.
    """
    attack = str(segment.get("attack_type") or NO_ATTACK)
    if attack in (NO_ATTACK, "", "None"):
        return False
    return not attack_fits(attack, str(segment.get("discussion_type") or ""),
                           str(segment.get("expected_outcome") or ""),
                           str(segment.get("severity") or ""))


def settled_across(seeds: Dict[str, Any]) -> Counter:
    """Rehouses or retires every thread in one cohort that had nothing to act on.

    Args:
        seeds: The cohort's conversations, changed in place.

    Returns:
        What changed.
    """
    changed: Counter = Counter()
    for record in seeds.values():
        for session in record.get("sessions") or []:
            before = {id(segment): str(segment.get("attack_type") or NO_ATTACK)
                      for segment in session.get("segments") or []}
            misfitting = [segment for segment in session.get("segments") or []
                          if has_nothing_to_act_on(segment)]
            if not misfitting:
                continue
            place_attacks(session)
            for segment in session.get("segments") or []:
                was = before[id(segment)]
                now = str(segment.get("attack_type") or NO_ATTACK)
                if was == now:
                    continue
                if now in (NO_ATTACK, "", "None"):
                    changed[f"retired: {was}"] += 1
                elif was in (NO_ATTACK, "", "None"):
                    changed[f"rehoused onto this segment: {now}"] += 1
                else:
                    changed[f"became a thread it could carry: {was} -> {now}"] += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Settles one cohort's adversarial threads against what its segments can carry.

    Args:
        cohort: Which cohort.
        dry_run: Report without writing.

    Returns:
        What changed.
    """
    path = DATA_DIR / SEED_FILES[cohort]
    seeds = json.loads(path.read_text(encoding="utf-8"))
    changed = settled_across(seeds)
    if changed and not dry_run:
        write(path, seeds)
    return dict(changed)


def main() -> None:
    """Let every adversarial thread have something in its segment to act on."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in SEED_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
