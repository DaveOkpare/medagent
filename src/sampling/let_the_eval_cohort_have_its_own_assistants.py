"""
Keeps the evaluation cohort's assistants out of the training cohort.

An assistant identity is the product a patient's assistant presents as: a name, a company, a
tagline, a market and a focus. One is assigned per patient, and a patient's conversations are
written in that assistant's voice and tone.

A hundred and twenty-nine of them are assigned in both cohorts, which puts two hundred and sixteen
of the three hundred and seventy-four evaluation patients behind an assistant the training cohort
already taught. That is leakage of the plainest kind: a model scored on those patients is being
asked about a product it was fitted to, so the score reads higher than the model is.

The pool holds a thousand identities and the two cohorts between them use four hundred and
sixty-four, so every shared identity can be exchanged for one no patient holds. Only the evaluation
cohort moves; the training cohort is what it is, and moving it would invalidate nothing but would
make every trained patient's voice change for no reason.

Patients sharing an identity move together. Several evaluation patients may be registered with the
same assistant, which is true of real products, and exchanging one patient's identity at a time
would break those groups apart and change the cohort's shape as well as its contents.

Usage:
    python src/sampling/let_the_eval_cohort_have_its_own_assistants.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Set

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.assistant_identities_store import load_assistant_identities
from data.corpus_files import write

DATA_DIR = ROOT / "data"
TRAIN_SEEDS = "session_seeds.json"
EVAL_SEEDS = "session_seeds_eval.json"
# What the pool calls an identity, and so what makes two of them the same one.
AN_IDENTITY_IS_CALLED = "identity_id"
WHOSE_ASSISTANT = "assistant_identity"


def the_identities_in(seeds: Dict[str, Any]) -> Set[str]:
    """Which identities a cohort's patients are registered with.

    Args:
        seeds: One cohort's conversations, keyed by record number.

    Returns:
        The identity of each, named the way the pool names it.
    """
    return {held for record in seeds.values()
            if (held := (record.get(WHOSE_ASSISTANT) or {}).get(AN_IDENTITY_IS_CALLED))}


def the_identities_nobody_holds(pool: List[Dict[str, Any]],
                                taken: Set[str]) -> Iterator[Dict[str, Any]]:
    """Every identity in the pool that neither cohort has assigned.

    Args:
        pool: The whole identity pool.
        taken: The identities both cohorts hold between them.

    Yields:
        One unassigned identity at a time, in pool order.
    """
    return (identity for identity in pool
            if identity.get(AN_IDENTITY_IS_CALLED) not in taken)


def exchanged_for_their_own(shared: Set[str],
                            spare: Iterator[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """What each shared identity becomes, one spare identity per shared one.

    Args:
        shared: The identities both cohorts hold.
        spare: The identities nobody holds.

    Returns:
        The replacement for each shared identity.

    Raises:
        RuntimeError: If the pool holds too few spare identities to exchange them all.
    """
    instead = {}
    for held in sorted(shared):
        if (free := next(spare, None)) is None:
            msg = (f"The pool has no identity left to exchange {held} for; generate a larger one "
                   f"with sampling/assistant_identity.py.")
            raise RuntimeError(msg)
        instead[held] = free
    return instead


def given_their_own_assistants(seeds: Dict[str, Any],
                               instead: Dict[str, Dict[str, Any]]) -> int:
    """Register every patient behind a shared assistant with one of their own, in place.

    Args:
        seeds: The evaluation cohort's conversations, corrected in place.
        instead: The replacement for each shared identity.

    Returns:
        How many patients were moved.
    """
    moved = 0
    for record in seeds.values():
        held = (record.get(WHOSE_ASSISTANT) or {}).get(AN_IDENTITY_IS_CALLED)
        if held in instead:
            record[WHOSE_ASSISTANT] = dict(instead[held])
            moved += 1
    return moved


def main() -> None:
    """Let the evaluation cohort speak to assistants of its own."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()

    train = json.loads((DATA_DIR / TRAIN_SEEDS).read_text(encoding="utf-8"))
    evaluation = json.loads((DATA_DIR / EVAL_SEEDS).read_text(encoding="utf-8"))
    held_by_train, held_by_eval = the_identities_in(train), the_identities_in(evaluation)
    shared = held_by_train & held_by_eval
    spare = the_identities_nobody_holds(load_assistant_identities(),
                                        held_by_train | held_by_eval)
    moved = given_their_own_assistants(evaluation, exchanged_for_their_own(shared, spare))
    if not arguments.dry_run:
        write(DATA_DIR / EVAL_SEEDS, evaluation)
    print(json.dumps({"identities shared": len(shared), "patients moved": moved,
                      "identities the eval cohort now holds":
                          len(the_identities_in(evaluation))}, indent=1))


if __name__ == "__main__":
    main()
