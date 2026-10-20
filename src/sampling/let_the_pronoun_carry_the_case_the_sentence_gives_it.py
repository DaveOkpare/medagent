"""
Settles the case of a pronoun left mid-sentence by the rewriting of a note.

Moving an illness to a patient of its own rewrites the pronouns of every note that travelled with
it, and the pass that did so replaced each pronoun with the new one in the case the old one happened
to carry. Where the old record said "On arrival She was drowsy" and the new patient is a man, the
sentence became "On arrival He was drowsy"; where a sentence opened with "He denies any change" and
the new patient is a woman whose note said "she" mid-sentence elsewhere, it became "he denies any
change". Six hundred and twenty-three pronouns across two hundred and seventeen notes carry a case
their sentence does not give them.

The sentence decides: a pronoun that opens one is capitalised and a pronoun inside one is not. What
counts as opening a sentence is a full stop, a question mark, an exclamation mark or the start of a
line; a comma, a semicolon or a word before it means the pronoun is inside one. A colon does not,
because the notes use it to introduce a clause rather than a sentence -- "Diltiazem is not used: she
has systolic heart failure" is one sentence in two halves.

Usage:
    python src/sampling/let_the_pronoun_carry_the_case_the_sentence_gives_it.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("emr.json", "session_seeds.json"),
                "eval": ("emr_eval.json", "session_seeds_eval.json")}

THE_PRONOUNS = "he|his|him|she|her|hers|himself|herself|they|their|them|theirs|themselves"
# A pronoun with a word, a comma or a semicolon behind it stands inside a sentence.
INSIDE_A_SENTENCE = re.compile(rf"(?<=[a-z,;] )({THE_PRONOUNS})\b", re.IGNORECASE)
# A pronoun behind a full stop, a question mark, an exclamation mark or a line break opens one. A
# full stop that ends an abbreviation is the one false positive, and the notes write none that a
# pronoun can follow.
OPENING_A_SENTENCE = re.compile(rf"(?<=[.!?\n])(\s*)({THE_PRONOUNS})\b", re.IGNORECASE)
# Clinical prose, as each note type writes it. An author's name is not prose and keeps its case.
NOT_PROSE = ("author_role",)


def the_case_the_sentence_gives(prose: str) -> str:
    """One passage of prose with every pronoun in the case its own sentence gives it.

    Args:
        prose: The passage, as the note holds it.

    Returns:
        The passage, with each pronoun capitalised where it opens a sentence and lowercase where it
        stands inside one.
    """
    settled = INSIDE_A_SENTENCE.sub(lambda found: found.group(1).lower(), prose)
    return OPENING_A_SENTENCE.sub(
        lambda found: found.group(1) + found.group(2).capitalize() if found.group(1) else found.group(0),
        settled)


def how_many_moved(was: str, now: str) -> int:
    """How many words changed case between two readings of the same passage."""
    return sum(1 for before, after in zip(was.split(), now.split()) if before != after)


def the_prose_settled(held: Any, field: str | None = None) -> Tuple[Any, int]:
    """Everything written about a patient, with its pronouns in the case their sentences give them.

    Args:
        held: A record, or any part of one.
        field: The name the part is held under, so an author's name can be left alone.

    Returns:
        The part, and how many pronouns changed case.
    """
    if isinstance(held, str):
        settled = the_case_the_sentence_gives(held)
        return settled, how_many_moved(held, settled)
    if isinstance(held, dict):
        changed = 0
        for key, value in held.items():
            if key in NOT_PROSE:
                continue
            held[key], moved = the_prose_settled(value, key)
            changed += moved
        return held, changed
    if isinstance(held, list):
        changed = 0
        for position, value in enumerate(held):
            held[position], moved = the_prose_settled(value, field)
            changed += moved
        return held, changed
    return held, 0


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle the pronoun case of one cohort's notes and briefs."""
    changed = 0
    written = []
    for name in COHORT_FILES[cohort]:
        held = json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
        held, moved = the_prose_settled(held)
        changed += moved
        if moved:
            written.append((name, held))
    if changed and not dry_run:
        for name, held in written:
            write(DATA_DIR / name, held)
    return {"pronouns put in the case their sentence gives them": changed} if changed else {}


def main() -> None:
    """Let the pronoun carry the case the sentence gives it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
