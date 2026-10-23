"""Give fourteen patients a name for their trade that their own sex allows.

Nine women are filed as a fisherman and four men as a seamstress. A ninety-year-old Ghanaian woman
is "Retired fisherman"; a seventy-six-year-old Kenyan man is "Retired seamstress"; a
forty-one-year-old Nigerian woman trading in cloth is "Businessman (textiles)". The word is wrong
in each, and the trade is not: women fish and sell fish all along the lakes and the coast, and men
sew. So the trade stays and the word for the person doing it follows the patient.

"Tailor / seamstress" is left alone on all twenty-nine records that carry it, seventeen men and
twelve women. That spelling offers both words rather than picking one, which is how the corpus
names the trade neutrally, and a man reading as a tailor is already in it. The same goes for
"Fishmonger" and "Fish trader (fishmonger)", which name a job rather than a sex and are shared
between the sexes here.

Nothing else in these records has to move: none of the fourteen words appears in any note, any
timeline or any conversation, so the occupation field is the whole of it.

Usage:
    python src/sampling/let_the_trade_be_named_for_the_person_who_works_it.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": "patients.json", "eval": "patient_eval.json"}

# A word for a worker that names a sex, with the sex it names and the word for the other one. Only
# words that pick a sex are here: "fishmonger", "fish trader" and "tailor" name the trade alone, and
# "Tailor / seamstress" offers both words at once, so none of them belongs in this table.
A_WORD_THAT_NAMES_A_SEX: Tuple[Tuple[str, str, str], ...] = (
    ("fisherman", "M", "fisherwoman"),
    ("seamstress", "F", "tailor"),
    ("businessman", "M", "businesswoman"),
    ("businesswoman", "F", "businessman"),
)
# The pair spelling, which names the trade rather than the worker and so is never rewritten.
IT_OFFERS_BOTH_WORDS = re.compile(r"tailor\s*/\s*seamstress|seamstress\s*/\s*tailor", re.I)


def as_the_worker_would_be_called(occupation: str, sex: str) -> str:
    """The same occupation with any word for the wrong sex replaced, keeping its capitals.

    Args:
        occupation: The occupation as the record holds it.
        sex: `M` or `F`.

    Returns:
        The occupation, rewritten where a word named the other sex.
    """
    if IT_OFFERS_BOTH_WORDS.search(occupation):
        return occupation
    for word, names, for_the_other_sex in A_WORD_THAT_NAMES_A_SEX:
        if names == sex:
            continue
        occupation = re.sub(r"\b" + word + r"\b",
                            lambda found: _capitalised_like(for_the_other_sex, found.group(0)),
                            occupation, flags=re.I)
    return occupation


def _capitalised_like(word: str, written: str) -> str:
    """One word wearing the capitalisation of the word it replaces.

    Args:
        word: The replacement, in lower case.
        written: The word as the record wrote it.

    Returns:
        The replacement, capitalised to match.
    """
    return word.capitalize() if written[:1].isupper() else word


def the_trades_renamed(patients: List[Dict[str, Any]], tally: Counter) -> int:
    """Rename every occupation whose word for the worker names the other sex.

    Args:
        patients: One cohort's patients, corrected in place.
        tally: Counter of what was renamed, updated in place.

    Returns:
        How many occupations changed.
    """
    renamed = 0
    for patient in patients:
        occupation = patient.get("occupation") or ""
        sex = patient.get("sex") or ""
        if not occupation or sex not in ("M", "F"):
            continue
        wanted = as_the_worker_would_be_called(occupation, sex)
        if wanted == occupation:
            continue
        patient["occupation"] = wanted
        tally[f"{occupation} -> {wanted}"] += 1
        renamed += 1
    return renamed


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was renamed.
    """
    patient_path = DATA_DIR / COHORT_FILES[cohort]
    patients = json.loads(patient_path.read_text(encoding="utf-8"))
    tally: Counter = Counter()
    if the_trades_renamed(patients, tally) and not dry_run:
        write(patient_path, patients)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, args.dry_run)
        print(f"{cohort}: {sum(tally.values())} occupations renamed")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
