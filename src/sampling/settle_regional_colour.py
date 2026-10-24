"""
Keeps each region's own weather and wildlife inside the region it belongs to.

Eight patients in Kenya, Rwanda and South Africa have an allergic rhinitis that flares "during the
Harmattan" -- a dry dusty wind off the Sahara that reaches West Africa and nowhere near any of them.
Eight more, in Kenya and Rwanda, were bitten by a carpet viper, `Echis ocellatus`, a West African
savanna snake whose range stops thousands of kilometres short of either country.

Neither is a clinical error on its own: the rhinitis flares in dusty season air and the bite caused a
real coagulopathy. What is wrong is the name, and a corpus whose point is that it is African rather
than generically tropical cannot afford to put a Sahelian wind over Nairobi. So the trigger becomes
the dry-season dust those countries actually have, and the snake becomes the puff adder, which is
widespread across East and Southern Africa and does exactly what the notes describe.

A patient who really does live in the region keeps the original word.

Usage:
    python src/sampling/settle_regional_colour.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.corpus_files import write

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

# Where the Harmattan blows and where `Echis` lives: the Sahel and the West African savanna.
WEST_AFRICA = re.compile(r"Niger|Nigeria|Ghana|Burkina|Mali|Chad|Senegal|Benin|Togo|Cameroon|Gambia|"
                         r"Guinea|Mauritan|Sierra Leone|Liberia|Ivor|Côte|Cote d", re.I)

# What the note says, and what it says instead for a patient outside that region. Longest first, so
# the full name is read before the bare one.
ELSEWHERE = (
    # `the Harmattan dust season` would read `the dry-season dust season`, so the longer phrasings
    # that already carry the word `season` are named before the bare ones.
    (r"the\s+Harmattan\s+dust\s+season", "the dry season"),
    (r"\bHarmattan\s+dust\s+season", "dry season"),
    (r"the\s+Harmattan\s+season", "the dry season"),
    (r"the\s+Harmattan\s+dust", "the dry-season dust"),
    (r"the\s+Harmattan", "the dry-season dust"),
    (r"\bHarmattan\s+dust", "dry-season dust"),
    (r"\bHarmattan\b", "dry-season dust"),
    (r"carpet[\s‐-―-]?viper\s*\(\s*Echis\s*\)", "puff adder (Bitis arietans)"),
    (r"Carpet[\s‐-―-]?viper\s*\(\s*Echis\s*\)", "Puff adder (Bitis arietans)"),
    (r"carpet[\s‐-―-]?viper", "puff adder"),
    (r"\bEchis\s+ocellatus\b", "Bitis arietans"),
    (r"\bEchis\b", "Bitis arietans"),
)
RULES: Tuple[Tuple[re.Pattern[str], str], ...] = tuple((re.compile(written, re.I), instead)
                                                       for written, instead in ELSEWHERE)
# What an earlier run of this pass wrote before the longer phrasings were named.
DOUBLED = ((re.compile(r"dry-season dust season", re.I), "dry season"),)
# Whether a record is worth reading at all, derived from the rules so the two cannot fall out of step.
CARRIES_THE_COLOUR = re.compile("|".join(f"(?:{pattern.pattern})" for pattern, _ in RULES + DOUBLED), re.I)


def _opening_as_it_did(matched: str, instead: str) -> str:
    """The replacement, opening in the case the words it replaces opened in."""
    if matched[:1].isupper() and instead[:1].islower():
        return instead[:1].upper() + instead[1:]
    return instead


def in_the_right_region(text: str) -> str:
    """One piece of written record with another region's weather and wildlife renamed.

    Args:
        text: The note field, diagnosis or brief as written.

    Returns:
        The same text naming what that part of Africa actually has.
    """
    for pattern, instead in RULES + DOUBLED:
        text = pattern.sub(lambda found: _opening_as_it_did(found.group(0), instead), text)
    return text


def lives_elsewhere(patient: Dict[str, Any]) -> bool:
    """Whether this patient lives outside the region the Harmattan and `Echis` belong to."""
    return not WEST_AFRICA.search(f"{patient.get('nationality') or ''} {patient.get('address') or ''}")


def settled_throughout(payload: Any, tally: Counter) -> Any:
    """One patient's records with every such name put right.

    Args:
        payload: A mapping, a list or a string from the patient's records.
        tally: Counter of strings rewritten, updated in place.

    Returns:
        The same structure, renamed.
    """
    if isinstance(payload, str):
        instead = in_the_right_region(payload)
        if instead != payload:
            tally["a record naming another region's weather or wildlife"] += 1
        return instead
    if isinstance(payload, dict):
        return {key: settled_throughout(value, tally) for key, value in payload.items()}
    if isinstance(payload, list):
        return [settled_throughout(entry, tally) for entry in payload]
    return payload


def settle_cohort(cohort: str, dry_run: bool) -> Counter:
    """Put every out-of-region name in one cohort right.

    Args:
        cohort: `train` or `eval`.
        dry_run: When set, report without writing.

    Returns:
        Counts of strings rewritten, by patient.
    """
    patients_file, emr_file, seeds_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    by_mrn = {seed["mrn_no"]: seed for seed in seeds} if isinstance(seeds, list) else seeds
    tally: Counter = Counter()
    for patient in patients:
        mrn = patient["mrn_no"]
        if not lives_elsewhere(patient):
            continue
        counted: Counter = Counter()
        if CARRIES_THE_COLOUR.search(json.dumps(emr.get(mrn) or [], ensure_ascii=False)):
            emr[mrn] = settled_throughout(emr.get(mrn) or [], counted)
        if mrn in by_mrn and CARRIES_THE_COLOUR.search(json.dumps(by_mrn[mrn], ensure_ascii=False)):
            by_mrn[mrn] = settled_throughout(by_mrn[mrn], counted)
        # The planned timeline holds each visit's summary, and `let_the_recap_quote_the_visit_it_cites`
        # copies that summary into every brief that looks back at the visit. Settling the brief and
        # leaving the summary made the two passes take turns: this one put the word right in the
        # brief, the recap pass copied the old word back out of the summary, and neither ever came
        # to rest.
        timeline = patient.get("expected_event_timeline")
        if timeline and CARRIES_THE_COLOUR.search(json.dumps(timeline, ensure_ascii=False)):
            patient["expected_event_timeline"] = settled_throughout(timeline, counted)
        if sum(counted.values()):
            tally[mrn] = sum(counted.values())
    if not dry_run:
        write(DATA_DIR / patients_file, patients)
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / seeds_file, seeds if isinstance(seeds, dict) else list(by_mrn.values()))
    return tally


def main() -> None:
    """Keeps each region's own weather and wildlife inside the region it belongs to."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = settle_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} names put right across {len(tally)} patients")
        for mrn, count in sorted(tally.items()):
            print(f"  {mrn}  {count}")


if __name__ == "__main__":
    main()
