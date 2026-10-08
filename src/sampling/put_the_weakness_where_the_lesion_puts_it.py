"""
Puts the weakness on the side the patient's own imaging leaves it on.

A stroke in one hemisphere weakens the other side of the body. Seven records name one hemisphere --
a left middle cerebral artery territory infarct, a left frontoparietal hypodensity -- and then
record the weakness on both sides across their visits and conversations. PT000058 changes sides
three times: left hemiparesis at 438 days, right at 360, left again at 240, right at 45, beside a
left hemispheric lesion that allows only the right.

Where the record names one hemisphere, the side is not a judgement call, so every mention follows
the lesion. Where it names a lesion in each hemisphere the weakness really can be on either side,
and PT000456 -- a right middle cerebral artery infarct three years ago and a left hemispheric one
since -- is left as it stands.

Usage:
    python src/sampling/put_the_weakness_where_the_lesion_puts_it.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Set

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("emr.json", "session_seeds.json"),
                "eval": ("emr_eval.json", "session_seeds_eval.json")}

# Every hyphen the corpus writes a compound with, including the non-breaking one its typography uses.
A_HYPHEN = r"[\s‐‑‒–—-]*"
# Where the lesion is, which is what the imaging saw and so what the side follows.
A_HEMISPHERE = re.compile(rf"\b(left|right){A_HYPHEN}(?:hemispher|middle cerebral|MCA\b|"
                          rf"frontoparietal|temporoparietal|basal ganglia|internal capsule)", re.I)
# What the body shows on the side opposite the lesion.
A_WEAK_SIDE = re.compile(rf"\b(left|right)((?:{A_HYPHEN}(?:sided?|hand))?{A_HYPHEN}"
                         rf"(?:hemipar\w*|hemipleg\w*|hemisensory|weakness|facial droop|neglect))", re.I)
THE_OTHER_SIDE = {"left": "right", "right": "left"}


def _sections(encounter: Dict[str, Any]) -> Dict[str, Any]:
    """The written note's sections, which is where a side is described in prose."""
    return (encounter.get("note") or {}).get("note") or {}


def _diagnoses_of(encounter: Dict[str, Any]) -> List[Dict[str, Any]]:
    """What one visit was coded for, which also names a side."""
    return (encounter.get("metadata") or {}).get("diagnoses") or []


def _everything_written(encounters: List[Dict[str, Any]], seed: Dict[str, Any]) -> Iterator[str]:
    """Every passage of a record that can name a side."""
    for encounter in encounters:
        yield from (str(item.get("name") or "") for item in _diagnoses_of(encounter))
        yield from (written for written in _sections(encounter).values() if isinstance(written, str))
    for segment in _segments_of(seed):
        yield str(segment.get("details") or "")


def _segments_of(seed: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    """Every conversation in one patient's seed."""
    for session in seed.get("sessions") or []:
        yield from session.get("segments") or []


def the_hemispheres_named(encounters: List[Dict[str, Any]], seed: Dict[str, Any]) -> Set[str]:
    """Which hemispheres a record's imaging puts a lesion in.

    Args:
        encounters: The patient's visits.
        seed: The patient's conversations.

    Returns:
        The sides named, lower-cased.
    """
    return {found.group(1).lower()
            for written in _everything_written(encounters, seed)
            for found in A_HEMISPHERE.finditer(written)}


def the_side_a_lesion_leaves(encounters: List[Dict[str, Any]], seed: Dict[str, Any]) -> Optional[str]:
    """The one side the record's weakness can be on, when the record names one hemisphere.

    Args:
        encounters: The patient's visits.
        seed: The patient's conversations.

    Returns:
        The side, or `None` when the record names no hemisphere or more than one.
    """
    hemispheres = the_hemispheres_named(encounters, seed)
    return THE_OTHER_SIDE[hemispheres.pop()] if len(hemispheres) == 1 else None


def on_one_side(written: str, side: str) -> str:
    """One passage with every weak side put on the side the lesion leaves it on.

    Args:
        written: The passage.
        side: The side the weakness is on.

    Returns:
        The passage, with the side corrected wherever it was wrong.
    """
    def _settled(found: re.Match) -> str:
        as_written = side.capitalize() if found.group(1)[0].isupper() else side
        return as_written + found.group(2)

    return A_WEAK_SIDE.sub(_settled, written)


def sides_settled(encounters: List[Dict[str, Any]], seed: Dict[str, Any]) -> int:
    """Put the weakness on the side the lesion leaves it on, throughout a record, in place.

    Args:
        encounters: The patient's visits.
        seed: The patient's conversations.

    Returns:
        How many passages were corrected.
    """
    side = the_side_a_lesion_leaves(encounters, seed)
    if side is None:
        return 0
    corrected = 0
    for encounter in encounters:
        for item in _diagnoses_of(encounter):
            name = str(item.get("name") or "")
            if (settled := on_one_side(name, side)) != name:
                item["name"] = settled
                corrected += 1
        for section, written in _sections(encounter).items():
            if isinstance(written, str) and (settled := on_one_side(written, side)) != written:
                _sections(encounter)[section] = settled
                corrected += 1
    for segment in _segments_of(seed):
        written = str(segment.get("details") or "")
        if (settled := on_one_side(written, side)) != written:
            segment["details"] = settled
            corrected += 1
    return corrected


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's weak sides."""
    emr_file, seed_file = COHORT_FILES[cohort]
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    passages = people = 0
    for mrn, encounters in emr.items():
        corrected = sides_settled(encounters, seeds.get(mrn) or {})
        passages += corrected
        people += bool(corrected)
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / seed_file, seeds)
    return {"passages corrected": passages, "patients": people}


def main() -> None:
    """Let every weakness sit on the side its own lesion puts it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
