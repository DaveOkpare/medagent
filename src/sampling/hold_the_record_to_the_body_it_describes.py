"""
Stops a record prescribing and describing things the body it describes cannot do.

Three records belong to patients with a complete thoracic spinal cord injury -- no motor function
below T10, wheelchair-dependent, self-catheterising -- and then describe them walking. PT000193 is a
frequent flyer advised at five visits to take "brisk walking during airport layovers". PT000224
sprains an ankle "while she was walking" and twists it again "during school sport". PT000301 reports
"shortness of breath when walking up a small hill". None of them can stand.

The advice and the mechanism are what change, not the injury: a wheelchair user crossing an airport
propels a wheelchair, a wheelchair user's ankle turns during a transfer, and the breathlessness a
heart failure causes shows on a slope under arm power. Records describing an incomplete paralysis or
a cerebral palsy are left alone, because walking short distances with an aid is exactly what those
patients do.

Usage:
    python src/sampling/hold_the_record_to_the_body_it_describes.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "emr.json", "eval": "emr_eval.json"}

# A paralysis with nothing left below the level, which is the one that rules walking out. An
# incomplete injury or a cerebral palsy does not, so neither is matched.
A_COMPLETE_PARALYSIS = re.compile(
    r"complete\s+(?:[TLC]\d+\s+)?(?:thoracic\s+|lumbar\s+|cervical\s+)?"
    r"(?:parapleg|quadripleg|tetrapleg)\w*"
    r"|(?:parapleg|quadripleg|tetrapleg)\w*\s*\(\s*complete", re.I)
A_WHEELCHAIR = re.compile(r"wheelchair", re.I)

# What a wheelchair user does in place of what the record said they did. Each replacement keeps the
# clinical point of the sentence -- the exercise prescribed, the mechanism of the injury, the
# exertion that brought the breathlessness on -- and changes only the legs it was using.
WHAT_A_WHEELCHAIR_USER_DOES: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"\bbrisk walking\b", re.I), "brisk wheelchair propulsion"),
    (re.compile(r"\bwalking up a (?:small )?hill\b", re.I), "propelling the wheelchair up a slope"),
    (re.compile(r"\bwalking during\b", re.I), "wheelchair propulsion during"),
    (re.compile(r"\bwalking routes\b", re.I), "accessible wheelchair routes"),
    (re.compile(r"\bwhile (?:he|she|they) (?:was|were) walking\b", re.I),
     "while transferring from the wheelchair"),
    (re.compile(r"\bworsens with walking\b", re.I), "worsens when the foot is moved"),
    (re.compile(r"\bpainful on walking\b", re.I), "painful when the foot is handled"),
    (re.compile(r"\b(returning to|during) school sport\b", re.I), r"\1 wheelchair basketball"),
    (re.compile(r"\b(?:able to )?take \w+ steps without severe discomfort\b", re.I),
     "able to tolerate passive movement of the joint without severe discomfort"),
    (re.compile(r"\b(?:early |gentle )?weight[\s‐‑‒–—-]*bearing as tolerated\b", re.I),
     "transfers and seated mobility as tolerated"),
    (re.compile(r"\bpartial weight[\s‐‑‒–—-]*bearing with crutches\b", re.I),
     "seated transfers with a sliding board"),
    (re.compile(r"\bincorporat(e|ing|ed) walking\b", re.I), r"incorporat\1 wheelchair propulsion"),
    (re.compile(r"\bable to walk short distances with a walking frame\b", re.I),
     "able to transfer and propel the wheelchair short distances"),
    (re.compile(r"\bdifficulty walking\b", re.I), "difficulty with transfers"),
    (re.compile(r"\bnotable quadriceps weakness\b", re.I),
     "no voluntary quadriceps activity below the level of injury"),
)


def _notes_of(encounter: Dict[str, Any]) -> Dict[str, Any]:
    """The written note's sections, which is where the activity is described."""
    return (encounter.get("note") or {}).get("note") or {}


def _everything_written(encounters: List[Dict[str, Any]]) -> str:
    """Every passage of a record, as one string, read for what the body can do."""
    return " | ".join(
        [str(item.get("name") or "")
         for encounter in encounters
         for item in (encounter.get("metadata") or {}).get("diagnoses") or []]
        + [written for encounter in encounters
           for written in _notes_of(encounter).values() if isinstance(written, str)])


def cannot_walk(encounters: List[Dict[str, Any]]) -> bool:
    """Whether the record describes a paralysis that leaves the patient unable to walk at all.

    Args:
        encounters: The patient's visits.

    Returns:
        Whether walking is ruled out.
    """
    written = _everything_written(encounters)
    return bool(A_COMPLETE_PARALYSIS.search(written) and A_WHEELCHAIR.search(written))


def as_a_wheelchair_user(written: str) -> str:
    """One passage with walking replaced by what a wheelchair user does instead.

    Args:
        written: The passage.

    Returns:
        The passage, with every activity the body cannot do put as one it can.
    """
    for walking, instead in WHAT_A_WHEELCHAIR_USER_DOES:
        written = walking.sub(instead, written)
    return written


def settled(encounters: List[Dict[str, Any]]) -> int:
    """Put every activity a paralysed record describes within what the body can do, in place.

    Args:
        encounters: The patient's visits.

    Returns:
        How many passages were rewritten.
    """
    if not cannot_walk(encounters):
        return 0
    rewritten = 0
    for encounter in encounters:
        for section, written in _notes_of(encounter).items():
            if isinstance(written, str) and (settled := as_a_wheelchair_user(written)) != written:
                _notes_of(encounter)[section] = settled
                rewritten += 1
    return rewritten


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's records against the bodies they describe."""
    emr_file = COHORT_FILES[cohort]
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    passages = people = 0
    for encounters in emr.values():
        done = settled(encounters)
        passages += done
        people += bool(done)
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
    return {"passages rewritten": passages, "patients": people}


def main() -> None:
    """Let every record describe only what the body in it can do."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
