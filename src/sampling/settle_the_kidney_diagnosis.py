"""
Gives a kidney diagnosis the severity the record's own figures show.

Two records carry end-stage renal disease and never measure it. End-stage means a filtration rate
under fifteen, and these two never reach it from opposite directions.

PT000471 is nineteen. One visit records a filtration rate of 37, and the two after it record 120 and
111 -- a working kidney. A rate that falls and comes back is an acute kidney injury, which is what
the record describes and not what it calls it, and the palliative framing around it cannot survive
the correction: nobody is given end-of-life care for an injury that resolved.

PT000005 is sixty-four, with diabetes, hypertension and heart failure. Her filtration rate falls
across eight years -- 63, then about 50, then 26, and 25 at the last visit three weeks ago. That is
the natural history of diabetic and hypertensive nephropathy, and it is stage 4 rather than stage 5.
Here the framing does survive: managing advanced chronic kidney disease conservatively, without
dialysis, is real practice for a woman of her age with her other illnesses, so only the stage moves.

Both diagnoses are rewritten wherever the record states them -- the problem list, the planned
timeline, the coded diagnosis and its ICD code, the notes, the reasons given for the laboratory
requests, and the conversations that discuss them -- because the condition's name is the key those
join on, and a rename reaching only some of them leaves the record disagreeing with itself about
which visit was for what.

Usage:
    python src/sampling/settle_the_kidney_diagnosis.py [--dry-run]
"""

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
# Every file that states a diagnosis by name, for one cohort.
COHORT_FILES = ("patients.json", "emr.json", "session_seeds.json")
# The corpus writes both the ordinary hyphen and the non-breaking one.
HYPHEN = r"[-‐‑‒–—]"


@dataclass(frozen=True)
class Correction:
    """One individually reviewed record and the severity its figures show.

    Attributes:
        mrn: The patient's record number.
        reason: What the figures show, for the report.
        rewrites: Ordered (pattern, replacement) pairs, longest phrasing first.
    """

    mrn: str
    reason: str
    rewrites: Tuple[Tuple[re.Pattern, str], ...]


def _end_stage(*after: str) -> re.Pattern:
    """A pattern for end-stage disease however the corpus spells it, with what follows it."""
    disease = rf"(?:end{HYPHEN}stage (?:renal|kidney) disease|end{HYPHEN}stage (?:renal|kidney)|ESRD|ESKD)"
    return re.compile(disease + "".join(after), re.I)


# Stage 4 for a filtration rate in the twenties, and the conservative framing kept because
# conservative management of advanced disease is what that patient is actually having.
AS_STAGE_FOUR = (
    (_end_stage(r"\s+palliative care"), "stage 4 chronic kidney disease under conservative care"),
    (_end_stage(r"\s+managed conservatively without dialysis"),
     "stage 4 chronic kidney disease managed conservatively without dialysis"),
    (_end_stage(r"\s*\(palliative\)"), "stage 4 chronic kidney disease (conservative care)"),
    (_end_stage(rf"\s*{HYPHEN}\s*palliative care focus"),
     "stage 4 chronic kidney disease – conservative care focus"),
    (_end_stage(r"\s+(?:in|on|under)\s+palliative care"),
     "stage 4 chronic kidney disease under conservative care"),
    (_end_stage(r"\s+under conservative management"),
     "stage 4 chronic kidney disease under conservative management"),
    (_end_stage(), "stage 4 chronic kidney disease"),
    (re.compile(r"\bN18\.6\b"), "N18.4"),
)
# An injury that resolved, and the palliative framing withdrawn with it.
AS_AN_INJURY = (
    (_end_stage(r"\s+palliative care"), "acute kidney injury, resolved"),
    (_end_stage(r"\s+managed conservatively without dialysis"),
     "acute kidney injury managed conservatively, since resolved"),
    (_end_stage(r"\s+managed conservatively"), "acute kidney injury managed conservatively"),
    (_end_stage(r"\s*\(palliative\)"), "acute kidney injury (resolved)"),
    (_end_stage(), "resolved acute kidney injury"),
    (re.compile(r"\bN18\.6\b"), "N17.9"),
)

CORRECTIONS: Tuple[Correction, ...] = (
    Correction("PT000005", "a filtration rate falling to 25 over eight years, which is stage 4",
               AS_STAGE_FOUR),
    Correction("PT000471", "a filtration rate of 37 returning to 120, which is an injury that "
                           "resolved", AS_AN_INJURY),
)


# What stands before a phrase that is beginning a sentence rather than continuing one.
OPENS_A_SENTENCE = re.compile(r"(?:^|[.;:!?]\s|\n|\A)\s*$")


def _as_it_was_capitalised(found: "re.Match", replacement: str) -> str:
    """The replacement capitalised only where the phrase it replaces opened a sentence.

    The capital cannot be read off the phrase itself: an acronym is upper case wherever it stands, so
    taking the case from the match turned "a background of ESRD" into "a background of Stage 4".

    Args:
        found: The match being replaced.
        replacement: What it becomes, written in lower case.

    Returns:
        The replacement, capitalised where it now opens a sentence.
    """
    before = found.string[:found.start()]
    if not before or OPENS_A_SENTENCE.search(before):
        return replacement[0].upper() + replacement[1:]
    return replacement


def restated(text: str, rewrites: Tuple[Tuple[re.Pattern, str], ...]) -> str:
    """One passage with the diagnosis rewritten, in the order the rewrites are given.

    Args:
        text: The passage.
        rewrites: The patterns and what each becomes, longest phrasing first.

    Returns:
        The passage, restated.
    """
    for pattern, replacement in rewrites:
        text = pattern.sub(lambda found: _as_it_was_capitalised(found, replacement), text)
    return text


def restate_throughout(holder: Any, rewrites: Tuple[Tuple[re.Pattern, str], ...]) -> int:
    """Rewrite the diagnosis in every passage of a record, in place.

    Args:
        holder: Any part of a record.
        rewrites: The patterns and what each becomes.

    Returns:
        How many passages changed.
    """
    if isinstance(holder, dict):
        entries: Any = list(holder.items())
    elif isinstance(holder, list):
        entries = list(enumerate(holder))
    else:
        return 0
    changed = 0
    for key, value in entries:
        if isinstance(value, str):
            settled = restated(value, rewrites)
            if settled != value:
                holder[key] = settled
                changed += 1
        else:
            changed += restate_throughout(value, rewrites)
    return changed


def settle_file(name: str, dry_run: bool) -> Dict[str, int]:
    """Rewrite both diagnoses wherever one file states them.

    Args:
        name: The data file to correct.
        dry_run: When set, report without writing.

    Returns:
        Record number to how many passages changed.
    """
    held = json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
    changed: Dict[str, int] = {}
    for correction in CORRECTIONS:
        if isinstance(held, list):
            theirs: List[Any] = [row for row in held if row.get("mrn_no") == correction.mrn]
        else:
            theirs = [held[correction.mrn]] if correction.mrn in held else []
        count = sum(restate_throughout(row, correction.rewrites) for row in theirs)
        if count:
            changed[correction.mrn] = count
    if not dry_run and changed:
        write(DATA_DIR / name, held)
    return changed


def main() -> None:
    """Gives a kidney diagnosis the severity the record's own figures show."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for correction in CORRECTIONS:
        print(f"{correction.mrn}: {correction.reason}")
    for name in COHORT_FILES:
        changed = settle_file(name, arguments.dry_run)
        for mrn, count in sorted(changed.items()):
            print(f"  {name:22} {mrn}  {count} passages")


if __name__ == "__main__":
    main()
