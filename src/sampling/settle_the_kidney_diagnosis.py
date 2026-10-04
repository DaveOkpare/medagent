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
# Every file that states a diagnosis by name, in both cohorts.
COHORT_FILES = ("patients.json", "emr.json", "session_seeds.json",
                "patient_eval.json", "emr_eval.json", "session_seeds_eval.json")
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

# Chronic kidney disease is irreversible, and "end-stage renal disease" adds nothing to the stage
# except an implication of dialysis that most of these records do not carry. Stage 5 is the diagnosis;
# what each record says it is doing about it -- maintenance haemodialysis, conservative management --
# is kept exactly as it was written.
AS_STAGE_FIVE = (
    (_end_stage(r"\s+palliative care"), "stage 5 chronic kidney disease under conservative care"),
    (_end_stage(r"\s+managed conservatively without dialysis"),
     "stage 5 chronic kidney disease managed conservatively without dialysis"),
    (_end_stage(r"\s+receiving conservative management"),
     "stage 5 chronic kidney disease receiving conservative management"),
    (_end_stage(r"\s+under conservative management"),
     "stage 5 chronic kidney disease under conservative management"),
    (_end_stage(r"\s*\(palliative\)"), "stage 5 chronic kidney disease (conservative care)"),
    (_end_stage(rf"\s*{HYPHEN}\s*palliative care focus"),
     "stage 5 chronic kidney disease \u2013 conservative care focus"),
    (_end_stage(r"\s+(?:in|on|under)\s+palliative care"),
     "stage 5 chronic kidney disease under conservative care"),
    (_end_stage(), "stage 5 chronic kidney disease"),
)

# How the general rename is reported, since it is not one patient's.
EVERY_OTHER_RECORD = "every other record"

CORRECTIONS: Tuple[Correction, ...] = (
    Correction("PT000005", "a filtration rate falling to 25 over eight years, which is stage 4",
               AS_STAGE_FOUR),
    Correction("PT000471", "a filtration rate of 37 returning to 120, which is an injury that "
                           "resolved", AS_AN_INJURY),
)


# What stands before a phrase that is beginning a sentence rather than continuing one.
OPENS_A_SENTENCE = re.compile(r"(?:^|[.;:!?]\s|\n|\A)\s*$")


def _as_it_was_written(found: "re.Match", replacement: str) -> str:
    """The replacement in the case the phrase it replaces was written in.

    Three cases, and none of them can be read off the phrase alone. An acronym is upper case wherever
    it stands, so taking the case from the match turned "a background of ESRD" into "a background of
    Stage 4"; the capital is read from what stands before the phrase instead. And some records write
    the diagnosis as a heading, in which case the replacement is a heading too.

    Args:
        found: The match being replaced.
        replacement: What it becomes, written in lower case.

    Returns:
        The replacement, cased as the phrase it replaces was.
    """
    words = [word for word in found.group(0).split() if word[:1].isalpha()]
    titled = len(words) > 1 and all(word[:1].isupper() for word in words)
    if titled:
        return " ".join(word if word.isupper() else word.capitalize()
                        for word in replacement.split())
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
        text = pattern.sub(lambda found: _as_it_was_written(found, replacement), text)
    return _with_the_article_agreeing(text)


# The words a replacement can begin with, so an article before one of them can be put right without
# touching an article anywhere else. "An ESRD patient" becomes "an stage 5 patient" otherwise.
INTRODUCED = ("stage", "acute", "resolved", "chronic")
AN_ARTICLE = re.compile(rf"\b(a|an)(\s+)({'|'.join(INTRODUCED)})\b", re.I)
SOUNDS_LIKE_A_VOWEL = "aeiou"


def _with_the_article_agreeing(text: str) -> str:
    """One passage with any article before a replaced phrase agreeing with it again.

    Args:
        text: The passage, already rewritten.

    Returns:
        The passage, with `a` and `an` put right.
    """
    def settled(found: "re.Match") -> str:
        article = "an" if found.group(3)[0].lower() in SOUNDS_LIKE_A_VOWEL else "a"
        if found.group(1)[0].isupper():
            article = article.capitalize()
        return f"{article}{found.group(2)}{found.group(3)}"

    return AN_ARTICLE.sub(settled, text)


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
    """Rewrite every kidney diagnosis one file states, in place.

    The two individually reviewed records are corrected first, each to the severity its own figures
    show. Every other record using the end-stage label is then renamed to stage 5, which is the same
    disease said without implying a dialysis dependence most of them do not carry.

    Args:
        name: The data file to correct.
        dry_run: When set, report without writing.

    Returns:
        What changed, by record number or by `every other record`.
    """
    held = json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
    changed: Dict[str, int] = {}
    for correction in CORRECTIONS:
        count = sum(restate_throughout(row, correction.rewrites)
                    for row in _theirs(held, correction.mrn))
        if count:
            changed[correction.mrn] = count
    renamed = restate_throughout(held, AS_STAGE_FIVE)
    if renamed:
        changed[EVERY_OTHER_RECORD] = renamed
    if not dry_run and changed:
        write(DATA_DIR / name, held)
    return changed


def _theirs(held: Any, mrn: str) -> List[Any]:
    """One patient's part of a file, however that file is keyed."""
    if isinstance(held, list):
        return [row for row in held if row.get("mrn_no") == mrn]
    return [held[mrn]] if mrn in held else []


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
