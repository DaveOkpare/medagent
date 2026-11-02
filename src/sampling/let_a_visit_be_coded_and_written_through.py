"""Let a visit be coded, and written, all the way through.

What is left after a full reading of the records a review named: four passages that stop before
their own sentence ends or present a result the visit before them already had, and one visit coded
for how it happened rather than what happened.

**A sentence that stops short.** EV000023's migraine plan reads "Counsel the patient to avoid
ibuprofen after; if analgesia is needed later in pregnancy, use paracetamol" -- after what is never
said, and she is eight weeks pregnant, so the figure the sentence wants is the twenty weeks at
which an NSAID becomes contraindicated. EV000006's plan has "4. Follow-up:." with the follow-up
written after the stray full stop. Across both cohorts these are the only two: a sweep for a bare
preposition before a full stop returns thirty-nine passages, and the other thirty-seven are
ordinary English -- "lighter than before", "has never had this before", "folic acid 5 mg the day
after".

**A result the visit before it already had.** EV000148's visit 9 is a review five days into the
eradication course its visit 7 started, and it still reports the stool antigen and the blood count
as this visit's findings. The antigen was taken at visit 7, whose own assessment already reads
"H. pylori positive".

**A visit coded for how it happened.** PT000428's visit 19 carries W19, an unspecified fall, as its
only diagnosis, while its own assessment reads "Primary diagnosis: distal radius fracture of the
left wrist (extra-articular, dorsally angulated) secondary to a fall on an outstretched hand". An
external cause is a secondary code, and this corpus writes that fracture as S52.5 ten times over.
The other three visits carrying W19 are coded correctly, each with the condition beside it --
PT000276's osteoporosis twice and PT000475's Parkinson's disease.

Eight HIV diagnoses sit on B24 or B20.9 where a hundred and eighty-two are on B20, and they are
left where they are. All three are codable rubrics in the WHO classification this corpus uses, and
B24 is the one for HIV disease with no specified resulting condition, so the bare B20s are as
arguable as the eight; `let_a_diagnosis_label_agree_with_its_code` left them for exactly that
reason. Four more HIV diagnoses are coded for the illness they present with -- O98.7 in pregnancy,
A41.9 twice for the sepsis itself, L21.0 for the dermatitis -- which is correct.

Usage:
    python src/sampling/let_a_visit_be_coded_and_written_through.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, str] = {"main": "emr.json", "eval": "emr_eval.json"}

PASSAGES_STOPPING_SHORT = 2
OF_THIRTY_NINE_BARE_PREPOSITIONS = 39


class AsThePassageReads(NamedTuple):
    """One passage that stops short, or claims a result the visit before it took."""

    cohort: str
    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_PASSAGE_READS: Tuple[AsThePassageReads, ...] = (
    AsThePassageReads(
        "eval", "EV000023", 9, "plan",
        "Counsel the patient to avoid ibuprofen after;",
        "Counsel the patient to keep ibuprofen to single doses while she is in the first "
        "trimester and to avoid it entirely from twenty weeks' gestation;"),
    AsThePassageReads(
        "eval", "EV000006", 2, "plan",
        "4. Follow‑up:. If no improvement", "4. Follow‑up: if no improvement"),
    AsThePassageReads(
        "eval", "EV000148", 9, "objective",
        "Laboratory investigation shows a positive stool antigen for Helicobacter pylori and a "
        "full blood count that is within normal limits",
        "The stool antigen taken at the last visit was positive for Helicobacter pylori, and "
        "today's full blood count is within normal limits"),
    AsThePassageReads(
        "eval", "EV000148", 9, "assessment",
        "and now confirmed by a positive Helicobacter pylori stool antigen",
        "and confirmed by the positive Helicobacter pylori stool antigen taken at the last visit"),
)


class AsTheInjuryIsCoded(NamedTuple):
    """One visit coded for how the injury happened, with no code for the injury."""

    cohort: str
    mrn: str
    at: int
    code: str
    name: str


AS_THE_INJURY_IS_CODED: Tuple[AsTheInjuryIsCoded, ...] = (
    AsTheInjuryIsCoded("main", "PT000428", 19, "S52.5", "Closed distal radius fracture"),
)


def the_passage_settled(encounters: Sequence[Dict[str, Any]], row: AsThePassageReads) -> int:
    """Let one passage finish its own sentence, or credit the visit that took the result.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit, the field and the passage as it reads.

    Returns:
        1 if the passage moved, 0 if it was already settled.

    Raises:
        ValueError: If the visit, the field or the passage is not there to correct.
    """
    for encounter in encounters:
        if encounter["metadata"]["event_index"] != row.at:
            continue
        note = (encounter.get("note") or {}).get("note") or {}
        written = note.get(row.field)
        if not isinstance(written, str):
            msg = f"{row.mrn} visit {row.at} has no {row.field} to correct"
            raise ValueError(msg)
        if row.was not in written:
            if row.instead in written:
                return 0
            msg = f"{row.mrn} visit {row.at} {row.field} does not say {row.was!r}"
            raise ValueError(msg)
        note[row.field] = written.replace(row.was, row.instead)
        return 1
    msg = f"{row.mrn} has no visit {row.at}"
    raise ValueError(msg)


def the_injury_settled(encounters: Sequence[Dict[str, Any]], row: AsTheInjuryIsCoded) -> int:
    """Let one visit code the injury, leaving the fall as the secondary cause it is.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit and the injury its own note names.

    Returns:
        1 if the code was added, 0 if it was already there.

    Raises:
        ValueError: If the visit is not there to correct.
    """
    for encounter in encounters:
        if encounter["metadata"]["event_index"] != row.at:
            continue
        coded = encounter["metadata"].setdefault("diagnoses", [])
        if any(diagnosis.get("icd10_code") == row.code for diagnosis in coded):
            return 0
        coded.insert(0, {"name": row.name, "icd10_code": row.code})
        return 1
    msg = f"{row.mrn} has no visit {row.at}"
    raise ValueError(msg)


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let every visit in one cohort be coded and written through.

    Args:
        cohort: "main" or "eval".
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    emr_path = DATA_DIR / COHORT_FILES[cohort]
    emr = json.loads(emr_path.read_text())
    counted: Dict[str, int] = {}

    def tally(reason: str, how_many: int) -> None:
        counted[reason] = counted.get(reason, 0) + how_many

    for row in AS_THE_PASSAGE_READS:
        if row.cohort == cohort and row.mrn in emr:
            tally("a passage that stopped short of its own sentence",
                  the_passage_settled(emr[row.mrn], row))
    for row in AS_THE_INJURY_IS_CODED:
        if row.cohort == cohort and row.mrn in emr:
            tally("a visit coded for how the injury happened",
                  the_injury_settled(emr[row.mrn], row))
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let a visit be coded, and written, all the way through."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
