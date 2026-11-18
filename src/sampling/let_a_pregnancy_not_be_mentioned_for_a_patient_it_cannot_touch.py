"""Let a pregnancy not be mentioned for a patient it cannot touch.

A pregnancy is screened for, dosed around and ruled out in a woman of child-bearing age, and the corpus's
own demographic gate puts that age at ten to fifty-five. Some twenty-five strings say it of someone outside
it, and each is one template sentence that kept its pregnancy clause when the patient was drawn:

- A pyelonephritis, headache or diarrhoea template that has the history end "and she is not pregnant" or
  "any pregnancy-related concerns" was written for eight women of fifty-six to ninety-one: "Comfort is
  not pregnant" at eighty-three, "confirmed she is not pregnant" at sixty. Women of fifty-five and under on the
  visit day (EV000229 was fifty-three) are left; at the repo's own gate they are inside the window.
- A cystitis, a vomiting work-up and a vitamin A deficiency each wrote a pregnancy into a man's chart: "a
  non-pregnant adult male", "pregnancy, diabetic ketoacidosis and major electrolyte disturbance have been
  screened for", "pregnancy is not a concern", "no signs of ... pregnancy-related issues", and a vitamin
  A dose "lower if pregnancy were present".
- The vitamin A timeline highlight carries the same parenthetical, "(lower daily dosing if pregnant)", for
  every man whose deficiency it summarises, and the two briefs that quote it for PT000270 and PT000302
  carry it as well.

Each sentence says nothing that the rest of the visit needs. The history still denies the stones and the
fever, the assessment still names its causes, and the dose is still 200,000 IU on days 1, 2 and 14; the
clause is what leaves, and the sentence closes where it already closed. A man's vitamin A dose is not
the pregnant woman's, so removing the parenthetical states less, not something else. The women's
pregnancy clauses are left wherever the patient was of an age to be asked.

The note rows are held by their text, so a row whose sentence has gone reports nothing and none can be
applied twice. The vitamin A parenthetical is removed wherever a man's timeline or brief carries it.

Usage:
    python src/sampling/let_a_pregnancy_not_be_mentioned_for_a_patient_it_cannot_touch.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
PATIENT_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
SEED_FILES = {"train": "session_seeds.json", "eval": "session_seeds_eval.json"}
THE_CLAUSE_A_MAN_DOES_NOT_NEED = " (lower daily dosing if pregnant)"
MALE = "M"


class AsTheNoteReads(NamedTuple):
    """One sentence of a note that mentions a pregnancy it cannot, and what it says instead.

    Attributes:
        mrn: The patient's record number.
        event_index: The visit's `metadata.event_index`.
        section: The note section that holds the sentence.
        was: The text to replace, held exactly.
        instead: What the sentence reads once the pregnancy has gone.
    """

    mrn: str
    event_index: int
    section: str
    was: str
    instead: str


AS_THE_NOTE_READS: Dict[str, Tuple[AsTheNoteReads, ...]] = {
    "train": (
        AsTheNoteReads("PT000417", 22, "assessment",
                       "pregnancy, diabetic ketoacidosis and major electrolyte disturbance have been",
                       "diabetic ketoacidosis and major electrolyte disturbance have been"),
        AsTheNoteReads("PT000378", 9, "assessment",
                       "in a non‑pregnant adult male.", "in an adult male."),
        AsTheNoteReads("PT000302", 7, "assessment",
                       "involvement is present, and pregnancy is not a concern.",
                       "involvement is present."),
        AsTheNoteReads("PT000435", 12, "assessment",
                       "malabsorption or pregnancy‑related issues.", "malabsorption."),
        AsTheNoteReads("PT000435", 12, "plan",
                       " (lower dose would be used if pregnancy were present)", ""),
        AsTheNoteReads("PT000051", 27, "subjective",
                       "no known kidney stones, no recent travel, and she is not pregnant.",
                       "no known kidney stones and no recent travel."),
        AsTheNoteReads("PT000073", 20, "subjective",
                       "was noted and Comfort is not pregnant.", "was noted."),
        AsTheNoteReads("PT000134", 19, "subjective",
                       "known kidney stones and is not pregnant.", "known kidney stones."),
        AsTheNoteReads("PT000143", 5, "subjective",
                       "of renal calculi and confirms she is not pregnant.", "of renal calculi."),
        AsTheNoteReads("PT000197", 3, "subjective",
                       "nausea, vomiting, recent illness and confirmed she is not pregnant.",
                       "nausea, vomiting and recent illness."),
        AsTheNoteReads("PT000197", 3, "assessment",
                       "papilloedema, pregnancy or known immunosuppression",
                       "papilloedema or known immunosuppression"),
        AsTheNoteReads("PT000263", 6, "subjective",
                       "known kidney stones and is not pregnant.", "known kidney stones."),
        AsTheNoteReads("PT000399", 22, "subjective",
                       "confusion, bleeding, or any pregnancy-related concerns.",
                       "confusion or bleeding."),
        AsTheNoteReads("PT000112", 12, "subjective",
                       "history of kidney stones and she is not pregnant.", "history of kidney stones."),
    ),
    "eval": (),
}


def _the_event_at(events: List[Dict[str, Any]], row: AsTheNoteReads) -> Dict[str, Any]:
    """The visit a row names.

    Raises:
        ValueError: If the record has no such visit or its note has no such section.
    """
    for event in events:
        if (event.get("metadata") or {}).get("event_index") == row.event_index:
            if row.section in ((event.get("note") or {}).get("note") or {}):
                return event
    msg = f"No {row.section!r} in event {row.event_index} of {row.mrn}"
    raise ValueError(msg)


def the_pregnancy_left_out(event: Dict[str, Any], row: AsTheNoteReads) -> bool:
    """Write a note section without the pregnancy a row names, in place.

    Args:
        event: The visit, corrected in place.
        row: The text to replace and what it reads instead.

    Returns:
        Whether the section changed, which is `False` once the sentence has gone.
    """
    section = event["note"]["note"]
    text = str(section[row.section])
    if row.was not in text:
        return False
    section[row.section] = text.replace(row.was, row.instead, 1)
    return True


def the_clause_removed(node: Any) -> int:
    """Remove a man's vitamin A pregnancy parenthetical from every string under a node, in place.

    Args:
        node: A timeline, a segment or any nest of dicts and lists, rewritten in place.

    Returns:
        How many strings changed.
    """
    changed = 0
    items = node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else ()
    for key, child in list(items):
        if isinstance(child, str) and THE_CLAUSE_A_MAN_DOES_NOT_NEED in child:
            node[key] = child.replace(THE_CLAUSE_A_MAN_DOES_NOT_NEED, "")
            changed += 1
        else:
            changed += the_clause_removed(child)
    return changed


def _the_notes(cohort: str, dry_run: bool) -> int:
    """Leave the pregnancy out of one cohort's note sentences."""
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    changed = sum(the_pregnancy_left_out(_the_event_at(charts.get(row.mrn) or [], row), row)
                  for row in AS_THE_NOTE_READS[cohort])
    if changed and not dry_run:
        write(path, charts)
    return changed


def _the_men_of(cohort: str) -> List[str]:
    """The record numbers of one cohort's male patients."""
    return [patient["mrn_no"] for patient in read(DATA_DIR / PATIENT_FILES[cohort])
            if patient["sex"] == MALE]


def _the_timelines(cohort: str, dry_run: bool) -> int:
    """Drop the parenthetical from the men's timelines."""
    path = DATA_DIR / PATIENT_FILES[cohort]
    patients = read(path)
    changed = sum(the_clause_removed(patient["expected_event_timeline"])
                  for patient in patients if patient["sex"] == MALE)
    if changed and not dry_run:
        write(path, patients)
    return changed


def _the_briefs(cohort: str, dry_run: bool) -> int:
    """Drop the parenthetical from the briefs that quote a man's timeline."""
    path = DATA_DIR / SEED_FILES[cohort]
    seeds = read(path)
    men = set(_the_men_of(cohort))
    changed = sum(the_clause_removed(record) for mrn, record in seeds.items() if mrn in men)
    if changed and not dry_run:
        write(path, seeds)
    return changed


def main() -> None:
    """Let no note, timeline or brief mention a pregnancy for a patient it cannot touch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    report = {cohort: {"note sentences": _the_notes(cohort, arguments.dry_run),
                       "timeline strings": _the_timelines(cohort, arguments.dry_run),
                       "brief strings": _the_briefs(cohort, arguments.dry_run)}
              for cohort in CHART_FILES}
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
