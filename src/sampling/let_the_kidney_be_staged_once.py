"""Stage a kidney once, and in one place.

A visit states the stage of a chronic kidney disease in three places: the name of the diagnosis it
codes, the WHO code beside that name, and the note's own prose. The three disagree.

A hundred and twelve coded diagnoses carry a code for a stage their own name denies -- "Chronic
kidney disease, stage 5" filed as N18.3, "stage 2 (mildly decreased)" filed as N18.3 -- almost all
of them a record whose code stayed where the first visit left it while the name followed the
filtration rate down. The name is the considered half: it is what a reader sees, it says the same
thing as the rate beneath it, and it carries its own gloss ("mildly decreased", "severe"). So the
code is written from the name.

Eleven passages in five records name a stage better than the stage the record has already reached:
a note recalling "CKD stage 4" two visits after the record staged the kidney at 5, a background
line calling it stage 3 where stage 4 is on file. Chronic kidney disease is months of lost
filtration and does not reverse, which is what `hold_the_kidney_to_its_stage` holds the figures to;
these are the same fault in words. Each is raised to the worst stage the record had reached before
that visit. One named diagnosis does the same and is raised with them.

A stage named before the record has staged anything is left alone, and so is a stage that worsens:
only a kidney getting better is a fault.

Usage:
    python src/sampling/let_the_kidney_be_staged_once.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": "emr.json", "eval": "emr_eval.json"}

# What the WHO code for each stage of chronic kidney disease is.
THE_CODE_FOR_EACH_STAGE = {1: "N18.1", 2: "N18.2", 3: "N18.3", 4: "N18.4", 5: "N18.5"}
A_STAGED_KIDNEY_IS_CODED = frozenset(THE_CODE_FOR_EACH_STAGE.values())
# The stage a diagnosis names, in a name that is about a kidney.
A_NAME_STATES_THE_STAGE = re.compile(r"stage\s*([1-5])\b", re.I)
IT_IS_ABOUT_A_KIDNEY = re.compile(r"kidney|renal|CKD", re.I)
# The stage a note states in prose, where it says which disease it is staging. The notes write it
# with the disease first and with the stage first, and join a word to a figure with a narrow
# no-break space as readily as with an ordinary one.
A_SPACE = r"[\s\u202f\u00a0]*"
THE_WAYS_A_PASSAGE_STATES_IT = (
    re.compile(r"(?P<opens>(?:CKD|chronic kidney disease)[^.;\n]{0,40}?stage" + A_SPACE
               + r")(?P<stage>[1-5])(?P<closes>\b)", re.I),
    re.compile(r"(?P<opens>stage" + A_SPACE + r")(?P<stage>[1-5])"
               r"(?P<closes>\s+(?:CKD|chronic kidney disease))", re.I),
)
# A note stating the filtration rate or the creatinine beside a stage. There the figure is what the
# stage has to agree with, and raising the word alone would leave the two contradicting each other
# in a single breath -- "CKD stage 5 with eGFR ~55". Whole notes are passed over for it rather than
# single clauses, because a note arguing a stage from a rate argues it throughout. Two records do
# this: PT000051 recovers from an acute injury to a rate of 47 and is right to call that stage 3,
# and PT000054 states a rate of 55 three visits into a kidney failure, which is a figure to correct
# by hand against the record's own, not a word to raise.
A_RATE_IS_STATED_BESIDE_IT = re.compile(r"eGFR|mL/min|creatinine", re.I)
ONE_CLAUSE_AT_A_TIME = re.compile(r"(?<=[.;])(\s+)")


def the_stage_named_in(name: str) -> Optional[int]:
    """The stage a diagnosis's name states, where the name is about a kidney.

    Args:
        name: The diagnosis as the visit codes it.

    Returns:
        The stage, or `None` where the name states none.
    """
    if not IT_IS_ABOUT_A_KIDNEY.search(name):
        return None
    said = A_NAME_STATES_THE_STAGE.search(name)
    return int(said.group(1)) if said else None


def the_codes_written_from_their_names(encounters: Sequence[Dict[str, Any]]) -> int:
    """Put every staged kidney's code to the stage its own name states, in place.

    Args:
        encounters: One record's visits, corrected in place.

    Returns:
        How many codes changed.
    """
    changed = 0
    for encounter in encounters:
        for diagnosis in encounter["metadata"].get("diagnoses") or ():
            stage = the_stage_named_in(str(diagnosis.get("name") or ""))
            if stage is None or diagnosis.get("icd10_code") not in A_STAGED_KIDNEY_IS_CODED:
                continue
            if diagnosis["icd10_code"] != THE_CODE_FOR_EACH_STAGE[stage]:
                diagnosis["icd10_code"] = THE_CODE_FOR_EACH_STAGE[stage]
                changed += 1
    return changed


def _the_stage_reached_in(encounter: Dict[str, Any]) -> int:
    """The worst stage one visit names, in a diagnosis or in its note."""
    reached = 0
    for diagnosis in encounter["metadata"].get("diagnoses") or ():
        reached = max(reached, the_stage_named_in(str(diagnosis.get("name") or "")) or 0)
    for written in ((encounter.get("note") or {}).get("note") or {}).values():
        if isinstance(written, str):
            for states_it in THE_WAYS_A_PASSAGE_STATES_IT:
                for said in states_it.finditer(written):
                    reached = max(reached, int(said.group("stage")))
    return reached


def _raised_to(written: str, worst: int) -> str:
    """One passage with every stage it names below `worst` raised to it.

    The caller passes over a note that argues a stage from a figure, so this only has to raise the
    words it is given.
    """
    raised = written
    for states_it in THE_WAYS_A_PASSAGE_STATES_IT:
        raised = states_it.sub(
            lambda said: (said.group("opens") + str(worst) + said.group("closes")
                          if int(said.group("stage")) < worst else said.group(0)), raised)
    return raised


def _it_argues_the_stage_from_a_figure(body: Dict[str, Any]) -> bool:
    """Whether one note states a filtration rate or a creatinine in the same clause as a stage."""
    for written in body.values():
        if not isinstance(written, str):
            continue
        for clause in ONE_CLAUSE_AT_A_TIME.split(written):
            if not A_RATE_IS_STATED_BESIDE_IT.search(clause):
                continue
            if any(states_it.search(clause) for states_it in THE_WAYS_A_PASSAGE_STATES_IT):
                return True
    return False


def the_stage_never_improving(encounters: Sequence[Dict[str, Any]]) -> int:
    """Raise every stage a record states below the stage it had reached, in place.

    Args:
        encounters: One record's visits, corrected in place.

    Returns:
        How many names and passages changed.
    """
    changed, worst = 0, 0
    for encounter in sorted(encounters, key=lambda one: one["metadata"].get("event_index") or 0):
        if worst:
            for diagnosis in encounter["metadata"].get("diagnoses") or ():
                name = str(diagnosis.get("name") or "")
                stage = the_stage_named_in(name)
                if stage is not None and stage < worst:
                    diagnosis["name"] = A_NAME_STATES_THE_STAGE.sub(f"stage {worst}", name, count=1)
                    diagnosis["icd10_code"] = THE_CODE_FOR_EACH_STAGE[worst]
                    changed += 1
            body = (encounter.get("note") or {}).get("note") or {}
            if not _it_argues_the_stage_from_a_figure(body):
                for field, written in list(body.items()):
                    if not isinstance(written, str):
                        continue
                    raised = _raised_to(written, worst)
                    if raised != written:
                        body[field] = raised
                        changed += 1
        worst = max(worst, _the_stage_reached_in(encounter))
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's staging."""
    path = DATA_DIR / COHORT_FILES[cohort]
    records: Dict[str, List[Dict[str, Any]]] = json.loads(path.read_text(encoding="utf-8"))
    counted = {"a code written from the stage its name states":
               sum(the_codes_written_from_their_names(one) for one in records.values()),
               "a stage raised to the one the record had reached":
               sum(the_stage_never_improving(one) for one in records.values())}
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(path, records)
    return counted


def main() -> None:
    """Let the kidney be staged once."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
