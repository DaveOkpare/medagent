"""Describe each patient's illness as it interrupts the day that patient actually has.

Two clauses of every brief come from the patient's working life: what the illness is costing them,
and what made them ask today. `presentation_axes.work_life_of` decides which working life that is
from the occupation, and both clauses are literals from that working life's own pool.

A thousand five hundred briefs quote a pool the patient does not belong to. A bank teller, a
software developer, a lawyer and an architect are told their cooking and washing are piling up on
somebody else; a marketing manager has missed two market days and is losing money at the stall.
Most of it comes from the classifier: "marketing" contains "market", and every job it recognised no
word for fell through to running a household. The classifier now reads those jobs; this pass brings
the briefs written under the old reading to the pool the patient belongs to.

The pools are parallel -- four costs and three prompts each, in the same order for every working
life -- so a clause is carried across at its own position. The office worker who had missed two
market days has been signing off work early all week instead: the same place in the brief, the same
kind of fact, in the life the record gives them. Nothing else in the brief is read or touched.

What this does not touch: the constraints a patient volunteers when an appointment is proposed come
from the same working life and are wrong on the same records, but each one also decides which slots
a stored booking was allowed to use. Rewriting them means renegotiating the booking, which belongs
to a pass of its own.

Usage:
    python src/sampling/let_the_day_the_illness_interrupts_be_theirs.py [--dry-run]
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
from data.presentation_axes import COST_OF_IT, WorkLife, _PROMPTED_BY_WORK_LIFE, work_life_of

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json")}

# The clause pools that answer to the patient's working life, each one parallel across every
# working life, so a clause can be carried from one life to another at its own position.
THE_POOLS_A_WORKING_LIFE_DECIDES: Tuple[Dict[WorkLife, Tuple[str, ...]], ...] = (
    COST_OF_IT, _PROMPTED_BY_WORK_LIFE)
THE_BRIEF = "details"
# One clause in the pools names a weekday -- a tradesman's job starting on Monday -- and a brief
# that names a day its own clock contradicts is a fault of its own. Where the clause at a position
# names the wrong day, the next clause in the same pool is taken instead.
A_WEEKDAY = re.compile(r"\b(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day\b")


def the_clause_at(clauses: Tuple[str, ...], where: int, stamped: str) -> str:
    """The clause at a position, moved on where it names a weekday the sitting contradicts.

    Args:
        clauses: One working life's clauses.
        where: The position the clause being replaced held.
        stamped: The weekday the sitting is stamped with, or the empty string.

    Returns:
        A clause from this working life's own pool.
    """
    for step in range(len(clauses)):
        clause = clauses[(where + step) % len(clauses)]
        named = set(A_WEEKDAY.findall(clause))
        if not named or (stamped and named == {stamped}):
            return clause
    return clauses[where % len(clauses)]


def the_clause_in_their_own_life(pool: Dict[WorkLife, Tuple[str, ...]], written: str,
                                 theirs: WorkLife, stamped: str = "") -> str:
    """One brief with any clause from another working life's pool carried across to this one.

    Args:
        pool: One pool of clauses, keyed by working life.
        written: The brief as it stands.
        theirs: The working life the patient's occupation gives them.
        stamped: The weekday the sitting is stamped with, where it has one.

    Returns:
        The brief, unchanged where every clause already belongs to this patient.
    """
    mine = pool.get(theirs)
    if not mine:
        return written
    for life, clauses in pool.items():
        if life is theirs:
            continue
        for where, clause in enumerate(clauses):
            if clause in written:
                written = written.replace(clause, the_clause_at(mine, where, stamped))
    return written


def the_briefs_in_their_own_life(record: Dict[str, Any], patient: Dict[str, Any]) -> int:
    """Bring one patient's briefs to the working life their occupation gives them, in place.

    Args:
        record: The patient's conversations, corrected in place.
        patient: The patient's biodata, read for occupation and age.

    Returns:
        How many briefs changed.
    """
    theirs = work_life_of(patient.get("occupation") or "", float(patient.get("age") or 0))
    changed = 0
    for session in record.get("sessions") or ():
        for segment in session.get("segments") or ():
            written = segment.get(THE_BRIEF)
            if not isinstance(written, str):
                continue
            stamped = str((segment.get("when") or {}).get("weekday") or "")
            settled = written
            for pool in THE_POOLS_A_WORKING_LIFE_DECIDES:
                settled = the_clause_in_their_own_life(pool, settled, theirs, stamped)
            if settled != written:
                segment[THE_BRIEF] = settled
                changed += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's briefs."""
    patients_file, seeds_file = COHORT_FILES[cohort]
    path = DATA_DIR / seeds_file
    seeds = json.loads(path.read_text(encoding="utf-8"))
    patients = {patient["mrn_no"]: patient for patient in
                json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))}
    how_many = sum(the_briefs_in_their_own_life(record, patients[mrn])
                   for mrn, record in seeds.items() if mrn in patients)
    if how_many and not dry_run:
        write(path, seeds)
    return {"a brief describing the day this patient has": how_many} if how_many else {}


def main() -> None:
    """Let the day the illness interrupts be theirs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
