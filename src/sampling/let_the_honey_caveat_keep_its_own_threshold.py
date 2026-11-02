"""Let the caveat on honey keep the threshold it is a caveat about.

Honey carries one age restriction: it is not given under twelve months, because of infant
botulism. Ninety-eight notes mention honey and most of them say so correctly -- "honey for cough
(in patients >1 year)", "(age > 1 year)", "Honey is not appropriate for an infant under 1 year".
Eleven do not, and they fail in two opposite directions.

**Nine plans state the patient's own age as the threshold.** A thirty-five-year-old is told he may
have honey "if >36 year old", a fifty-seven-year-old "if over 58 year old", a sixty-three-year-old
"if >64 year old", and an eleven-year-old that "a spoonful of honey may be given as he is >12 years
old". In every one the figure is the patient's own age rounded, so the caveat says the patient
qualifies because they are as old as they are, which is not a caveat about anything. Each takes the
one year the restriction is actually about, in the wording its own plan already uses.

**Two plans give honey to an infant on the ground that the infant is over a year old.** PT000340's
visit 4 is at ten and a half months and its plan reads "honey for cough (child >1 year)";
EV000187's visit 2 is at five months and reads "honey may be given for cough as the child is >1
year old". Both are false about their own patient and both recommend the one thing the restriction
forbids, so neither keeps the recommendation. They take the statement this corpus already makes for
an infant, which EV000087's plan writes as "Honey is not appropriate for an infant under 1 year".

Two notes that look like the same fault are not. PT000100's visit 2, at two months, reads "offer
age-appropriate honey only if >1 year old (not applicable now)", which is the restriction stated
and then applied. EV000087's visit 1, at a week old, states it outright. Both are left.

Usage:
    python src/sampling/let_the_honey_caveat_keep_its_own_threshold.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_epilepsy_record_be_epilepsy_throughout import the_one_span

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, str] = {"main": "emr.json", "eval": "emr_eval.json"}

WHERE_THE_PLAN_IS = "plan"
# The age the restriction is about, which is the only figure a caveat on honey can carry.
WHEN_HONEY_BECOMES_SAFE_IN_MONTHS = 12
NOTES_MENTIONING_HONEY = 98
CAVEATS_STATING_THE_PATIENTS_OWN_AGE = 9
PLANS_GIVING_IT_TO_AN_INFANT = 2


class AsTheCaveatReads(NamedTuple):
    """One plan whose caveat on honey carries a figure that is not the restriction's."""

    cohort: str
    mrn: str
    at: int
    was: str
    instead: str


AS_THE_CAVEAT_READS: Tuple[AsTheCaveatReads, ...] = (
    AsTheCaveatReads("main", "PT000147", 1,
                     "honey for cough (if >36 year old)",
                     "honey for cough (if >1 year old)"),
    AsTheCaveatReads("main", "PT000218", 7,
                     "a spoonful of honey may be given as he is >12 years old",
                     "a spoonful of honey may be given as he is over one year old"),
    AsTheCaveatReads("main", "PT000377", 17,
                     "honey for cough (if over 58 year old)",
                     "honey for cough (if over one year old)"),
    AsTheCaveatReads("main", "PT000407", 16,
                     "honey may be taken for cough as patient is >22 year old",
                     "honey may be taken for cough as the patient is over one year old"),
    AsTheCaveatReads("eval", "EV000119", 3,
                     "honey for cough (if >64 year old)",
                     "honey for cough (if >1 year old)"),
    AsTheCaveatReads("eval", "EV000131", 7,
                     "honey for cough (if >48 year old)",
                     "honey for cough (if >1 year old)"),
    AsTheCaveatReads("eval", "EV000148", 27,
                     "honey for cough if over 45 year old",
                     "honey for cough if over one year old"),
    AsTheCaveatReads("eval", "EV000164", 6,
                     "honey (if >78 year old) for cough relief",
                     "honey (if >1 year old) for cough relief"),
    AsTheCaveatReads("eval", "EV000216", 5,
                     "honey for cough (if >48 year old)",
                     "honey for cough (if >1 year old)"),
)

# The two plans that recommend honey to a patient the restriction covers.
AS_AN_INFANTS_PLAN_READS: Tuple[AsTheCaveatReads, ...] = (
    AsTheCaveatReads("main", "PT000340", 4,
                     "paracetamol for fever/discomfort, honey for cough (child >1 year)",
                     "paracetamol for fever/discomfort; honey is not appropriate for an infant "
                     "under 1 year"),
    AsTheCaveatReads("eval", "EV000187", 2,
                     "honey may be given for cough as the child is >1 year old",
                     "honey is not appropriate for the cough as the child is under 1 year old"),
)


def the_caveat_settled(encounters: Sequence[Dict[str, Any]], row: AsTheCaveatReads) -> int:
    """Give one plan's caveat the threshold the restriction on honey is about.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The clause as it reads and as it should.

    Returns:
        1 if the clause moved, 0 if it already reads that way.

    Raises:
        ValueError: If the plan holds neither clause, or holds the old one more than once.
    """
    encounter = _the_visit(encounters, row.at)
    body = (encounter.get("note") or {}).get("note") or {} if encounter else {}
    written = body.get(WHERE_THE_PLAN_IS)
    if not isinstance(written, str) or row.instead in written:
        return 0
    start, end = the_one_span(written, row.was, f"{row.mrn} visit {row.at}")
    body[WHERE_THE_PLAN_IS] = written[:start] + row.instead + written[end:]
    return 1


def _the_visit(encounters: Sequence[Dict[str, Any]], at: int) -> Optional[Dict[str, Any]]:
    """The encounter at one event index.

    Args:
        encounters: The record's whole chart.
        at: The event index.

    Returns:
        The encounter, or `None` when the record does not hold it.
    """
    return next((one for one in encounters
                 if (one.get("metadata") or {}).get("event_index") == at), None)


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort.

    Args:
        cohort: "main" or "eval".
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    emr_path = DATA_DIR / COHORT_FILES[cohort]
    emr = json.loads(emr_path.read_text())
    counted: Dict[str, int] = {}

    def tally(reason: str, rows: Tuple[AsTheCaveatReads, ...]) -> None:
        moved = sum(the_caveat_settled(emr[row.mrn], row) for row in rows
                    if row.cohort == cohort and row.mrn in emr)
        if moved:
            counted[reason] = moved

    tally("a caveat stating the patient's own age", AS_THE_CAVEAT_READS)
    tally("honey recommended to an infant", AS_AN_INFANTS_PLAN_READS)
    if counted and not dry_run:
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let the caveat on honey keep the threshold it is a caveat about."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
