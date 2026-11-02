"""Let a potassium replacement wait for the level that calls for it.

Insulin drives potassium into the cells, so a diabetic emergency depletes total-body potassium even
while the serum figure reads high. Replacement is therefore started once the serum level has fallen
below about five, not stopped once it has. Thirty-nine orders in this corpus say exactly that --
"20 mmol added to each litre of fluid once potassium below 5.5" -- and three say the reverse:

    PT000069    visit 16, a ketoacidosis at fourteen weeks' gestation, ordering potassium chloride
                "until serum K+ <5.0 mmol/L".
    PT000182    visit 16, a hyperosmolar hyperglycaemic state, "until K+ <5.0 mmol/L".
    PT000440    visit 15, a ketoacidosis, "until serum K <5.0 mmol/L".

Read as written, each tells the ward to keep giving potassium while the level is above five and to
stop when it comes down, which is the one thing a serum potassium of 5.8 forbids. All three plans
already say the opposite in prose -- PT000069's "start IV potassium chloride 20 mmol added to
fluids when serum K⁺ falls below 5", PT000440's "give once serum K+ falls below 5" -- so the order
is the side that is wrong and the record itself says what it should read.

PT000182's plan is the one that needs following too. It reads "Give potassium chloride 20 mEq IV
over 1 hour and repeat labs q4h" beside a serum potassium of 5.8, with no gate at all, and the
sentence after it sets the maintenance target of 4.0 to 5.0. The gate goes into the sentence that
gives the dose.

Three other visits give potassium beside a level of 5.5 or more and are left: PT000124, PT000406
and PT000369 all carry the gate in their plans and an "as needed" or "initial replacement" duration
that does not contradict it, and PT000428's is "as needed" with the level at exactly 5.5.

Usage:
    python src/sampling/let_a_potassium_replacement_wait_for_the_level_it_is_for.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, str] = {"main": "emr.json", "eval": "emr_eval.json"}

THE_DRUG = "potassium chloride"
# The level replacement waits for, written the way these records' own plans write it.
AS_THE_GATE_READS = "once serum K+ falls below 5.0 mmol/L"
ORDERS_SAYING_IT_THE_HOUSE_WAY = 39
ORDERS_SAYING_THE_REVERSE = 3
VISITS_GIVING_IT_AT_A_RAISED_LEVEL_AND_LEFT = 4


class AsTheDurationReads(NamedTuple):
    """One potassium order told to run until the level it waits for arrives."""

    cohort: str
    mrn: str
    at: int
    was: str


THE_ORDERS_THAT_WAIT: Tuple[AsTheDurationReads, ...] = (
    AsTheDurationReads("main", "PT000069", 16, "until serum K+ <5.0 mmol/L"),
    AsTheDurationReads("main", "PT000182", 16, "until K+ <5.0 mmol/L"),
    AsTheDurationReads("main", "PT000440", 15, "until serum K <5.0 mmol/L"),
)


class AsThePassageReads(NamedTuple):
    """One plan sentence that gives the dose without the gate its level needs."""

    cohort: str
    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_PASSAGE_READS: Tuple[AsThePassageReads, ...] = (
    AsThePassageReads(
        "main", "PT000182", 16, "plan",
        "Give potassium chloride 20 mEq IV over 1 hour and repeat labs q4h",
        "Give potassium chloride 20 mEq IV over 1 hour once serum K+ falls below "
        "5.0 mmol/L, and repeat labs q4h"),
)


def the_duration_settled(encounters: Sequence[Dict[str, Any]], row: AsTheDurationReads) -> int:
    """Let one potassium order wait for the level that calls for it.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit and the duration as it reads.

    Returns:
        1 if the duration moved, 0 if it already reads that way.
    """
    encounter = _the_visit(encounters, row.at)
    for order in (encounter or {}).get("medications") or ():
        if str(order.get("drug_name") or "").lower() != THE_DRUG:
            continue
        if order.get("duration") == AS_THE_GATE_READS:
            return 0
        if order.get("duration") != row.was:
            continue
        order["duration"] = AS_THE_GATE_READS
        return 1
    return 0


def the_passage_settled(encounters: Sequence[Dict[str, Any]], row: AsThePassageReads) -> int:
    """Put the gate into the sentence that gives the dose.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The sentence as it reads and as it should.

    Returns:
        1 if the sentence moved, 0 if it already reads that way.

    Raises:
        ValueError: If the field holds neither reading.
    """
    encounter = _the_visit(encounters, row.at)
    body = (encounter.get("note") or {}).get("note") or {} if encounter else {}
    written = body.get(row.field)
    if not isinstance(written, str):
        return 0
    if row.was not in written:
        if row.instead in written:
            return 0
        msg = f"{row.mrn} visit {row.at} [{row.field}] does not hold {row.was[:50]!r}"
        raise ValueError(msg)
    body[row.field] = written.replace(row.was, row.instead)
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

    def tally(reason: str, how_many: int) -> None:
        counted[reason] = counted.get(reason, 0) + how_many

    for row in THE_ORDERS_THAT_WAIT:
        if row.cohort == cohort and row.mrn in emr:
            tally("an order told to run until the level it waits for",
                  the_duration_settled(emr[row.mrn], row))
    for row in AS_THE_PASSAGE_READS:
        if row.cohort == cohort and row.mrn in emr:
            tally("a sentence giving the dose without its gate",
                  the_passage_settled(emr[row.mrn], row))
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let a potassium replacement wait for the level that calls for it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
