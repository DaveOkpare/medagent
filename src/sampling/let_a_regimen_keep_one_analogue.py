"""Let a regimen keep one nucleoside analogue, the way a programme dispenses one.

Six records order both lamivudine and emtricitabine across their visits. The two drugs are
interchangeable in a regimen -- that is why guidelines list them together -- but a patient's chart
does not alternate between them from visit to visit, because a programme dispenses whichever one its
pharmacy stocks and keeps dispensing it. Lamivudine is the majority in all six, by eleven visits to
one in PT000013 and fourteen to two in PT000296, so the ten emtricitabine visits take lamivudine.

The dose is not carried across. Emtricitabine is a flat 200 mg and lamivudine is dosed by the kidney,
so each of the ten takes the figure its own visit's filtration rate gives on the ladder
`let_a_dose_be_one_the_kidney_can_clear` uses -- all ten sit at fifty or above, where that ladder's
full 300 mg is what a working kidney takes, and seven of the ten already have a neighbouring visit
on exactly that. Ten passages recite the drug and follow it.

This is the analogue half of the regimen; `let_an_antiretroviral_anchor_switch_once` is the anchor
half, and the two are separate because they answer to different things. A programme switches the
anchor on a date, for everybody; the analogue follows what the pharmacy has, and the backbone's other
half -- tenofovir against abacavir -- follows the filtration rate.

Usage:
    python src/sampling/let_a_regimen_keep_one_analogue.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_a_dose_be_one_the_kidney_can_clear import A_GAP

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, Tuple[str, str]] = {"main": ("patients.json", "emr.json"),
                                            "eval": ("patient_eval.json", "emr_eval.json")}

THE_OTHER_ANALOGUE = "Emtricitabine"
A_DOSE_OF_THE_OTHER_ANALOGUE = 200.0
THE_ANALOGUE_THE_PROGRAMME_STOCKS = "Lamivudine"
# All ten visits sit at a filtration rate of fifty or above, where the ladder's full dose applies.
A_WORKING_KIDNEYS_DOSE = 300.0

RECORDS_ORDERING_BOTH = 6
VISITS_THAT_MOVE = 10


class AVisitOnTheOtherAnalogue(NamedTuple):
    """One visit whose analogue is the minority one in its own record."""

    cohort: str
    mrn: str
    at: int


THE_VISITS_ON_THE_OTHER_ANALOGUE: Tuple[AVisitOnTheOtherAnalogue, ...] = (
    AVisitOnTheOtherAnalogue("main", "PT000013", 4),
    AVisitOnTheOtherAnalogue("main", "PT000054", 2),
    AVisitOnTheOtherAnalogue("main", "PT000054", 3),
    AVisitOnTheOtherAnalogue("main", "PT000223", 2),
    AVisitOnTheOtherAnalogue("main", "PT000223", 7),
    AVisitOnTheOtherAnalogue("main", "PT000223", 9),
    AVisitOnTheOtherAnalogue("main", "PT000294", 5),
    AVisitOnTheOtherAnalogue("main", "PT000296", 1),
    AVisitOnTheOtherAnalogue("main", "PT000296", 2),
    AVisitOnTheOtherAnalogue("main", "PT000718", 2),
)

AS_THE_ANALOGUE_IS_DOSED = re.compile(
    rf"\b({THE_OTHER_ANALOGUE})({A_GAP}+){A_DOSE_OF_THE_OTHER_ANALOGUE:g}({A_GAP}*)mg\b",
    re.IGNORECASE)
AS_THE_ANALOGUE_IS_NAMED = re.compile(rf"\b{THE_OTHER_ANALOGUE}\b", re.IGNORECASE)


def the_analogue_named(written: str) -> str:
    """The stocked analogue's name, written the way the name it replaces was.

    Args:
        written: The name as the passage wrote it.

    Returns:
        The replacement, capitalised if the name it replaces was.
    """
    return THE_ANALOGUE_THE_PROGRAMME_STOCKS if written[:1].isupper() \
        else THE_ANALOGUE_THE_PROGRAMME_STOCKS.lower()


def the_passage_renamed(written: str) -> str:
    """One passage with the other analogue, and its flat dose, brought to the stocked one.

    The dosed form runs before the bare name so a 200 mg is not left beside lamivudine, and both are
    matched across `A_GAP` because this corpus writes a narrow no-break space before a unit.

    Args:
        written: The passage.

    Returns:
        The passage naming the stocked analogue at the dose a working kidney takes.
    """
    settled = AS_THE_ANALOGUE_IS_DOSED.sub(
        lambda found: (f"{the_analogue_named(found.group(1))}{found.group(2)}"
                       f"{A_WORKING_KIDNEYS_DOSE:g}{found.group(3)}mg"), written)
    return AS_THE_ANALOGUE_IS_NAMED.sub(
        lambda found: the_analogue_named(found.group(0)), settled)


def the_order_settled(encounter: Dict[str, Any]) -> int:
    """Give one visit the analogue its record dispenses, at the dose its kidney allows.

    Args:
        encounter: The visit, edited in place.

    Returns:
        1 if an order moved, 0 if it already reads that way.
    """
    for order in encounter.get("medications") or ():
        if str(order.get("drug_name") or "").lower() != THE_OTHER_ANALOGUE.lower():
            continue
        order["drug_name"] = THE_ANALOGUE_THE_PROGRAMME_STOCKS
        order["dosage"] = A_WORKING_KIDNEYS_DOSE
        return 1
    return 0


def the_prose_settled(encounter: Dict[str, Any]) -> int:
    """Let every passage of one visit name the analogue it now gives.

    Args:
        encounter: The visit, edited in place.

    Returns:
        How many passages moved.
    """
    body = (encounter.get("note") or {}).get("note") or {}
    settled = 0
    for field, written in list(body.items()):
        if not isinstance(written, str):
            continue
        moved = the_passage_renamed(written)
        if moved != written:
            body[field] = moved
            settled += 1
    return settled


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
    _, emr_file = COHORT_FILES[cohort]
    emr_path = DATA_DIR / emr_file
    emr = json.loads(emr_path.read_text())
    counted: Dict[str, int] = {}

    def tally(reason: str, how_many: int) -> None:
        counted[reason] = counted.get(reason, 0) + how_many

    for visit in THE_VISITS_ON_THE_OTHER_ANALOGUE:
        if visit.cohort != cohort or visit.mrn not in emr:
            continue
        encounter = _the_visit(emr[visit.mrn], visit.at)
        if encounter is None:
            continue
        tally("an analogue its own record does not dispense", the_order_settled(encounter))
        tally("a passage naming the other analogue", the_prose_settled(encounter))
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let a regimen keep one nucleoside analogue."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
