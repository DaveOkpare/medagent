"""Let a fluid balance be the arithmetic of the four figures beside it.

A fluid balance row carries an oral intake, an intravenous intake, a urine output, an other-losses
figure and a balance. The balance is the sum of the first two less the last two, and the corpus
settles that on its own: of 1,236 charts with more than one readable row, 1,037 satisfy it on every
row and another 119 on every row but one. Not one is cumulative -- running the totals forward
matches no chart at all -- so there is a single convention and 427 rows of 7,821 break it.

A row may leave its other-losses figure out, and 1,910 do. Blank means nothing was lost: 1,834 of
them compute their balance that way, so the other 76 are read the same and are part of the 427.

Some of the breaks are plainly arithmetic. PT000020's day 1 reads 1,000 mL in and 500 mL out with a
balance of -500, which is +500 with the sign turned round; its day 5 reads 1,000 in and 1,000 out
with a balance of 2,000. So the balance is recomputed from its own four figures, which is arithmetic
rather than imputation, and nothing in the corpus quotes a balance figure in prose.

What is deliberately not done is the other direction. Sixteen rows carry a note whose direction
word disagrees with the recomputed figure -- "Negative balance as renal function improves" beside
components that sum to +670 -- and closing the arithmetic from that end would mean inventing a
measured loss. Three of the sixteen would need a negative other-losses figure, which cannot exist.
And the direction words describe the patient rather than the ledger: PT000272's "Dehydrated,
restrained, minimal oral intake" sits on a day with 500 mL of fluid in and 200 mL of urine out,
which is a positive balance in a dehydrated patient. Those sixteen notes are reported rather than
rewritten; PT000143's would need 830 mL of unexplained losses in an admission for a somatic symptom
disorder, which is not a measurement anybody took.

Usage:
    python src/sampling/let_a_fluid_balance_be_its_own_arithmetic.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
WHERE_THE_BALANCE_IS = "balance_ml"
WHAT_GOES_IN = ("oral_intake_ml", "intravenous_intake_ml")
WHAT_COMES_OUT = ("urine_output_ml",)
# The one figure a row may leave out. 1,834 rows leave it blank and compute their balance as
# though nothing was lost, which is what blank means; 1,910 leave it blank in all.
WHAT_MAY_BE_NOTHING = "other_losses_ml"
A_FIGURE = re.compile(r"-?\d+(?:\.\d+)?")
# Half a millilitre, which is below anything a fluid chart records.
CLOSE_ENOUGH = 0.5


def the_figure_in(written: Any) -> Optional[float]:
    """The number in a recorded figure, or `None` where it holds none."""
    found = A_FIGURE.search(str(written if written is not None else ""))
    return float(found.group(0)) if found else None


def the_balance_of(row: Dict[str, Any]) -> Optional[float]:
    """What one row's four figures make its balance, or `None` where one cannot be read.

    Args:
        row: One fluid balance row.

    Returns:
        The intake less the output.
    """
    read = [the_figure_in(row.get(field)) for field in WHAT_GOES_IN + WHAT_COMES_OUT]
    if any(figure is None for figure in read):
        return None
    went_in, came_out = read[:len(WHAT_GOES_IN)], read[len(WHAT_GOES_IN):]
    return sum(went_in) - sum(came_out) - (the_figure_in(row.get(WHAT_MAY_BE_NOTHING)) or 0.0)


def it_is_its_own_arithmetic(row: Dict[str, Any]) -> bool:
    """Whether a row's balance is already what its own four figures make it."""
    made = the_balance_of(row)
    written = the_figure_in(row.get(WHERE_THE_BALANCE_IS))
    return made is None or written is None or abs(made - written) <= CLOSE_ENOUGH


def the_rows_that_are_not_their_own_arithmetic(event: Dict[str, Any]) -> Tuple[int, ...]:
    """The positions of one visit's fluid balance rows whose balance is not their own sum."""
    return tuple(position for position, row in enumerate(event.get("fluid_balance") or [])
                 if not it_is_its_own_arithmetic(row))


def balanced(event: Dict[str, Any]) -> int:
    """Recompute every fluid balance row of one visit from its own figures, in place.

    Args:
        event: The visit whose fluid balance is rewritten in place.

    Returns:
        How many rows were recomputed.
    """
    rewritten = 0
    for position in the_rows_that_are_not_their_own_arithmetic(event):
        row = event["fluid_balance"][position]
        made = the_balance_of(row)
        row[WHERE_THE_BALANCE_IS] = int(made) if made == int(made) else made
        rewritten += 1
    return rewritten


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Make every fluid balance in one cohort the arithmetic of its own figures."""
    path = DATA_DIR / CHART_FILES[cohort]
    chart = json.loads(path.read_text(encoding="utf-8"))
    rewritten = sum(balanced(event) for events in chart.values() for event in events)
    if rewritten and not dry_run:
        write(path, chart)
    return {"a balance that was not its own arithmetic": rewritten} if rewritten else {}


def main() -> None:
    """Let every fluid balance be the arithmetic of the four figures beside it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
