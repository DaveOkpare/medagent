"""Let a fluid balance note read the balance beside it.

`let_a_fluid_balance_be_its_own_arithmetic` recomputed 427 balances from the four figures they are
made of and refused to touch the prose, because closing the arithmetic from that end would mean
inventing a measured loss. That refusal stands. What it leaves is the other half of the fault: of
1,040 rows whose note names the direction of the balance, 35 name the wrong one, and after the
recomputation the balance figure and the note are the only two things left disagreeing.

Two of the 35 are not claims about the balance. PT000418's visit 18 reads "Stool negative, no
extra losses", where the word is a test result, and EV000061's reads "Initial negative balance
targeted", which is an aim rather than a reading, and says in its own second clause that fluid
accumulated. Those stay.

The other 33 split by what the rest of the clause says.

Twenty read the direction and nothing else -- "Mild negative balance, monitor hydration" beside
+200, "Negative balance as renal function improves" beside +670, "Discharge day, fluid balance
positive" beside -300. The word takes the sign its own four figures make. Where the figure is
bigger than any the corpus calls mild, the magnitude word goes with it: of 341 rows that call a
balance mild or slight and agree with their own arithmetic, the median is 200 mL and the ninetieth
percentile 600, so +800 is a positive balance rather than a slight one.

Thirteen corroborate the direction they claim, with a clinical observation the ledger cannot
settle: an oedema resolving, a diuresis started, a weight down 1.5 kg, a diarrhoea ongoing. Those
notes keep the observation and lose the balance claim, because the observation is what was seen and
the balance is what was measured -- "Net negative as oedema resolves; IV rate tapered" becomes
"Oedema resolving; IV rate tapered". One of the thirteen runs the other way: PT000104's visit 3
reads "Positive balance, monitor for overload" beside -240, and keeps the monitoring without the
overload.

Every one of the 33 is addressed by its own patient, visit and row, because the phrasings are
shared: 55 rows read "slight negative balance" and most of them are right.

Usage:
    python src/sampling/let_a_fluid_balance_note_read_the_balance_beside_it.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
WHERE_THE_NOTE_IS = "notes"
WHAT_GOES_IN = ("oral_intake_ml", "intravenous_intake_ml")
WHAT_COMES_OUT = ("urine_output_ml", "other_losses_ml")
AS_A_DIRECTION_IS_NAMED = re.compile(r"\b(?:net\s+)?(negative|positive)\b", re.I)
# What the corpus itself calls a mild or slight balance: the ninetieth percentile of the 341 rows
# that use the word and agree with their own arithmetic.
THE_MOST_A_MILD_BALANCE_HOLDS = 600


class AsTheBalanceIsRead(NamedTuple):
    """One fluid balance row whose note names the direction its own four figures deny."""

    mrn: str
    at: int
    row: int
    was: str
    instead: str


AS_THE_BALANCE_IS_READ: Dict[str, Tuple[AsTheBalanceIsRead, ...]] = {
    "train": (
        # day 3, balance +100
        AsTheBalanceIsRead("PT000009", 16, 2,
                           "Net negative as oedema resolves; IV rate tapered.",
                           "Oedema resolving; IV rate tapered."),
        # day 4, balance +300
        AsTheBalanceIsRead("PT000009", 16, 3,
                           "Further net negative, approaching euvolaemia.",
                           "Approaching euvolaemia."),
        # day 5, balance +250
        AsTheBalanceIsRead("PT000034", 25, 4,
                           "Preparing for discharge; slight negative trend acceptable.",
                           "Preparing for discharge; slight positive trend acceptable."),
        # day 3, balance +100
        AsTheBalanceIsRead("PT000051", 14, 2,
                           "Net negative, patient euvolaemic.",
                           "Patient euvolaemic."),
        # day 2, balance +50
        AsTheBalanceIsRead("PT000111", 13, 1,
                           "Fluid balance trending negative, oral intake increased.",
                           "Fluid balance trending positive, oral intake increased."),
        # day 3, balance +670
        AsTheBalanceIsRead("PT000143", 11, 2,
                           "Negative balance as renal function improves.",
                           "Positive balance as renal function improves."),
        # day 5, balance -100
        AsTheBalanceIsRead("PT000220", 23, 4,
                           "Positive balance, ready for discharge.",
                           "Negative balance, ready for discharge."),
        # day 1, balance +200
        AsTheBalanceIsRead("PT000232", 3, 0,
                           "Mild negative balance, monitor hydration.",
                           "Mild positive balance, monitor hydration."),
        # day 6, balance +50
        AsTheBalanceIsRead("PT000258", 16, 5,
                           "Preparing for discharge; slight negative balance.",
                           "Preparing for discharge; slight positive balance."),
        # day 1, balance +1300
        AsTheBalanceIsRead("PT000294", 7, 0,
                           "Mild negative balance while on high‑flow oxygen; diuresis adequate.",
                           "On high‑flow oxygen; diuresis adequate."),
        # day 1, balance +800
        AsTheBalanceIsRead("PT000295", 12, 0,
                           "Slight negative balance, monitored.",
                           "Positive balance, monitored."),
        # day 1, balance +800
        AsTheBalanceIsRead("PT000342", 19, 0,
                           "Mild negative balance due to IV fluids.",
                           "Positive balance due to IV fluids."),
        # day 1, balance +900
        AsTheBalanceIsRead("PT000358", 8, 0,
                           "Initial rehydration, mild negative balance",
                           "Initial rehydration, positive balance"),
        # day 1, balance +3050
        AsTheBalanceIsRead("PT000364", 12, 0,
                           "Net negative; additional 500 ml isotonic saline ordered",
                           "Net positive; additional 500 ml isotonic saline ordered"),
        # day 5, balance +50
        AsTheBalanceIsRead("PT000413", 11, 4,
                           "Ready for discharge; net balance slightly negative but clinically stable.",
                           "Ready for discharge; net balance slightly positive but clinically stable."),
        # day 1, balance +300
        AsTheBalanceIsRead("PT000418", 6, 0,
                           "Mild negative balance, diarrhoea ongoing.",
                           "Diarrhoea ongoing."),
        # day 5, balance +150
        AsTheBalanceIsRead("PT000418", 16, 4,
                           "Slight negative balance, close monitoring before discharge.",
                           "Slight positive balance, close monitoring before discharge."),
        # day 1, balance +400
        AsTheBalanceIsRead("PT000461", 18, 0,
                           "Mild negative balance, monitor electrolytes",
                           "Mild positive balance, monitor electrolytes"),
        # day 1, balance +1300
        AsTheBalanceIsRead("PT000475", 29, 0,
                           "Net negative, weight down 1.5 kg.",
                           "Weight down 1.5 kg."),
        # day 1, balance +900
        AsTheBalanceIsRead("PT000274", 4, 0,
                           "Negative balance, monitor electrolytes.",
                           "Positive balance, monitor electrolytes."),
        # day 2, balance +800
        AsTheBalanceIsRead("PT000274", 4, 1,
                           "Improving intake, still slightly negative.",
                           "Improving intake, balance now positive."),
        # day 1, balance +800
        AsTheBalanceIsRead("PT000002", 1, 0,
                           "Mild negative balance, monitor closely.",
                           "Positive balance, monitor closely."),
        # day 3, balance +300
        AsTheBalanceIsRead("PT000104", 2, 2,
                           "Negative balance; oedema resolved.",
                           "Oedema resolved."),
        # day 1, balance -240
        AsTheBalanceIsRead("PT000104", 3, 0,
                           "Positive balance, monitor for overload.",
                           "Negative balance, monitor fluid status."),
        # day 1, balance +460
        AsTheBalanceIsRead("PT000788", 1, 0,
                           "Severe negative balance, ongoing diarrhoea",
                           "Ongoing diarrhoea"),
        # day 2, balance +100
        AsTheBalanceIsRead("PT000913", 1, 1,
                           "Diuretic effect, net negative balance.",
                           "Diuretic effect noted."),
        # day 1, balance +900
        AsTheBalanceIsRead("PT000944", 1, 0,
                           "Mild negative balance as fever persists.",
                           "Positive balance as fever persists."),
        # day 2, balance +700
        AsTheBalanceIsRead("PT001009", 1, 1,
                           "Reduced IV as oral intake improved; slight negative balance acceptable.",
                           "Reduced IV as oral intake improved."),
        # day 2, balance +700
        AsTheBalanceIsRead("PT001236", 1, 1,
                           "Improving urine output, still net negative.",
                           "Improving urine output."),
        # day 1, balance +700
        AsTheBalanceIsRead("PT001256", 1, 0,
                           "Diuresis started, net negative balance.",
                           "Diuresis started."),
        # day 6, balance +600
        AsTheBalanceIsRead("PT001360", 2, 5,
                           "Final day, slight negative balance as IV fluids weaned.",
                           "Final day, slight positive balance as IV fluids weaned."),
        # day 5, balance -300
        AsTheBalanceIsRead("PT001376", 1, 4,
                           "Discharge day, fluid balance positive.",
                           "Discharge day, fluid balance negative."),
    ),
    "eval": (
        # day 1, balance +300
        AsTheBalanceIsRead("EV000033", 1, 0,
                           "Mild negative balance, febrile.",
                           "Mild positive balance, febrile."),
    ),
}


def the_balance_of(row: Dict[str, Any]) -> float:
    """What one fluid balance row's own four figures make its balance.

    Args:
        row: One row of a visit's fluid balance chart.

    Returns:
        The millilitres in less the millilitres out, a blank figure counting as nothing.
    """
    return (sum(row.get(field) or 0 for field in WHAT_GOES_IN)
            - sum(row.get(field) or 0 for field in WHAT_COMES_OUT))


def the_direction_named_in(note: Any) -> Optional[str]:
    """The direction a fluid balance note names, or `None` where it names none."""
    found = AS_A_DIRECTION_IS_NAMED.search(str(note if note is not None else ""))
    return found.group(1).lower() if found else None


def it_denies_its_own_figures(row: Dict[str, Any]) -> bool:
    """Whether one row's note names the direction its own four figures deny.

    Args:
        row: One row of a visit's fluid balance chart.

    Returns:
        Whether the note reads negative on a positive balance, or positive on a negative one.
    """
    named = the_direction_named_in(row.get(WHERE_THE_NOTE_IS))
    balance = the_balance_of(row)
    if named is None or not balance:
        return False
    return (named == "negative") == (balance > 0)


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_row_at(event: Dict[str, Any], at: int) -> Dict[str, Any]:
    """One row of a visit's fluid balance chart, found by where it sits.

    Raises:
        ValueError: If the visit charts no row there.
    """
    rows = event.get("fluid_balance") or []
    if at >= len(rows):
        msg = f"visit charts no fluid balance row {at}"
        raise ValueError(msg)
    return rows[at]


def read_as_the_balance(event: Dict[str, Any], row: AsTheBalanceIsRead) -> bool:
    """Write one fluid balance note to the balance beside it, in place.

    Args:
        event: The visit whose fluid balance chart is rewritten in place.
        row: Where the row sits and the two readings of its note.

    Returns:
        Whether the note was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the row is gone, or its note reads neither way.
    """
    charted = the_row_at(event, row.row)
    written = charted.get(WHERE_THE_NOTE_IS)
    if written == row.instead:
        return False
    if written != row.was:
        msg = f"{row.mrn} visit {row.at} row {row.row} reads {written!r}, not {row.was!r}"
        raise ValueError(msg)
    charted[WHERE_THE_NOTE_IS] = row.instead
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's fluid balance notes read the balances beside them.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    chart = json.loads(path.read_text(encoding="utf-8"))
    written = 0
    for row in AS_THE_BALANCE_IS_READ[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        written += read_as_the_balance(event, row)
    if written and not dry_run:
        write(path, chart)
    return {"a note naming the direction its own figures deny": written} if written else {}


def main() -> None:
    """Let every fluid balance note read the balance beside it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
