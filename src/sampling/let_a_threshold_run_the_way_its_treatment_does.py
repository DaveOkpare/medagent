"""Turn every replacement threshold the way the treatment it gates actually runs.

A plan that gates a treatment on a figure says which way the figure has to move. Six plans say it
backwards, and each is denied by the potassium its own visit measured.

Three are the diabetic ketoacidosis hold read inside out. PT000020's plan adds twenty
milliequivalents of potassium chloride to each litre of fluid "once serum K+ >5.0 mmol/L" and in
the same sentence aims "to keep K+ 4.0-5.0"; PT000369's begins a bolus "once serum K+ >5.0" and
then an infusion "to keep K+ 4.0-5.0"; PT000124's replaces "once serum K+ >5.5". Potassium is
held in ketoacidosis while the serum level is high and given once it comes down, which is what
each sentence's own aim says and what the same plans say elsewhere -- "serum K+ <5.0 mmol/L" in
PT000321's. So the comparator turns, and nothing else moves.

Two gate the treatment on the recovery it is meant to produce. PT000210's plan replaces potassium
"once the serum potassium rises above 3.5 mmol/L" beside a measured potassium of 3.0, and
EV000058's "once serum K rises above 3.0" beside 2.8: each would start replacing only after the
replacement had already worked. One word carries them -- replaced *until* it rises -- which keeps
the sentence, its bolus and its infusion exactly as written.

The sixth gates it on the deficiency being over. PT000209's plan considers oral potassium "once
potassium >3.5 mmol/L" in a patient whose potassium is 3.2, so the supplement is the thing the
threshold rules out. It reads as what it is: while the potassium remains below 3.5.

PT000210's order moves with its sentence. The plan names a twenty-milliequivalent bolus and the
order beside it reads 1000 mg of potassium chloride, which is 13.4; twenty milliequivalents is the
1500 mg four other records in this corpus write for it, and PT000057's own note states the
conversion -- "potassium chloride 20 mEq (~1560 mg)".

Four more plans read the same way and are right. "Add 20 mmol of KCl to each litre once serum K+
>3.3 mmol/L" is the published protocol's own middle band, where insulin is held below 3.3 and
potassium goes into the fluid above it; two plans say that. PT000093's "once serum K+ <=4 mmol/L
and urine output >0.5 mL/kg/h" and PT000321's "once glucose >200 mg/dL and serum K+ <5.0" each put
the rising comparator on the figure it belongs to.

Usage:
    python src/sampling/let_a_threshold_run_the_way_its_treatment_does.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
# The narrow no-break space this corpus writes between a figure and its unit.
BESIDE = " "


class AsTheThresholdTurns(NamedTuple):
    """One plan sentence whose threshold runs against the treatment it gates."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str
    because: str


AS_THE_THRESHOLD_TURNS: Dict[str, Tuple[AsTheThresholdTurns, ...]] = {
    "train": (
        AsTheThresholdTurns(
            "PT000020", 26, "plan",
            f"once serum K⁺ >5.0{BESIDE}mmol/L", f"once serum K⁺ <5.0{BESIDE}mmol/L",
            "a ketoacidosis at 5.2 aiming to keep the potassium between 4.0 and 5.0"),
        AsTheThresholdTurns(
            "PT000124", 15, "plan",
            "once serum K+ >5.5 mmol/L and after insulin initiation",
            "once serum K+ <5.5 mmol/L and after insulin initiation",
            "a ketoacidosis at 5.8, where potassium is held until it comes down"),
        AsTheThresholdTurns(
            "PT000209", 11, "plan",
            f"once potassium >3.5{BESIDE}mmol/L",
            f"while potassium remains below 3.5{BESIDE}mmol/L",
            "a potassium of 3.2 the supplement is for"),
        AsTheThresholdTurns(
            "PT000210", 16, "plan",
            "replaced once the serum potassium rises above 3.5 mmol/L",
            "replaced until the serum potassium rises above 3.5 mmol/L",
            "a hyperosmolar state at 3.0, which the replacement is what raises"),
        AsTheThresholdTurns(
            "PT000369", 23, "plan",
            "once serum K+ >5.0 mmol/L", "once serum K+ <5.0 mmol/L",
            "a ketoacidosis at 5.2 aiming to keep the potassium between 4.0 and 5.0"),
    ),
    "eval": (
        AsTheThresholdTurns(
            "EV000058", 1, "plan",
            f"replace potassium once serum K rises above 3.0{BESIDE}mmol/L",
            f"replace potassium until serum K rises above 3.0{BESIDE}mmol/L",
            "a potassium of 2.8, which the replacement is what raises"),
    ),
}


class AsTheDoseFollows(NamedTuple):
    """One order whose dose its own plan sentence names in another unit."""

    mrn: str
    at: int
    drug: str
    was: float
    instead: float
    because: str


AS_THE_DOSE_FOLLOWS: Dict[str, Tuple[AsTheDoseFollows, ...]] = {
    "train": (
        AsTheDoseFollows("PT000210", 16, "potassium chloride", 1000.0, 1500.0,
                         "a twenty-milliequivalent bolus, which this corpus writes as 1500 mg"),
    ),
    "eval": (),
}


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def turned(event: Dict[str, Any], row: AsTheThresholdTurns) -> bool:
    """Turn one plan's threshold the way its treatment runs, in place.

    Args:
        event: The visit whose note is rewritten in place.
        row: The sentence and the two readings of it.

    Returns:
        Whether the sentence was turned, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the note holds neither reading.
    """
    body = (event.get("note") or {}).get("note") or {}
    written = str(body.get(row.field) or "")
    if row.instead in written:
        return False
    if row.was not in written:
        msg = f"{row.mrn} visit {row.at} does not say {row.was!r} in its {row.field}"
        raise ValueError(msg)
    body[row.field] = written.replace(row.was, row.instead)
    return True


def followed(event: Dict[str, Any], row: AsTheDoseFollows) -> bool:
    """Put one order's dose where its own plan names it, in place.

    Args:
        event: The visit whose orders are rewritten in place.
        row: The order and the two doses.

    Returns:
        Whether the dose was written, which is `False` once it already reads the new one.

    Raises:
        ValueError: If the visit holds no such order, or the order carries neither dose.
    """
    for order in event.get("medications") or []:
        if str(order.get("drug_name") or "") != row.drug:
            continue
        if order.get("dosage") == row.instead:
            return False
        if order.get("dosage") != row.was:
            continue
        order["dosage"] = row.instead
        return True
    msg = f"{row.mrn} visit {row.at} holds no order of {row.drug!r} at {row.was}"
    raise ValueError(msg)


def _cohort(path: Path, cohort: str, dry_run: bool) -> Dict[str, int]:
    """Turn one cohort's thresholds, counting what each visit measured.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    chart = json.loads(path.read_text(encoding="utf-8"))
    counts: Dict[str, int] = {}
    for row in AS_THE_THRESHOLD_TURNS[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        if turned(event, row):
            counts[row.because] = counts.get(row.because, 0) + 1
    for row in AS_THE_DOSE_FOLLOWS[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        if followed(event, row):
            counts[row.because] = counts.get(row.because, 0) + 1
    if not dry_run:
        write(path, chart)
    return counts


def main() -> None:
    """Turn every replacement threshold the way the treatment it gates actually runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(DATA_DIR / filename, cohort, arguments.dry_run)
                      for cohort, filename in COHORT_FILES.items()}, indent=1))


if __name__ == "__main__":
    main()
