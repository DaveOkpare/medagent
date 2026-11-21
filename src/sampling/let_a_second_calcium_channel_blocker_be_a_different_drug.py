"""Let a rescue dose for a hypertensive crisis be a drug the patient is not already taking.

Two hypertensive visits order a rescue dose of nifedipine beside the amlodipine the patient is
kept on: PT000117's twenty-ninth (a hypertensive emergency with an acute kidney injury, on an
IV labetalol infusion, "oral nifedipine 10 mg PRN as rescue dose if systolic >180", then "restart
amlodipine 10 mg") and PT000330's twenty-second (a hypertensive urgency, "Administer oral
immediate-release nifedipine 10 mg now", then "reinforce continuation of home amlodipine 10 mg").
Two dihydropyridine calcium channel blockers in one hour is a duplication, and an immediate-release one
on top of an amlodipine dose the patient took that morning is the pairing the guidelines warn
against. The corpus's own rescue dose for a crisis, written in a dozen other visits, is `hydralazine 10 mg
intravenous once only`, which is a different class and the one a patient in a kidney injury is given.

The order, the plan sentence, the planned timeline's summary and its medication highlight all name the
drug, so all four move: nifedipine becomes hydralazine, oral becomes intravenous, and the dose, the
frequency and the duration the order carried are kept. The chronic amlodipine is untouched.

The three visits that pair intravenous nicardipine with amlodipine (PT000005's twenty-first, PT000093's
twenty-ninth and PT001077's first) are left: an infusion titrated in a monitored bed for a crisis is a
different thing from a tablet taken alongside a daily one.

Usage:
    python src/sampling/let_a_second_calcium_channel_blocker_be_a_different_drug.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sampling.correct_each_record import (
    correct_each_record, rewritten_in_the_visit_and_its_plan, tallied)

# The two visits, by record and event index.
THE_VISITS = (("PT000117", 29), ("PT000330", 22))
THE_RESCUE_DRUG, THE_RESCUE_ROUTE = "hydralazine", "intravenous"
# A passage is written as the drug it names now. Order matters: the longest phrase first.
THE_PHRASES: Tuple[Tuple["re.Pattern[str]", str], ...] = (
    (re.compile(r"oral immediate[‑-]release nifedipine", re.I), "IV hydralazine"),
    (re.compile(r"oral fast[‑-]acting nifedipine", re.I), "intravenous hydralazine"),
    (re.compile(r"oral nifedipine", re.I), "IV hydralazine"),
    (re.compile(r"nifedipine 10 mg once only"), "hydralazine 10 mg intravenous once only"),
    (re.compile(r"nifedipine", re.I), "hydralazine"))


def _written_as_hydralazine(passage: str) -> str:
    """One passage with the rescue nifedipine in it written as the hydralazine that replaces it."""
    for pattern, now in THE_PHRASES:
        passage = pattern.sub(now, passage)
    return passage


def the_order_settled(visit: Dict[str, Any]) -> int:
    """Give a rescue nifedipine order the hydralazine that replaces it, in place.

    Args:
        visit: One visit, corrected in place.

    Returns:
        How many orders changed.
    """
    changed = 0
    for order in visit.get("medications") or []:
        if str(order.get("drug_name")).lower() == "nifedipine":
            order["drug_name"], order["route"] = THE_RESCUE_DRUG, THE_RESCUE_ROUTE
            changed += 1
    return changed


def correct(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> Dict[str, int]:
    """Replace the rescue nifedipine of the two visits, in the order and in every passage that names it.

    Args:
        patient: The patient, whose timeline follows.
        visits: The patient's visits, corrected in place.

    Returns:
        How many orders and passages changed.
    """
    orders = passages = 0
    for visit in visits:
        metadata = visit["metadata"]
        if (metadata.get("mrn_no"), metadata.get("event_index")) not in THE_VISITS:
            continue
        orders += the_order_settled(visit)
        passages += rewritten_in_the_visit_and_its_plan(patient, visit, _written_as_hydralazine)
    return tallied({"rescue orders changed to hydralazine": orders, "passages naming the drug restated": passages})


def main() -> None:
    """Let a rescue dose for a hypertensive crisis be a drug the patient is not already taking."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    print(json.dumps(correct_each_record(correct, parser.parse_args().dry_run), indent=1))


if __name__ == "__main__":
    main()
