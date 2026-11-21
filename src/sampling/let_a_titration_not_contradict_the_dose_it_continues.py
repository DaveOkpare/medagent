"""Let a titration not contradict the dose it continues.

The type 2 diabetes review writes its metformin line from a template that continues the drug and
titrates it in one breath: "Continue metformin 1000 mg orally twice daily; increase to 1000 mg twice daily
if tolerated (already at target dose)". EV000229's first visit has it, and so do 27 more in both cohorts,
each beside an order of 1000 mg twice daily: the line asks to increase a dose to the dose it has
just continued, and seven of them say so themselves in a parenthesis. These are the diabetes review
visits whose history is two months of thirst and a glucose of 12 to 19, and the sentence is the
contradiction in them that the record can mend. Their label, `Chronic - Stable / Routine Follow-up` with
severity `Stable`, is shared by 80 visits of the same template and, were it moved, would move the
outcome, triage, escalation and brief each of those visits derives; it is left, and said so.

The clause that titrates to the dose already ordered is removed and the sentence continues the drug,
keeping a parenthesis that says the dose is the target ("(already at target dose)") and every figure of
the order. A clause that titrates to another dose, or at another frequency, is not this contradiction and
is not touched.

Seven orders elsewhere say "increase lisinopril to 20 mg once daily (already prescribed)": the
increase is the visit's own, so the order is the new dose and "already prescribed" contradicts the verb. That
parenthesis is dropped. PT000146's eighteenth visit ("Increase amlodipine to 10 mg ... (already at max
dose, continue)") and PT000283's twenty-fifth ("Increase lisinopril to 20 mg ... (already at target
dose; reinforce adherence)") continue a dose and are written as continuing it.

Usage:
    python src/sampling/let_a_titration_not_contradict_the_dose_it_continues.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sampling.correct_each_record import HandRow, correct_each_record, rewritten_by_hand, tallied

A_SPACE = "[   ]"
THE_FREQUENCY_WORDS = {"twice daily": ("twice daily", "bid", "bd"), "once daily": ("once daily", "daily", "od"),
                       "three times daily": ("three times daily", "tid")}
A_TITRATION_TO_THE_SAME_DOSE = re.compile(
    r"(?P<lead>\s*[;,–—-]?\s*(?:and\s+)?)(?:reinforce adherence and )?(?:consider\s+|advise\s+)?"
    r"(?:increas\w+|titrat\w+|uptitrat\w+|up-titrat\w+)\s+(?:the dose\s+)?(?:it\s+)?to\s+"
    rf"(?P<dose>\d+(?:\.\d+)?){A_SPACE}?mg(?:{A_SPACE}(?:orally|oral|PO)\b)?"
    rf"(?:{A_SPACE}(?P<frequency>twice daily|BID|bd|three times daily|once daily))?"
    rf"(?P<condition>(?:{A_SPACE}\((?:max tolerated|if tolerated)\))?(?:{A_SPACE}(?:if|as) tolerated"
    rf"(?:{A_SPACE}after 4{A_SPACE}weeks)?)?(?:{A_SPACE}and (?:glycaemia|glucose)[^.;\n)(]*)?"
    rf"(?:{A_SPACE}if glucose remains[^.;\n)(]*)?(?:{A_SPACE}\(max tolerated\))?)"
    rf"(?P<remark>{A_SPACE}?\(already at (?:target )?dose\))?", re.I)
A_CONTINUING_STATEMENT = re.compile(r"continu|long[‑-]term", re.I)
THE_REACH_OF_A_STATEMENT = 160
AN_INCREASE_TO_WHAT_IS_ORDERED = re.compile(
    rf"(?P<increase>(?:increas\w+)[^.;\n(]{{0,80}}?)(?P<remark>{A_SPACE}?\((?:as )?already (?:prescribed|ordered)\))", re.I)
THE_HAND_ROWS: Tuple[HandRow, ...] = (
    ("PT000146", 18, "Increase amlodipine to 10 mg PO once daily (already at max dose, continue)",
     "Continue amlodipine 10 mg PO once daily (at maximum dose)"),
    ("PT000283", 25, "Increase lisinopril to 20 mg PO once daily (already at target dose; reinforce adherence)",
     "Continue lisinopril 20 mg PO once daily (at target dose); reinforce adherence"))


def _it_is_the_order(order: Dict[str, Any], dose: float, frequency: Optional[str]) -> bool:
    """Whether a titration's target is the dose and frequency an order already carries."""
    spelt = THE_FREQUENCY_WORDS.get(str(order.get("frequency")), ())
    return (isinstance(order.get("dosage"), (int, float)) and abs(order["dosage"] - dose) < 1e-9
            and (frequency is None or frequency.lower() in spelt))


def _the_dose_is_stated_before(before: str, order: Dict[str, Any], dose: float) -> bool:
    """Whether the words before a titration state the order's drug at the dose the titration reaches."""
    drug = re.escape(str(order.get("drug_name")).split()[0])
    figure = f"{dose:g}"
    return bool(re.search(rf"{drug}\W+{figure}{A_SPACE}?mg", before, re.I))


def the_plan_continued(plan: str, orders: List[Dict[str, Any]]) -> str:
    """A plan with each titration to the dose it has just continued removed.

    Args:
        plan: One passage of a plan.
        orders: The visit's orders.

    Returns:
        The plan, with the clause gone and a remark that the dose is the target kept.
    """
    def drop(found: "re.Match[str]") -> str:
        before = plan[max(0, found.start() - THE_REACH_OF_A_STATEMENT):found.start()]
        dose = float(found.group("dose"))
        continued = A_CONTINUING_STATEMENT.search(before) and any(
            _it_is_the_order(order, dose, found.group("frequency")) and _the_dose_is_stated_before(before, order, dose)
            for order in orders)
        return (" (already at target dose)" if found.group("remark") else "") if continued else found.group(0)

    return A_TITRATION_TO_THE_SAME_DOSE.sub(drop, plan)


def the_increase_unmarked(plan: str) -> str:
    """A plan whose "increase ... (already prescribed)" no longer says the increase was already made."""
    return AN_INCREASE_TO_WHAT_IS_ORDERED.sub(lambda found: found.group("increase").rstrip(), plan)


def the_visit_settled(patient: Dict[str, Any], visit: Dict[str, Any]) -> int:
    """Settle the titrations of one visit's plan, in place.

    Args:
        patient: The patient (unused: the plan is the only place a titration is written).
        visit: One visit, corrected in place.

    Returns:
        How many passages changed.
    """
    note = (visit.get("note") or {}).get("note")
    if not isinstance(note, dict) or not isinstance(note.get("plan"), str):
        return 0
    orders = visit.get("medications") or []
    settled = the_increase_unmarked(the_plan_continued(note["plan"], orders))
    changed = settled != note["plan"]
    note["plan"] = settled
    return changed + rewritten_by_hand(patient, visit, THE_HAND_ROWS)


def correct(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> Dict[str, int]:
    """Settle the titrations of one record.

    Args:
        patient: The patient.
        visits: The patient's visits, corrected in place.

    Returns:
        How many plans changed.
    """
    return tallied({"plans no longer titrating to the dose they continue":
                    sum(the_visit_settled(patient, visit) for visit in visits)})


def main() -> None:
    """Let a titration not contradict the dose it continues."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    print(json.dumps(correct_each_record(correct, parser.parse_args().dry_run), indent=1))


if __name__ == "__main__":
    main()
