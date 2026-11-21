"""Let a plan state the dose its own order holds, and an order the dose its body can take.

A visit's plan prescribes in prose and its `medications` lists the same prescription in fields, and a review
flagged 143 pairs of the two as disagreeing. Most are not: an adjustment the sentence announces, a stat dose
beside a maintenance one, a combination tablet's two strengths. Forty-seven visits (44 train, 3 eval) are
disagreements, and in each the two sides can be read against the patient, and the side that the patient's body,
or the rest of the record, supports is the one the other is brought to.

**The plan is the side that moves** where the order is right for the weight, the kidney or the series it
sits in. PT001022's puerperal sepsis, a woman of 60.9 kg, writes "gentamicin 480 mg once daily dosed at
5 mg/kg" over an order of 300, which is the 5 mg/kg; PT000214's meningitis in a seven-year-old of 20.2 kg
writes "vancomycin 1.2 g q6h" over 300 mg, which is 15 mg/kg; PT000221's eight-year-old of 28 kg is written
"4 tablets (total 80 mg artemether)" over three (60 mg), the tablets the 25-34 kg band takes; PT000362's
four-year-old of 14.7 kg is written 40 mg over 20, the one-tablet band under 15 kg; PT000367 continues
"levetiracetam 200 mg" over 500 mg twice daily, the dose its previous visit raised it to; PT000260's
cotrimoxazole prophylaxis is "continue 960 mg" over 480, the dose an eGFR of 24 calls for; PT000269's glargine
is "10 units" at visits whose order is 22 and 24 in a series that climbs by two from 14; PT000248's single
dose of praziquantel is written 2,400 mg over the 3,000 mg that its order labels 40 mg/kg of 70 kg;
PT000959's phenytoin load is 1,500 mg over 1,350, which is 20 mg/kg of 68.3 kg; and doxycycline for cholera
is written 225 mg and 100 mg over the adult single dose of 300 in a 16-year-old and a 31-year-old.

The same reading covers four adult paracetamol prescriptions (PT000134's seventh visit, PT000141's third,
PT000389's seventh and twenty-third) written "500 mg twice daily for five days" over an order of 1,000 mg
three times daily as needed, and twenty-two cefixime plans
(19 train, 3 eval) written from one template, "cefixime 100 mg twice daily for 5 days", over an order of
200 mg once daily for seven days. All of those patients are adults, so 100 mg twice daily is no dose for
them; 200 mg twice daily for five days is (PT000441's twentieth visit had already been settled to it by
`let_a_quoted_figure_be_the_one_the_record_holds`), so the plan takes the order's 200 mg and the order takes the
plan's schedule, and the one plan that followed the old order ("200 mg daily x7 days") follows the new.

**The order is the side that moves** where the plan's figure is the one the body asks for.
PT000744's two-year-old of 12 kg is ordered omeprazole 40 mg intravenously and written 10 mg, which is
0.8 mg/kg and the child's dose; PT001098's mannitol is ordered 78 g and written "1 g/kg (62.5 g)" of a 62.5 kg
woman; PT000158's saline bolus of "20 mL/kg (about 650 mL)" is ordered 500 over a weight of 32.8 kg;
PT001049's diazepam of "0.15 mg/kg (about 9 mg)" is ordered 7 for a weight of 62.1 kg; PT000467's adult
paracetamol is "1 g q6h" over an order of 500 mg; and PT000275's six-year-old of 20 kg is written "100 mg/kg/day
divided into two doses" and ordered 2 g once daily, where two doses are 1 g every 12 hours.

PT000583's and PT000551's cholera doxycycline, written 175 and 225 mg for children of 45 and 48 kg over an
order of 300, is the one place the order stands: `let_a_severe_dehydration_be_resuscitated` gives every
patient from twelve years the adult single dose of 300 mg, so both plans are written at it.

Each plan phrase is held by the words it holds now, an order by the figures it holds now, and the
planned timeline's medication highlight that quotes an order follows it.

Usage:
    python src/sampling/let_a_plan_state_the_dose_its_order_holds.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sampling.correct_each_record import (
    HandRow, correct_each_record, rewritten_by_hand, rewritten_in_the_visit_and_its_plan, rewritten_throughout,
    tallied, the_timeline_entry)

A_SPACE = "[   ]"


class OrderRow(NamedTuple):
    """One order whose figures move to what the plan states: the drug, and what it becomes."""

    mrn: str
    event_index: int
    drug: str
    dosage: float
    frequency: Optional[str] = None


THE_ORDERS: Tuple[OrderRow, ...] = (
    OrderRow("PT000744", 1, "omeprazole", 10.0),
    OrderRow("PT000467", 15, "paracetamol", 1000.0),
    OrderRow("PT001049", 1, "diazepam", 9.0),
    OrderRow("PT001098", 1, "mannitol", 62.5),
    OrderRow("PT000158", 2, "normal saline", 650.0),
    OrderRow("PT000275", 5, "ceftriaxone", 1.0, "every 12 hours"))

THE_PLANS: Tuple[HandRow, ...] = (
    ("PT000583", 1, "Doxycycline 175 mg PO single dose (weight-based dosing appropriate for cholera)",
     "Doxycycline 300 mg PO single dose (the adult single dose, from twelve years)"),
    ("PT000551", 1, "Doxycycline 225 mg PO single dose", "Doxycycline 300 mg PO single dose"),
    ("PT000221", 24, "4 tablets (total 80 mg artemether/480 mg lumefantrine) PO twice daily for 3 days (≈2.9 mg/kg artemether per dose)",
     "3 tablets (total 60 mg artemether/360 mg lumefantrine) PO twice daily for 3 days (≈2.1 mg/kg artemether per dose)"),
    ("PT000362", 3, "Artemether-lumefantrine 40 mg (artemether component)",
     "Artemether-lumefantrine 20 mg (artemether component, one tablet)"),
    ("PT001022", 1, "gentamicin 480 mg once daily", "gentamicin 300 mg once daily"),
    ("PT000214", 3, "vancomycin 1.2 g q6h", "vancomycin 300 mg q6h"),
    ("PT000367", 28, "Continue levetiracetam 200 mg orally twice daily", "Continue levetiracetam 500 mg orally twice daily"),
    ("PT000165", 3, "a single dose of doxycycline 225 mg", "a single dose of doxycycline 300 mg"),
    ("PT000985", 1, "Doxycycline 100 mg PO single dose", "Doxycycline 300 mg PO single dose"),
    ("PT000248", 9, "Praziquantel 2400 mg orally single dose", "Praziquantel 3000 mg orally single dose"),
    ("PT000959", 2, "Phenytoin 1500 mg IV loading", "Phenytoin 1350 mg IV loading"),
    ("PT000260", 8, "Cotrimoxazole prophylaxis: continue 960 mg once daily",
     "Cotrimoxazole prophylaxis: continue 480 mg once daily, the dose her clearance calls for"),
    ("PT000269", 16, "continue insulin glargine at 10 units once daily", "continue insulin glargine at 22 units once daily"),
    ("PT000269", 17, "glargine from 10 units to 12 units", "glargine from 22 units to 24 units"),
    ("PT000134", 7, "paracetamol 500 mg orally twice daily for five days",
     "paracetamol 1000 mg orally three times daily as needed"),
    ("PT000141", 3, "paracetamol 500 mg orally twice daily for 5 days", "paracetamol 1000 mg orally three times daily as needed"),
    ("PT000389", 7, "paracetamol 500 mg PO BID PRN", "paracetamol 1000 mg PO TID PRN"),
    ("PT000389", 23, "paracetamol 500 mg PO twice daily PRN", "paracetamol 1000 mg PO three times daily PRN"))

# The cefixime template: a regimen of 100 mg twice daily for five days over an order of 200 mg once daily for seven.
# The order takes the regimen's schedule (200 mg twice daily for five days is the adult dose, which the plan of
# PT000441's twentieth visit had already been moved to) and the plan takes the order's 200 mg.
A_CEFIXIME_PLAN = re.compile(
    rf"(?P<drug>cefixime)(?P<gap>\s+)(?P<dose>100)(?P<s1>{A_SPACE}?)(?P<unit>mg|milligrams)(?P<route>(?:\s+(?:PO|orally|oral|taken orally))?)"
    rf"\s+(?:twice daily|BID)\s+for\s+(?:5|five)(?P<s2>{A_SPACE}?)days", re.I)
A_CEFIXIME_PLAN_THAT_FOLLOWED_THE_OLD_ORDER = re.compile(
    rf"(?P<lead>cefixime\s+200{A_SPACE}?(?:mg|milligrams)(?:\s+(?:PO|orally|oral|taken orally))?)\s+(?:once daily for (?P<days>7|seven)|daily x7)", re.I)
THE_DAYS_IN_WORDS = {"7": "5", "seven": "five"}
THE_CEFIXIME_ORDER_WAS = {"dosage": 200.0, "frequency": "once daily", "duration": "7 days"}
THE_CEFIXIME_ORDER_IS = {"frequency": "twice daily", "duration": "5 days"}
A_CEFIXIME_HIGHLIGHT = re.compile(r"(cefixime 200 mg )once daily", re.I)


def the_cefixime_plan_restated(passage: str) -> str:
    """A cefixime regimen written at the dose and schedule of the order that holds it."""
    passage = A_CEFIXIME_PLAN.sub(lambda found: found.group(0).replace(found.group("dose"), "200", 1), passage)

    def schedule(found: "re.Match[str]") -> str:
        days = found.group("days")
        return f"{found.group('lead')} twice daily for {THE_DAYS_IN_WORDS[days.lower()]}" if days else \
            f"{found.group('lead')} twice daily x5"
    return A_CEFIXIME_PLAN_THAT_FOLLOWED_THE_OLD_ORDER.sub(schedule, passage)


def the_cefixime_order_settled(visit: Dict[str, Any]) -> int:
    """Give a cefixime order of 200 mg once daily for seven days the schedule its plan states, in place.

    Args:
        visit: One visit, corrected in place.

    Returns:
        How many orders changed.
    """
    changed = 0
    for order in visit.get("medications") or []:
        if str(order.get("drug_name")).lower() == "cefixime" and all(order.get(k) == v for k, v in THE_CEFIXIME_ORDER_WAS.items()):
            order.update(THE_CEFIXIME_ORDER_IS)
            changed += 1
    return changed


def _the_visit_orders_cefixime(visit: Dict[str, Any]) -> bool:
    """Whether a visit orders cefixime 200 mg, at either of the schedules this pass writes and reads."""
    return any(str(order.get("drug_name")).lower() == "cefixime" and order.get("dosage") == 200.0
               for order in visit.get("medications") or [])


def the_order_moved(visit: Dict[str, Any], row: OrderRow) -> Optional[Tuple[float, str]]:
    """Move an order to the figures the plan states, in place.

    Args:
        visit: One visit, corrected in place.
        row: The drug and what it becomes.

    Returns:
        The dose and the frequency the order held, or `None` where the visit is not the row's or the
        order already reads so.
    """
    metadata = visit.get("metadata") or {}
    if (metadata.get("mrn_no"), metadata.get("event_index")) != (row.mrn, row.event_index):
        return None
    for order in visit.get("medications") or []:
        if str(order.get("drug_name")).lower() == row.drug and order.get("dosage") != row.dosage:
            was = (order["dosage"], order["frequency"])
            order["dosage"] = row.dosage
            order["frequency"] = row.frequency or order["frequency"]
            return was
    return None


def _timeline_follows(patient: Dict[str, Any], visit: Dict[str, Any], row: OrderRow, was: Tuple[float, str]) -> int:
    """Write the dose and frequency an order now holds in the planned-timeline passages that quote the old ones."""
    dose, frequency = was
    pattern = re.compile(rf"(\b{re.escape(row.drug)}\b[^\d\n]{{0,30}}?){re.escape(f'{dose:g}')}(\s*(?:mg|g|mL)\s+)"
                         rf"{re.escape(frequency)}", re.I)
    now = row.frequency or frequency
    entry = the_timeline_entry(patient, visit)
    return rewritten_throughout(entry, lambda passage: pattern.sub(
        lambda found: f"{found.group(1)}{row.dosage:g}{found.group(2)}{now}", passage)) if entry else 0


def correct(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> Dict[str, int]:
    """Bring each plan and order of one record to the dose its patient's body asks for.

    Args:
        patient: The patient, whose timeline follows an order that moved.
        visits: The patient's visits, corrected in place.

    Returns:
        How many orders moved and how many plan passages were restated.
    """
    orders = plans = highlights = 0
    for visit in visits:
        for row in THE_ORDERS:
            was = the_order_moved(visit, row)
            if was is not None:
                orders += 1
                highlights += _timeline_follows(patient, visit, row, was)
        plans += rewritten_by_hand(patient, visit, THE_PLANS, include_timeline=True)
        if _the_visit_orders_cefixime(visit):
            moved = the_cefixime_order_settled(visit)
            orders += moved
            plans += rewritten_in_the_visit_and_its_plan(patient, visit, the_cefixime_plan_restated)
            entry = the_timeline_entry(patient, visit)
            highlights += rewritten_throughout(entry, lambda passage: A_CEFIXIME_HIGHLIGHT.sub(r"\1twice daily", passage)) \
                if entry and moved else 0
    return tallied({"orders moved to the dose or schedule the plan states": orders,
                    "plan passages restated to the order": plans, "timeline passages following an order": highlights})


def main() -> None:
    """Let a plan state the dose its order holds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    print(json.dumps(correct_each_record(correct, parser.parse_args().dry_run), indent=1))


if __name__ == "__main__":
    main()
