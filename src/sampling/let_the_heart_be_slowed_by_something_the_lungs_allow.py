"""Let the heart be slowed by something the patient's lungs allow.

A beta-blocker closes an airway that is already twitchy, so a patient whose record carries asthma
needs a reason for one. Across both cohorts, 42 beta-blocker orders sit in a patient whose record
names asthma and every one of them is cardioselective, which is the agent the guidelines allow with
care; narrowing to the patients whose asthma has actually been severe or life-threatening leaves
twelve orders in four patients.

Nine of the twelve are PT000118's, and they stay. Hers are bisoprolol and metoprolol for chronic
heart failure and persistent atrial fibrillation, where a cardioselective beta-blocker is
disease-modifying rather than symptomatic, and the airway disease her chart names at those visits is
chronic obstructive pulmonary disease. Stopping them would cost her more than it saved.

The other three are symptomatic, and each has a named alternative:

* PT000294's visit 4 starts bisoprolol for the palpitations of Graves' disease in a woman whose own
  record lists asthma, and whose plan reads "no known drug-drug interactions with carbimazole or
  bisoprolol" -- it checked the thyroid drug and not the lungs. She has two life-threatening asthma
  attacks in the year that follows. Rate control passes to diltiazem, which is what thyrotoxicosis
  is given when a beta-blocker is refused.

* EV000071's visit 25 starts bisoprolol for stable angina, forty-five days after a severe asthma
  episode, with no other rate-limiting agent on the list. It becomes diltiazem.

* EV000171's visit 20 does the same two days after hers, and she already takes amlodipine ten
  milligrams for her hypertension. A second calcium-channel blocker is not the answer either, so
  the bisoprolol is withdrawn and the amlodipine and the glyceryl trinitrate carry the angina, which
  is what they are both antianginal for.

Each order is followed through to the plan that prescribes it, the summary that recites it and the
highlight that promises it, so no part of the record still names the drug that was taken out.
PT000294's summary recited "carbimazole with propranolol", a sentence seven Graves' summaries share
and a non-selective beta-blocker at that, so hers is the copy that moves.

Usage:
    python src/sampling/let_the_heart_be_slowed_by_something_the_lungs_allow.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
RECORD_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
# What a highlight or a passage becomes where the order is withdrawn and nothing replaces it.
NOTHING_AT_ALL = ""
# The orders that stay, and the patient they belong to: a beta-blocker for heart failure and
# atrial fibrillation is disease-modifying, and PT000118's airway disease is obstructive.
AS_A_FAILING_HEART_IS_TREATED = "PT000118"


class AsTheRateIsControlled(NamedTuple):
    """One beta-blocker ordered for symptom control in a patient whose asthma has been severe."""

    mrn: str
    at: int
    was: str
    instead: Optional[Dict[str, Any]]


AS_THE_RATE_IS_CONTROLLED: Dict[str, Tuple[AsTheRateIsControlled, ...]] = {
    "train": (
        AsTheRateIsControlled(
            "PT000294", 4, "bisoprolol",
            {"drug_name": "diltiazem", "dosage": 60.0, "dosage_unit": "mg", "route": "oral",
             "frequency": "every 8 hours", "duration": "until euthyroid",
             "adherence_status_verified": True}),
    ),
    "eval": (
        AsTheRateIsControlled(
            "EV000071", 25, "bisoprolol",
            {"drug_name": "diltiazem", "dosage": 60.0, "dosage_unit": "mg", "route": "oral",
             "frequency": "every 8 hours", "duration": "long-term",
             "adherence_status_verified": True}),
        AsTheRateIsControlled("EV000171", 20, "bisoprolol", None),
    ),
}


class AsThePassageFollows(NamedTuple):
    """One passage or highlight still naming the drug that was taken out."""

    mrn: str
    at: int
    where: str
    was: str
    instead: str


AS_THE_PASSAGE_FOLLOWS: Dict[str, Tuple[AsThePassageFollows, ...]] = {
    "train": (
        AsThePassageFollows(
            "PT000294", 4, "note.plan",
            "Continue bisoprolol 5\u202fmg orally once daily until euthyroid is achieved",
            "Continue diltiazem 60\u202fmg orally every 8\u202fhours until euthyroid is achieved; "
            "a beta\u2011blocker is avoided because of his asthma"),
        AsThePassageFollows(
            "PT000294", 4, "note.plan",
            "no known drug\u2011drug interactions with carbimazole or bisoprolol",
            "no known drug\u2011drug interactions with carbimazole or diltiazem"),
        AsThePassageFollows("PT000294", 4, "summary",
                            "carbimazole with propranolol for symptoms",
                            "carbimazole with diltiazem for symptoms"),
        AsThePassageFollows("PT000294", 4, "medication_highlights",
                            "bisoprolol 5 mg once daily", "diltiazem 60 mg every 8 hours"),
    ),
    "eval": (
        AsThePassageFollows("EV000071", 25, "note.plan",
                            "- Bisoprolol 5\u202fmg PO once daily.",
                            "- Diltiazem 60\u202fmg PO every 8\u202fhours, a beta\u2011blocker "
                            "being avoided because of his asthma."),
        AsThePassageFollows("EV000071", 25, "summary",
                            "aspirin, atorvastatin, bisoprolol and sublingual GTN",
                            "aspirin, atorvastatin, diltiazem and sublingual GTN"),
        AsThePassageFollows("EV000071", 25, "medication_highlights",
                            "bisoprolol 5 mg once daily", "diltiazem 60 mg every 8 hours"),
        AsThePassageFollows("EV000171", 20, "note.plan",
                            " - Bisoprolol 5 mg orally once daily.", NOTHING_AT_ALL),
        AsThePassageFollows("EV000171", 20, "summary",
                            "aspirin, atorvastatin, bisoprolol and sublingual GTN",
                            "aspirin, atorvastatin and sublingual GTN"),
        AsThePassageFollows("EV000171", 20, "medication_highlights",
                            "bisoprolol 5 mg once daily", NOTHING_AT_ALL),
    ),
}


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_plan_item_at(record: Dict[str, Any], at: int) -> Optional[Dict[str, Any]]:
    """One item of a patient's planned timeline, found by the event index it numbers itself with."""
    return next((item for item in record.get("expected_event_timeline") or []
                 if item.get("event_index") == at), None)


def controlled(event: Dict[str, Any], row: AsTheRateIsControlled) -> bool:
    """Write one visit's rate-control order to a drug the lungs allow, in place.

    Args:
        event: The visit whose orders are rewritten in place.
        row: The drug taken out and what replaces it, which may be nothing.

    Returns:
        Whether the orders were written, which is `False` once the drug is already gone.

    Raises:
        ValueError: If the visit orders the drug more than once.
    """
    orders = event.get("medications") or []
    holding = [one for one in orders if one.get("drug_name") == row.was]
    if not holding:
        return False
    if len(holding) > 1:
        msg = f"{row.mrn} visit {row.at} orders {row.was!r} {len(holding)} times, not once"
        raise ValueError(msg)
    at = orders.index(holding[0])
    if row.instead is None:
        orders.pop(at)
    else:
        orders[at] = dict(row.instead)
    event["medications"] = orders
    return True


def the_passage_holding(event: Dict[str, Any], item: Dict[str, Any],
                        where: str) -> Tuple[Any, str]:
    """Where one row's passage lives and what key it is under.

    Args:
        event: The visit the row names.
        item: The plan item the row names.
        where: A note field, the plan's summary, or a category of its highlights.

    Returns:
        The mapping or list the passage sits in and the key it sits under.
    """
    if where.startswith("note."):
        return (event.get("note") or {}).get("note") or {}, where.split(".", 1)[1]
    if where == "summary":
        return item, "encounter_summary"
    return item.setdefault("key_highlights", {}), where


def followed(event: Dict[str, Any], item: Dict[str, Any], row: AsThePassageFollows) -> bool:
    """Write one passage or highlight to the drug the visit now orders, in place.

    Args:
        event: The visit whose note is rewritten in place.
        item: The plan item whose summary and highlights are rewritten in place.
        row: Where the passage sits and the two readings of it.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the passage does not name the old drug exactly once.
    """
    holder, key = the_passage_holding(event, item, row.where)
    if row.where.endswith("_highlights"):
        highlights: List[str] = holder.get(key) or []
        if row.was not in highlights:
            return False
        if highlights.count(row.was) != 1:
            msg = (f"{row.mrn} visit {row.at} {row.where} says {row.was!r} "
                   f"{highlights.count(row.was)} times, not once")
            raise ValueError(msg)
        where = highlights.index(row.was)
        if row.instead == NOTHING_AT_ALL:
            highlights.pop(where)
        else:
            highlights[where] = row.instead
        holder[key] = highlights
        return True
    written = holder.get(key) or ""
    if row.instead and row.instead in written and row.was not in written:
        return False
    if row.instead == NOTHING_AT_ALL and row.was not in written:
        return False
    if written.count(row.was) != 1:
        msg = (f"{row.mrn} visit {row.at} {row.where} says {row.was!r} "
               f"{written.count(row.was)} times, not once")
        raise ValueError(msg)
    holder[key] = written.replace(row.was, row.instead)
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's hearts be slowed by something their own lungs allow.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    chart_path = DATA_DIR / CHART_FILES[cohort]
    record_path = DATA_DIR / RECORD_FILES[cohort]
    chart = json.loads(chart_path.read_text(encoding="utf-8"))
    records = json.loads(record_path.read_text(encoding="utf-8"))
    by_record = {record["mrn_no"]: record for record in records}
    ordered = written = 0
    for row in AS_THE_RATE_IS_CONTROLLED[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        ordered += controlled(event, row)
    for row in AS_THE_PASSAGE_FOLLOWS[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        item = the_plan_item_at(by_record.get(row.mrn) or {}, row.at)
        if event is None or item is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        written += followed(event, item, row)
    if ordered and not dry_run:
        write(chart_path, chart)
    if written and not dry_run:
        write(chart_path, chart)
        write(record_path, records)
    counted = {"a beta-blocker a twitchy airway cannot afford": ordered,
               "a passage still naming the drug that was taken out": written}
    return {because: count for because, count in counted.items() if count}


def main() -> None:
    """Let every heart be slowed by something its own patient's lungs allow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
