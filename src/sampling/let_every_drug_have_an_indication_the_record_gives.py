"""Let every long-term drug have an indication the record gives it.

A chronic order is only as good as the reason for it, so a drug whose single indication is a
condition the patient's record never names is a prescription nobody could justify. Reading eighteen
such drugs against the conditions they treat -- the thyroid drugs, the anticonvulsants, the
antiretrovirals, warfarin, the hypoglycaemics, the bone and gout and dementia drugs -- finds seven
orders across the two cohorts whose indication the record does not carry. Five of them are sound
and the reading is what was wrong:

* EV000403's and PT000556's intravenous levetiracetam, for seven days each, sits in a traumatic
  extradural haematoma beside mannitol. That is seizure prophylaxis after a head injury, which is
  what it is for.
* PT001232's metformin, continued beside atorvastatin in a man admitted with schizophrenia, is the
  standard answer to antipsychotic-induced weight gain.
* PT001258's salbutamol, in post-tuberculosis lung disease with airflow obstruction, treats the
  obstruction.
* EV000127's insulin glargine was recorded against metabolic syndrome rather than diabetes, and at
  a filtration rate of thirteen insulin is the only hypoglycaemic he can have. The gap was in what
  his conditions are called, not in the order, and the condition has since been renamed by
  `let_the_condition_insulin_treats_be_named_diabetes`.

Two are not sound.

PT000463 is treated for bipolar affective disorder across seventeen visits. Four of them give
lithium carbonate with quetiapine, each with a lithium level drawn on the day. Seven give quetiapine
with levetiracetam, which has no place in bipolar disorder at all, and the one justification the
record offers -- "levetiracetam 500 mg twice daily was continued for seizure prophylaxis" -- is
denied twice by her own notes: "No history of seizures" at visit 6 and "She denies ... seizures" at
visit 11. So the levetiracetam comes out and the quetiapine carries the maintenance, which is what
quetiapine monotherapy is licensed to do. Where the plan listed the drug as a numbered item, the
item becomes the metabolic monitoring quetiapine actually needs, which her own visit 13 reports the
results of.

PT001006 is a woman with chronic obstructive pulmonary disease and chronic heart failure whose
second visit continues "warfarin 5 mg PO once daily, titrated to an INR of 2-3" among her chronic
therapies. Neither visit, and neither of her conditions, names atrial fibrillation, a valve, a clot
or an embolus, and heart failure on its own is not an indication for warfarin. The order goes.

Usage:
    python src/sampling/let_every_drug_have_an_indication_the_record_gives.py [--dry-run]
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
NOTHING_AT_ALL = ""
# What a numbered plan item becomes where the drug it named comes out: the monitoring the drug
# that stays actually needs, which this patient's own investigations already report.
THE_MONITORING_QUETIAPINE_NEEDS = ("Monitor weight, fasting glucose and lipids six\u2011monthly "
                                   "while on quetiapine.")


class AsTheOrderIsWithdrawn(NamedTuple):
    """One long-term order whose only indication the record never names."""

    mrn: str
    at: int
    drug: str


AS_THE_ORDER_IS_WITHDRAWN: Dict[str, Tuple[AsTheOrderIsWithdrawn, ...]] = {
    "train": (
        AsTheOrderIsWithdrawn("PT000463", 4, "levetiracetam"),
        AsTheOrderIsWithdrawn("PT000463", 5, "levetiracetam"),
        AsTheOrderIsWithdrawn("PT000463", 9, "levetiracetam"),
        AsTheOrderIsWithdrawn("PT000463", 10, "levetiracetam"),
        AsTheOrderIsWithdrawn("PT000463", 12, "levetiracetam"),
        AsTheOrderIsWithdrawn("PT000463", 13, "levetiracetam"),
        AsTheOrderIsWithdrawn("PT000463", 18, "levetiracetam"),
        AsTheOrderIsWithdrawn("PT001006", 2, "warfarin"),
    ),
    "eval": (),
}


class AsThePassageFollows(NamedTuple):
    """One passage or highlight still naming the order that was withdrawn."""

    mrn: str
    at: int
    where: str
    was: str
    instead: str


AS_THE_PASSAGE_FOLLOWS: Dict[str, Tuple[AsThePassageFollows, ...]] = {
    "train": (
        AsThePassageFollows("PT000463", 4, "note.plan",
                            "Continue levetiracetam 500\u202fmg orally twice daily, long\u2011term.",
                            THE_MONITORING_QUETIAPINE_NEEDS),
        AsThePassageFollows("PT000463", 5, "note.plan",
                            "Continue levetiracetam 500\u202fmg oral twice daily, long\u2011term.",
                            THE_MONITORING_QUETIAPINE_NEEDS),
        AsThePassageFollows("PT000463", 9, "note.hospital_course_narrative",
                            "; levetiracetam 500\u202fmg twice daily was continued for seizure "
                            "prophylaxis", NOTHING_AT_ALL),
        AsThePassageFollows("PT000463", 10, "note.plan",
                            ", and levetiracetam 500\u202fmg orally twice daily for seizure "
                            "prophylaxis, both with adherence confirmed",
                            ", with adherence confirmed"),
        AsThePassageFollows("PT000463", 12, "note.plan",
                            "Levetiracetam 500\u202fmg orally twice daily will also be maintained "
                            "long\u2011term, with adherence confirmed at this visit.",
                            "Weight, fasting glucose and lipids will be monitored "
                            "six\u2011monthly while she remains on quetiapine."),
        AsThePassageFollows("PT000463", 13, "note.assessment",
                            "Medication adherence satisfactory for quetiapine and levetiracetam.",
                            "Medication adherence satisfactory for quetiapine."),
        AsThePassageFollows("PT000463", 13, "note.plan",
                            "Maintain levetiracetam 500 mg oral twice daily long\u2011term; "
                            "adherence verified, monitor for side\u2011effects.",
                            "Monitor weight, fasting glucose and lipids six\u2011monthly while on "
                            "quetiapine; adherence verified."),
        AsThePassageFollows("PT000463", 13, "summary",
                            "adherence to quetiapine and levetiracetam and no metabolic",
                            "adherence to quetiapine and no metabolic"),
        AsThePassageFollows("PT000463", 18, "note.plan",
                            "Continue levetiracetam 500\u202fmg oral twice daily, long\u2011term.",
                            THE_MONITORING_QUETIAPINE_NEEDS),
        AsThePassageFollows("PT001006", 2, "note.plan",
                            ", warfarin 5 mg PO once daily, titrated to an INR of 2-3",
                            NOTHING_AT_ALL),
    ),
    "eval": (),
}

# The highlight each withdrawn order promised, dropped from the visits that promised it.
AS_THE_HIGHLIGHT_IS_DROPPED: Dict[str, Tuple[Tuple[str, int, str], ...]] = {
    "train": tuple(("PT000463", at, "levetiracetam 500 mg twice daily")
                   for at in (4, 5, 9, 10, 12, 13, 18)),
    "eval": (),
}


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_plan_item_at(record: Dict[str, Any], at: int) -> Optional[Dict[str, Any]]:
    """One item of a patient's planned timeline, found by the event index it numbers itself with."""
    return next((item for item in record.get("expected_event_timeline") or []
                 if item.get("event_index") == at), None)


def withdrawn(event: Dict[str, Any], row: AsTheOrderIsWithdrawn) -> bool:
    """Take one order out of a visit, in place.

    Args:
        event: The visit whose orders are rewritten in place.
        row: The drug withdrawn.

    Returns:
        Whether the orders were written, which is `False` once the drug is already gone.

    Raises:
        ValueError: If the visit orders the drug more than once.
    """
    orders = event.get("medications") or []
    holding = [one for one in orders if str(one.get("drug_name")).lower() == row.drug]
    if not holding:
        return False
    if len(holding) > 1:
        msg = f"{row.mrn} visit {row.at} orders {row.drug!r} {len(holding)} times, not once"
        raise ValueError(msg)
    orders.remove(holding[0])
    event["medications"] = orders
    return True


def the_passage_holding(event: Dict[str, Any], item: Dict[str, Any],
                        where: str) -> Tuple[Dict[str, Any], str]:
    """Where one row's passage lives and what key it is under."""
    if where.startswith("note."):
        return (event.get("note") or {}).get("note") or {}, where.split(".", 1)[1]
    return item, "encounter_summary"


def followed(event: Dict[str, Any], item: Dict[str, Any], row: AsThePassageFollows) -> bool:
    """Write one passage to the regimen the visit now orders, in place.

    Args:
        event: The visit whose note is rewritten in place.
        item: The plan item whose summary is rewritten in place.
        row: Where the passage sits and the two readings of it.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the passage does not hold the old words exactly once.
    """
    holder, key = the_passage_holding(event, item, row.where)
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


def dropped(item: Dict[str, Any], highlight: str) -> bool:
    """Drop one medication highlight from a plan item, in place.

    Args:
        item: The plan item whose highlights are rewritten in place.
        highlight: The highlight dropped.

    Returns:
        Whether the highlights were written, which is `False` once it is already gone.
    """
    highlights: List[str] = (item.get("key_highlights") or {}).get("medication_highlights") or []
    if highlight not in highlights:
        return False
    highlights.remove(highlight)
    item["key_highlights"]["medication_highlights"] = highlights
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's long-term orders each have an indication its record gives.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    chart_path = DATA_DIR / CHART_FILES[cohort]
    record_path = DATA_DIR / RECORD_FILES[cohort]
    chart = json.loads(chart_path.read_text(encoding="utf-8"))
    records = json.loads(record_path.read_text(encoding="utf-8"))
    by_record = {record["mrn_no"]: record for record in records}

    def visit_of(mrn: str, at: int) -> Dict[str, Any]:
        event = the_visit_at(chart.get(mrn) or [], at)
        if event is None:
            msg = f"No visit {at} of {mrn}"
            raise ValueError(msg)
        return event

    counted = {
        "an order no indication in the record explains":
            sum(withdrawn(visit_of(row.mrn, row.at), row)
                for row in AS_THE_ORDER_IS_WITHDRAWN[cohort]),
        "a passage still naming the order that was withdrawn":
            sum(followed(visit_of(row.mrn, row.at),
                         the_plan_item_at(by_record.get(row.mrn) or {}, row.at) or {}, row)
                for row in AS_THE_PASSAGE_FOLLOWS[cohort]),
        "a highlight still promising it":
            sum(dropped(the_plan_item_at(by_record.get(mrn) or {}, at) or {}, highlight)
                for mrn, at, highlight in AS_THE_HIGHLIGHT_IS_DROPPED[cohort]),
    }
    written = {because: count for because, count in counted.items() if count}
    if written and not dry_run:
        write(chart_path, chart)
        write(record_path, records)
    return written


def main() -> None:
    """Let every long-term drug have an indication its own record gives it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
