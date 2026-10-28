"""Let the lapse a note blames be one its own patient could have.

A diabetic ketoacidosis is written up with its precipitant, and 159 passages across the corpus
blame a missed, stopped or skipped insulin. For 130 of them the chart gives the patient insulin, so
the blame lands on a regimen they are actually on. For 29 the only insulin anywhere in the record
is the soluble infusion the admission itself ran, which is the treatment rather than the regimen
anybody defaulted on.

Five of those 29 need nothing. PT000092, PT000391, PT000493, PT000545 and PT000546 are recorded as
type 1 diabetics, who are insulin-dependent by definition, so a missed dose is exactly what their
ketoacidosis turns on and the absent outpatient prescription is a gap in the chart rather than a
contradiction in it.

The other 24 are recorded as type 2. Ten are on metformin and fourteen have no diabetes drug in the
chart at all, and none of the 24 has insulin before the admission or a diabetes diagnosis at any
earlier visit -- PT001322's own assessment reads "precipitated by missed insulin therapy in the
setting of type 2 diabetes mellitus". So the lapse is renamed to the one the record supports: the
metformin where the chart orders it, and the diabetes treatment in general where it orders nothing,
which the patient's own `medical_conditions` still establishes them as needing.

Fifty-four passages in all, each anchored on the words that blame the lapse so the insulin the
admission did give is left alone. Two read oddly under a plain substitution and are written out by
hand: EV000271's subjective said she missed her insulin and had taken no oral hypoglycaemic agent,
which metformin would contradict, and PT001136's sick-day rules told a man on no insulin that
insulin must never be stopped.

Usage:
    python src/sampling/let_the_lapse_a_note_blames_be_one_its_patient_could_have.py [--dry-run]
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
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
RECORD_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
# The plan's own summary, which is not a field of the note.
WHERE_THE_PLAN_SUMS_IT_UP = "ENCOUNTER_SUMMARY"
# The patients whose ketoacidosis is blamed on insulin correctly, because they are type 1.
AS_INSULIN_DEPENDENCE_IS_RECORDED = ("PT000092", "PT000391", "PT000493", "PT000545", "PT000546")


class AsTheLapseIsNamed(NamedTuple):
    """One passage blaming a lapse in a treatment its own patient is not on."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_LAPSE_IS_NAMED: Dict[str, Tuple[AsTheLapseIsNamed, ...]] = {
    "train": (
        AsTheLapseIsNamed("PT000431", 17, "assessment",
                          "missed insulin doses",
                          "a lapse in diabetes treatment"),
        AsTheLapseIsNamed("PT000789", 1, "assessment",
                          "missed insulin dose with",
                          "a lapse in diabetes treatment with"),
        AsTheLapseIsNamed("PT000880", 1, "subjective",
                          "missed his usual insulin doses when",
                          "stopped taking his diabetes medicines when"),
        AsTheLapseIsNamed("PT001136", 1, "subjective",
                          "missed two scheduled insulin injections while",
                          "had not taken his diabetes medicines for two days while"),
        AsTheLapseIsNamed("PT001136", 1, "plan",
                          "insulin must never be stopped",
                          "diabetes medicines must never be stopped during illness"),
        AsTheLapseIsNamed("PT001312", 1, "assessment",
                          "missed insulin doses",
                          "a lapse in diabetes treatment"),
        AsTheLapseIsNamed("PT001322", 1, "subjective",
                          "missed his usual insulin dose for",
                          "had not taken his usual diabetes medicines for"),
        AsTheLapseIsNamed("PT001322", 1, "assessment",
                          "missed insulin therapy in",
                          "a lapse in diabetes therapy in"),
        AsTheLapseIsNamed("PT000394", 23, "assessment",
                          "missed insulin doses during",
                          "missed metformin doses during"),
        AsTheLapseIsNamed("PT001316", 1, "assessment",
                          "missed insulin doses and",
                          "a lapse in diabetes treatment and"),
        AsTheLapseIsNamed("PT001316", 2, "assessment",
                          "missed insulin during intercurrent",
                          "a lapse in diabetes treatment during intercurrent"),
    ),
    "eval": (
        AsTheLapseIsNamed("EV000415", 1, "assessment",
                          "missed insulin during illness",
                          "a lapse in diabetes treatment during illness"),
        AsTheLapseIsNamed("EV000495", 1, "daily_notes",
                          "missed insulin doses during",
                          "had not taken his diabetes medicines during"),
        AsTheLapseIsNamed("EV000495", 1, "assessment",
                          "missed insulin doses",
                          "a lapse in diabetes treatment"),
        AsTheLapseIsNamed("EV000469", 1, "assessment",
                          "missed insulin during intercurrent",
                          "a lapse in diabetes treatment during intercurrent"),
        AsTheLapseIsNamed("EV000026", 6, "subjective",
                          "missed insulin doses during",
                          "missed metformin doses during"),
        AsTheLapseIsNamed("EV000039", 9, "assessment",
                          "missed insulin doses during",
                          "missed metformin doses during"),
        AsTheLapseIsNamed("EV000072", 10, "assessment",
                          "missed insulin doses during",
                          "missed metformin doses during"),
        AsTheLapseIsNamed("EV000235", 1, "subjective",
                          "missed several insulin doses during",
                          "missed several metformin doses during"),
        AsTheLapseIsNamed("EV000235", 1, "assessment",
                          "missed insulin doses in",
                          "missed metformin doses in"),
        AsTheLapseIsNamed("EV000235", 1, "ENCOUNTER_SUMMARY",
                          "insulin doses missed",
                          "metformin doses missed"),
        AsTheLapseIsNamed("EV000235", 1, "ENCOUNTER_SUMMARY",
                          "missed insulin most likely",
                          "missed metformin most likely"),
        AsTheLapseIsNamed("EV000238", 1, "assessment",
                          "missed insulin and possible",
                          "missed metformin and possible"),
        AsTheLapseIsNamed("EV000238", 1, "ENCOUNTER_SUMMARY",
                          "insulin doses missed",
                          "metformin doses missed"),
        AsTheLapseIsNamed("EV000238", 1, "ENCOUNTER_SUMMARY",
                          "missed insulin most likely",
                          "missed metformin most likely"),
        AsTheLapseIsNamed("EV000250", 1, "assessment",
                          "missed insulin and possible",
                          "missed metformin and possible"),
        AsTheLapseIsNamed("EV000256", 1, "subjective",
                          "missed her regular insulin doses during",
                          "missed her regular metformin doses during"),
        AsTheLapseIsNamed("EV000256", 1, "assessment",
                          "missed insulin doses in",
                          "missed metformin doses in"),
        AsTheLapseIsNamed("EV000256", 1, "ENCOUNTER_SUMMARY",
                          "insulin doses missed",
                          "metformin doses missed"),
        AsTheLapseIsNamed("EV000256", 1, "ENCOUNTER_SUMMARY",
                          "missed insulin most likely",
                          "missed metformin most likely"),
        AsTheLapseIsNamed("EV000262", 1, "subjective",
                          "missed his insulin doses during",
                          "missed his metformin doses during"),
        AsTheLapseIsNamed("EV000262", 1, "assessment",
                          "missed insulin doses acting",
                          "missed metformin doses acting"),
        AsTheLapseIsNamed("EV000262", 1, "ENCOUNTER_SUMMARY",
                          "insulin doses missed",
                          "metformin doses missed"),
        AsTheLapseIsNamed("EV000262", 1, "ENCOUNTER_SUMMARY",
                          "missed insulin most likely",
                          "missed metformin most likely"),
        AsTheLapseIsNamed("EV000271", 1, "subjective",
                          "missed her usual insulin doses while",
                          "has not taken her metformin or any other oral hypoglycaemic agent while"),
        AsTheLapseIsNamed("EV000271", 1, "subjective",
                          " and has not taken any oral hypoglycaemic agents", ""),
        AsTheLapseIsNamed("EV000271", 1, "assessment",
                          "missed insulin doses",
                          "missed metformin doses"),
        AsTheLapseIsNamed("EV000271", 1, "ENCOUNTER_SUMMARY",
                          "insulin doses missed",
                          "metformin doses missed"),
        AsTheLapseIsNamed("EV000271", 1, "ENCOUNTER_SUMMARY",
                          "missed insulin most likely",
                          "missed metformin most likely"),
        AsTheLapseIsNamed("EV000274", 1, "subjective",
                          "missed her insulin doses while",
                          "missed her metformin doses while"),
        AsTheLapseIsNamed("EV000274", 1, "assessment",
                          "missed insulin are the",
                          "missed metformin are the"),
        AsTheLapseIsNamed("EV000274", 1, "ENCOUNTER_SUMMARY",
                          "insulin doses missed",
                          "metformin doses missed"),
        AsTheLapseIsNamed("EV000274", 1, "ENCOUNTER_SUMMARY",
                          "missed insulin most likely",
                          "missed metformin most likely"),
        AsTheLapseIsNamed("EV000298", 1, "subjective",
                          "missed his usual insulin doses while",
                          "missed his usual metformin doses while"),
        AsTheLapseIsNamed("EV000298", 1, "assessment",
                          "missed insulin and possible",
                          "missed metformin and possible"),
        AsTheLapseIsNamed("EV000298", 1, "ENCOUNTER_SUMMARY",
                          "insulin doses missed",
                          "metformin doses missed"),
        AsTheLapseIsNamed("EV000298", 1, "ENCOUNTER_SUMMARY",
                          "missed insulin most likely",
                          "missed metformin most likely"),
        AsTheLapseIsNamed("EV000304", 1, "subjective",
                          "missed several insulin doses during",
                          "missed several metformin doses during"),
        AsTheLapseIsNamed("EV000304", 1, "assessment",
                          "missed insulin",
                          "missed metformin"),
        AsTheLapseIsNamed("EV000304", 1, "ENCOUNTER_SUMMARY",
                          "insulin doses missed",
                          "metformin doses missed"),
        AsTheLapseIsNamed("EV000304", 1, "ENCOUNTER_SUMMARY",
                          "missed insulin most likely",
                          "missed metformin most likely"),
        AsTheLapseIsNamed("EV000322", 1, "subjective",
                          "missed his usual insulin doses while",
                          "missed his usual metformin doses while"),
        AsTheLapseIsNamed("EV000322", 1, "assessment",
                          "missed insulin doses",
                          "missed metformin doses"),
        AsTheLapseIsNamed("EV000322", 1, "ENCOUNTER_SUMMARY",
                          "insulin doses missed",
                          "metformin doses missed"),
        AsTheLapseIsNamed("EV000322", 1, "ENCOUNTER_SUMMARY",
                          "missed insulin most likely",
                          "missed metformin most likely"),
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


def the_passage_holding(event: Dict[str, Any], item: Dict[str, Any],
                        field: str) -> Tuple[Dict[str, Any], str]:
    """Where one row's passage lives and what key it is under.

    Args:
        event: The visit the row names.
        item: The plan item the row names.
        field: A note field, or the plan's own summary.

    Returns:
        The mapping the passage sits in and the key it sits under.
    """
    if field == WHERE_THE_PLAN_SUMS_IT_UP:
        return item, "encounter_summary"
    return (event.get("note") or {}).get("note") or {}, field


def named(event: Dict[str, Any], item: Dict[str, Any], row: AsTheLapseIsNamed) -> bool:
    """Write one passage's lapse to the treatment its own patient is on, in place.

    Args:
        event: The visit whose note is rewritten in place.
        item: The plan item whose summary is rewritten in place.
        row: The field and the two readings of the passage.

    Returns:
        Whether the passage was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the passage does not blame the old lapse exactly once.
    """
    holder, key = the_passage_holding(event, item, row.field)
    written = holder.get(key) or ""
    if row.instead in written and row.was not in written:
        return False
    if written.count(row.was) != 1:
        msg = (f"{row.mrn} visit {row.at} {row.field} says {row.was!r} "
               f"{written.count(row.was)} times, not once")
        raise ValueError(msg)
    holder[key] = written.replace(row.was, row.instead)
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's notes blame lapses their own patients could have.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    chart_path = DATA_DIR / CHART_FILES[cohort]
    record_path = DATA_DIR / RECORD_FILES[cohort]
    chart = json.loads(chart_path.read_text(encoding="utf-8"))
    records = json.loads(record_path.read_text(encoding="utf-8"))
    by_record = {record["mrn_no"]: record for record in records}
    written = 0
    for row in AS_THE_LAPSE_IS_NAMED[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        item = the_plan_item_at(by_record.get(row.mrn) or {}, row.at)
        if event is None or item is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        written += named(event, item, row)
    if written and not dry_run:
        write(chart_path, chart)
        write(record_path, records)
    return {"a lapse in a treatment its patient is not on": written} if written else {}


def main() -> None:
    """Let every note blame a lapse its own patient could have had."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
