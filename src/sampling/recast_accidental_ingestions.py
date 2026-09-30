"""
Recasts four children's hypoglycaemic comas as what they actually are: a swallowed tablet.

An adult template put a toddler on glibenclamide. Four visits read as a one-, three- and four-year-old
taking a prescribed sulfonylurea, on a background of stage five renal failure, and being sent home on
insulin or "a safer oral agent" -- none of the three children is diabetic, and none of them was ever on
a glucose-lowering drug.

The medicine in these notes is otherwise right, and a child who swallows a relative's sulfonylurea is
one of the commonest paediatric poisonings there is: the coma, the glucose of 1.2, the prolonged
hypoglycaemia from a drug with a long tail, the dextrose infusion and the hourly glucose all stand.
What changes is how the drug got into the child, and what happens afterwards -- no regimen to restart,
a day of watching for rebound, and the tablets locked away.

Each edit is written out in full rather than matched by pattern, so what the record says can be read
here beside what it said before. The corpus writes its hyphens and its thin spaces typographically, so
a sentence is located with those characters written plainly and spliced back into the original; a
phrase this expects and does not find is an error, not a no-op.

Usage:
    python src/sampling/recast_accidental_ingestions.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.clinical_text import in_plain_characters

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PATIENT_FILE = DATA_DIR / "patients.json"
EMR_FILE = DATA_DIR / "emr.json"

# What is said of a child who is on no glucose-lowering drug of his own, in place of restarting one.
NOTHING_TO_RESTART = ("He is on no glucose-lowering medicine of his own, so none is to be started; "
                      "watch for rebound hypoglycaemia for at least 24 hours after the dextrose is "
                      "stopped, since a sulfonylurea outlasts a single correction")


@dataclass(frozen=True)
class Recast:
    """One sentence as the record holds it, and as it should read."""

    mrn: str
    event_index: int
    before: str
    after: str


EDITS: Tuple[Recast, ...] = (
    # A three-year-old with sickle cell disease and asthma, brought in by his mother.
    Recast("PT000196", 11,
           "She noted he had been given his regular dose of glibenclamide earlier that day.",
           "She found an open strip of his grandmother's glibenclamide beside him and thinks he "
           "swallowed some of the tablets earlier that day."),
    Recast("PT000196", 11,
           "Discontinue glibenclamide immediately; arrange review by paediatric endocrinology for a "
           "safer oral agent (e.g., basal insulin or short‑acting analogue).",
           f"{NOTHING_TO_RESTART}."),
    Recast("PT000196", 11,
           "Emphasised never to miss meals while on sulfonylurea.",
           "Emphasised keeping his grandmother's tablets locked away and out of his reach."),
    Recast("PT000196", 11,
           "Follow‑up appointment with endocrine clinic in 1 week and routine sickle‑cell "
           "review in 2 weeks.",
           "Follow‑up appointment in the paediatric clinic in 1 week and routine sickle‑cell "
           "review in 2 weeks."),
    Recast("PT000196", 11,
           "found at home 2 hours before arrival after skipping dinner while taking glibenclamide",
           "found at home 2 hours before arrival after swallowing his grandmother's glibenclamide "
           "tablets, having skipped dinner"),
    Recast("PT000196", 11,
           "hourly glucose for at least 24 hours, stop glibenclamide and switch to a safer agent, "
           "renal function check",
           "hourly glucose for at least 24 hours, no glucose-lowering drug of his own to stop, renal "
           "function check"),
    # A four-year-old, twice: the emergency and the review that follows it.
    Recast("PT000247", 2,
           "He had taken his usual dose of glibenclamide earlier in the day.",
           "He had been playing near his grandmother's tablets earlier in the day, and several "
           "glibenclamide tablets are missing from the strip."),
    Recast("PT000247", 2,
           "1.3 Discontinue glibenclamide; initiate short‑acting insulin regimen only once renal "
           "function improves and a paediatric endocrinologist is consulted.",
           f"1.3 {NOTHING_TO_RESTART}."),
    Recast("PT000247", 2,
           "Family denies use of traditional medicines and confirms adherence to prescribed diabetic "
           "medication.",
           "Family denies use of traditional medicines, and confirms he takes no regular medicine of "
           "his own."),
    Recast("PT000247", 2,
           "Risk of recurrent hypoglycaemia while renal function remains impaired; need to adjust "
           "diabetic regimen.",
           "Risk of recurrent hypoglycaemia while the drug clears and renal function remains impaired."),
    Recast("PT000247", 2,
           "3.4 Schedule review with paediatric endocrine clinic within 1 week of discharge for "
           "medication optimisation.",
           "3.4 Schedule review in the paediatric clinic within 1 week of discharge, and a home visit "
           "to check how the family's medicines are stored."),
    Recast("PT000247", 2,
           "found at home about 30 minutes before arrival after skipping dinner while taking glibenclamide",
           "found at home about 30 minutes before arrival after swallowing his grandmother's "
           "glibenclamide tablets, having skipped dinner"),
    Recast("PT000247", 2,
           "hourly glucose for at least 24 hours, stop glibenclamide and switch to a safer agent, "
           "renal function check",
           "hourly glucose for at least 24 hours, no glucose-lowering drug of his own to stop, renal "
           "function check"),
    Recast("PT000247", 7,
           "She recalls that the coma occurred after a missed meal while on glibenclamide and is "
           "anxious about a repeat event.",
           "She recalls that the coma followed the tablets he swallowed and is anxious about a repeat "
           "event."),
    Recast("PT000247", 7,
           "Glibenclamide has been held; I will discuss with endocrinology the possibility of insulin "
           "or a renal‑safe oral agent.",
           "He is on no glucose-lowering medicine and none is indicated; the tablets he reached are now "
           "kept locked away."),
    Recast("PT000247", 7,
           "Outpatient follow‑up is scheduled for one week to review glucose control, renal "
           "parameters and growth.",
           "Outpatient follow‑up is scheduled for one week to review his glucose, renal parameters "
           "and growth."),
    Recast("PT000247", 7,
           "found at home an hour before arrival after skipping dinner while taking glibenclamide",
           "found at home an hour before arrival after swallowing his grandmother's glibenclamide "
           "tablets, having skipped dinner"),
    Recast("PT000247", 7,
           "hourly glucose for at least 24 hours, stop glibenclamide and switch to a safer agent, "
           "renal function check",
           "hourly glucose for at least 24 hours, no glucose-lowering drug of his own to stop, renal "
           "function check"),
    # A twenty-one-month-old.
    Recast("PT000337", 4,
           "He had missed his evening meal and had taken his prescribed glibenclamide dose earlier.",
           "He had missed his evening meal, and his mother later found his grandmother's glibenclamide "
           "strip open on the floor with tablets missing."),
    Recast("PT000337", 4,
           "3. Stop glibenclamide immediately; arrange endocrinology review for alternative "
           "glucose‑lowering regimen appropriate for renal impairment (e.g., low‑dose insulin).",
           f"3. {NOTHING_TO_RESTART}."),
    Recast("PT000337", 4,
           "Educate caregivers on never skipping meals while on sulfonylurea, recognising early "
           "hypoglycaemia signs",
           "Educate caregivers on keeping the grandmother's tablets locked away and out of reach, "
           "recognising early hypoglycaemia signs"),
    Recast("PT000337", 4,
           "for repeat renal panel and review of diabetes management plan",
           "for repeat renal panel and a check on how the family's medicines are stored"),
    Recast("PT000337", 4,
           "found at home 2 hours before arrival after skipping dinner while taking glibenclamide",
           "found at home 2 hours before arrival after swallowing his grandmother's glibenclamide "
           "tablets, having skipped dinner"),
    Recast("PT000337", 4,
           "hourly glucose for at least 24 hours, stop glibenclamide and switch to a safer agent, "
           "renal function check",
           "hourly glucose for at least 24 hours, no glucose-lowering drug of his own to stop, renal "
           "function check"),
)


def recast_visit(event: Dict[str, Any], plan_item: Dict[str, Any], edits: List[Recast]) -> int:
    """Apply one visit's recasts to its note and to the plan behind it.

    Args:
        event: The EMR event, corrected in place.
        plan_item: The plan item for the same visit, corrected in place.
        edits: The recasts for this visit.

    Returns:
        How many sentences changed.

    Raises:
        ValueError: If a sentence a recast expects is nowhere in the visit.
    """
    note = (event.get("note") or {}).get("note") or {}
    changed = 0
    for edit in edits:
        replaced = _replace_in_note(note, edit) + _replace_in_plan(plan_item, edit)
        if not replaced:
            msg = (f"{edit.mrn}:X{edit.event_index} does not say "
                   f"{edit.before[:60]!r}, so the recast cannot be applied")
            raise ValueError(msg)
        changed += replaced
    return changed


def _spliced(text: str, before: str, after: str) -> str:
    """Text with one sentence replaced, located character for character so typography does not matter.

    Args:
        text: The prose as recorded, with the corpus's own hyphens and thin spaces.
        before: The sentence as this module writes it.
        after: What it should read.

    Returns:
        The spliced text, unchanged when the sentence is not there.
    """
    at = in_plain_characters(text).find(in_plain_characters(before))
    return text if at < 0 else text[:at] + after + text[at + len(before):]


def _replace_in_note(note: Dict[str, Any], edit: Recast) -> int:
    """Replace one sentence wherever the note's prose says it."""
    changed = 0
    for field, written in note.items():
        if isinstance(written, str):
            settled = _spliced(written, edit.before, edit.after)
            changed += settled != written
            note[field] = settled
    return changed


def _replace_in_plan(plan_item: Dict[str, Any], edit: Recast) -> int:
    """Replace one sentence in the plan's summary and highlights."""
    changed = 0
    summary = plan_item.get("encounter_summary")
    if isinstance(summary, str):
        spliced = _spliced(summary, edit.before, edit.after)
        changed += spliced != summary
        plan_item["encounter_summary"] = spliced
    highlights = plan_item.get("key_highlights") or {}
    for field, listed in highlights.items():
        if isinstance(listed, list):
            settled = [_spliced(line, edit.before, edit.after) if isinstance(line, str) else line
                       for line in listed]
            changed += settled != listed
            highlights[field] = settled
    return changed


def recast_cohort(dry_run: bool) -> Counter:
    """Recast every listed visit as an accidental ingestion.

    Args:
        dry_run: Report without writing.

    Returns:
        Counter of how many sentences changed, by visit.
    """
    patients = json.loads(PATIENT_FILE.read_text(encoding="utf-8"))
    emr = json.loads(EMR_FILE.read_text(encoding="utf-8"))
    by_mrn = {row["mrn_no"]: row for row in patients}
    by_visit: Dict[Tuple[str, int], List[Recast]] = {}
    for edit in EDITS:
        by_visit.setdefault((edit.mrn, edit.event_index), []).append(edit)
    tally: Counter = Counter()
    for (mrn, event_index), edits in by_visit.items():
        event = next((item for item in emr.get(mrn) or []
                      if item["metadata"]["event_index"] == event_index), None)
        plan_item = next((item for item in (by_mrn.get(mrn) or {}).get("expected_event_timeline") or []
                          if item.get("event_index") == event_index), None)
        if event is None or plan_item is None:
            continue
        tally[f"{mrn}:X{event_index} recast as an accidental ingestion"] = recast_visit(
            event, plan_item, edits)
    if not dry_run and tally:
        PATIENT_FILE.write_text(json.dumps(patients, indent=2, ensure_ascii=False), encoding="utf-8")
        EMR_FILE.write_text(json.dumps(emr, indent=2, ensure_ascii=False), encoding="utf-8")
    return tally


def main() -> None:
    """Recasts the children's hypoglycaemic comas as swallowed tablets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    tally = recast_cohort(arguments.dry_run)
    print(f"{len(tally)} visits recast")
    for reason, count in tally.most_common():
        print(f"  {count:5d} sentences  {reason}")


if __name__ == "__main__":
    main()
