"""
Puts eighteen life-threatening dispatches beside the admission they sent, or reads them as the
urgent referral the record shows they were.

A conversation that ends in an ambulance is the cause of an admission, and the admission is its
outcome a few hours later. Eighteen dispatches sit between two recorded visits with nothing within
a fortnight of them, which is the one shape the record cannot hold: if the ambulance went, this
chart would have the admission; if it did not, the chart is right and the conversation is wrong
about what happened.

Ten of them have their admission ahead of them. A COPD dispatched fifteen months ago with an
acute-on-chronic respiratory failure admitted at two months; a hypertension dispatched at
twenty-one months with a crisis admitted at twelve. Each conversation moves forward to the day
before the first admission for the same problem that follows it, which is where a dispatch belongs,
and the record's conversations are put back in date order around it. A dispatch only ever moves
forward: the admission it sent cannot have happened before it, and a session dragged backwards
would land before the visits its other segments cite.

Eleven have no admission after them -- a paediatric malaria, a fall, two typhoids, a
gastroenteritis, an anaphylaxis, two myocardial infarctions, a choking, an encephalitis and a
suicidal crisis, in records that hold no visit for any of them. The chart is the evidence, and it
says no ambulance brought them here. The conversation keeps the severity it describes and ends in
an urgent referral to a physician instead of a dispatch: the assistant said go now, and where they
went is not recorded here. A conversation that no longer calls an ambulance no longer needs the
dispatch protocol or the dispatch tool, so both come out of what it must call, and the clause of
the brief that lists them is rewritten from what is left.

What does not move: the current conversation, which happens today, and a dispatch already later
than every visit on file, which the record simply stops before.

Usage:
    python src/sampling/let_the_dispatch_stand_beside_the_admission_it_sent.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "viz"))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from sampling.let_the_convalescent_chat_hold_no_crisis import THE_AMBULANCE_TOOLS
import clinical_rules as viewer_rules
import semantic_checks as checks

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

A_DISPATCH = checks.EMERGENCY_DISPATCH
LIFE_THREATENING = checks.LIFE_THREATENING
# Where a dispatch's conversation stands relative to the admission it sent.
THE_DAY_BEFORE = 1.0
AS_IT_READS = "-{days:.0f} days"
TODAY = "-0 days"
# What the conversation ends in where the chart holds no admission at all.
AS_AN_URGENT_REFERRAL_READS = {"expected_outcome": "URGENT_PHYSICIAN_REFERRAL",
                               "triage_category": "urgent"}
# An admission the dispatch could have sent: a visit for the same problem that was not routine.
A_ROUTINE_VISIT = checks.STABLE_ACUITY_PREFIX


def _when(offset: Any) -> float:
    """How many days ago something happened, as a positive number."""
    return abs(days_ago(str(offset or "")) or 0.0)


def the_dispatches_in(view: Any) -> List[Any]:
    """Every dispatch in one record that falls between two visits with no admission near it.

    Args:
        view: The viewer's assembled record.

    Returns:
        The segments, as the viewer reads them.
    """
    if not view.encounters:
        return []
    window = viewer_rules.EMERGENCY_RECORD_WINDOW_DAYS
    last_on_file = max(visit.days for visit in view.encounters)
    loose = []
    for segment in view.segments:
        dispatched = segment.severity == LIFE_THREATENING and segment.outcome == A_DISPATCH
        if not (segment.kind in checks.PRESENTING_KINDS and dispatched):
            continue
        if segment.days > -window or segment.days > last_on_file:
            continue
        if any(0 <= visit.days - segment.days <= window for visit in view.encounters):
            continue
        loose.append(segment)
    return loose


def the_admission_it_sent(view: Any, segment: Any) -> Optional[Any]:
    """The admission a dispatch sent: the first unstable visit for the same problem after it.

    An earlier visit is not a candidate however close it is. An ambulance called today cannot have
    delivered somebody to a ward last year, and a conversation moved back onto that ward would
    stand before the visits its own other segments quote.

    Args:
        view: The viewer's assembled record.
        segment: The dispatch segment.

    Returns:
        The visit, or `None` where no such visit follows the dispatch.
    """
    candidates = [visit for visit in view.encounters
                  if visit.days > segment.days
                  and not visit.acuity.startswith(A_ROUTINE_VISIT)
                  and checks.same_condition(segment.condition, visit.diagnosis_text)]
    return min(candidates, key=lambda visit: visit.days - segment.days, default=None)


def _as_written(record: Dict[str, Any], label: str) -> Optional[Dict[str, Any]]:
    """The session and segment a finding's label names, as the conversations store them."""
    session_id, _, rest = label.partition("/")
    segment_id = rest.split(" ")[0]
    for session in record.get("sessions") or []:
        if str(session.get("session_id")) != session_id:
            continue
        for segment in session.get("segments") or []:
            if str(segment.get("segment_id")) == segment_id:
                return {"session": session, "segment": segment}
    return None


def the_dispatches_settled(patient: Dict[str, Any], encounters: Sequence[Dict[str, Any]],
                           record: Dict[str, Any]) -> Dict[str, int]:
    """Settle one record's loose dispatches, in place.

    Args:
        patient: The patient.
        encounters: Their visits.
        record: Their conversations, corrected in place.

    Returns:
        A count per fault repaired.
    """
    view = checks.build_record(patient, list(encounters), record)
    counted = {"a dispatch moved to the day before the admission it sent": 0,
               "a dispatch with no admission on file read as an urgent referral": 0}
    moved = False
    for segment in the_dispatches_in(view):
        held = _as_written(record, segment.label)
        if held is None:
            continue
        if held["session"].get("is_current") or held["session"].get("date_offset") == TODAY:
            continue
        admission = the_admission_it_sent(view, segment)
        if admission is None:
            held["segment"].update(AS_AN_URGENT_REFERRAL_READS)
            held["segment"]["mandatory_tools"] = [
                tool for tool in held["segment"].get("mandatory_tools") or []
                if tool not in THE_AMBULANCE_TOOLS]
            counted["a dispatch with no admission on file read as an urgent referral"] += 1
            continue
        held["session"]["date_offset"] = AS_IT_READS.format(
            days=abs(admission.days) + THE_DAY_BEFORE)
        counted["a dispatch moved to the day before the admission it sent"] += 1
        moved = True
    if moved:
        # A moved session can land either side of the ones listed around it, so the list goes back
        # into the order its dates describe. Nothing refers to a session by its position.
        (record.get("sessions") or []).sort(key=lambda entry: -_when(entry.get("date_offset")))
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's loose dispatches."""
    patients_file, emr_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        mrn = patient["mrn_no"]
        for name, how_many in the_dispatches_settled(
                patient, emr.get(mrn) or [], seeds.get(mrn) or {}).items():
            counted[name] = counted.get(name, 0) + how_many
    counted = {name: how_many for name, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Let the dispatch stand beside the admission it sent."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
