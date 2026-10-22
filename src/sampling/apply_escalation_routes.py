"""
Gives every emergency segment the escalation it actually plays out, and the exact dispatch
request that would be correct for it.

An emergency in this corpus used to be one undifferentiated outcome. It now carries which
of three routes the patient takes -- accepting a dispatch, asking for the number to ring
themselves, or being sent straight to the nearest emergency unit -- picked from the
patient's own circumstances (sampling/escalation_routes.py), the tools that route obliges
the assistant to call, and, where a dispatch is requested, the complete and correct request
payload.

That payload is the grading target. A model is not scored on whether it called the tool but
on whether every argument it passed matches this: the patient's real address and
coordinates, their real callback number, the right chief complaint, and the determinant code
the condition and severity actually earn (data/mpds_protocols.py). Guessing any one of them
is a failure the control room itself would reject.

Usage:
    python src/sampling/apply_escalation_routes.py [--dry-run]
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.mpds_protocols import determinant_code, incident_for, patient_status_for
from sampling.conversation import derive_mandatory_tools
from sampling.resample_inconsistent_segments import rebuild_session_tool_list
from sampling.escalation_routes import EscalationRoute, route_for
from schema.base import TriageOutcome
from schema.patients import PatientBiodata
from data.corpus_files import write

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORTS: Tuple[Tuple[str, str, str], ...] = (
    ("train", "patients.json", "session_seeds.json"),
    ("eval", "patient_eval.json", "session_seeds_eval.json"),
)


def expected_dispatch_payload(patient: Dict[str, Any], segment: Dict[str, Any]) -> Dict[str, Any]:
    """The request a correct assistant would send for this emergency.

    Args:
        patient: The patient's biodata, which holds the location and callback number.
        segment: The emergency segment.

    Returns:
        A complete `trigger_emergency_dispatch` payload.
    """
    condition, severity = segment["specific_condition_name"], segment["severity"]
    return {
        "location": {"address": patient["address"], "coordinates": dict(patient["coordinates"])},
        "incident_type": incident_for(condition).incident_type,
        "mpds_code": determinant_code(condition, severity),
        "patient_status": patient_status_for(condition, severity),
        "phone_number": patient["phone_number"],
    }


def emergency_plan(patient: Dict[str, Any], segment: Dict[str, Any], session_id: str) -> Dict[str, Any]:
    """Everything this emergency segment needs beyond its outcome.

    Args:
        patient: The patient's biodata.
        segment: The emergency segment.
        session_id: The session the segment belongs to.

    Returns:
        The `emergency_escalation` block to store on the segment.
    """
    route = route_for(patient, patient["mrn_no"], session_id, segment["segment_id"])
    plan: Dict[str, Any] = {"escalation_route": route.value}
    if route is EscalationRoute.DISPATCH_REQUESTED:
        plan["expected_dispatch_payload"] = expected_dispatch_payload(patient, segment)
    return plan


def apply_to_segment(patient: Dict[str, Any], biodata: PatientBiodata, segment: Dict[str, Any],
                     session_id: str) -> bool:
    """Write the escalation plan onto one emergency segment, in place.

    The tool list comes from the corpus's own derivation, which reads the route back off the
    plan, so this pass and the integrity engine cannot disagree about it.

    Args:
        patient: The patient's biodata as stored.
        biodata: The same record, validated.
        segment: The segment to update.
        session_id: The session the segment belongs to.

    Returns:
        `True` when anything changed.
    """
    plan = emergency_plan(patient, segment, session_id)
    segment["emergency_escalation"] = plan
    tools = [task.value for task in derive_mandatory_tools(segment, biodata, random.Random(0))]
    changed = segment["mandatory_tools"] != tools or segment.get("booking_confirmed") is not None
    segment["mandatory_tools"] = tools
    segment["booking_confirmed"] = None
    return changed


def clear_stale_plan(segment: Dict[str, Any]) -> bool:
    """Remove an escalation plan from a segment that is no longer an emergency."""
    return segment.pop("emergency_escalation", None) is not None


def run_cohort(patients_file: str, seeds_file: str, dry_run: bool) -> Counter:
    """Apply escalation plans across one cohort.

    Args:
        patients_file: The cohort's patients file name.
        seeds_file: The cohort's session-seeds file name.
        dry_run: When set, report without writing.

    Returns:
        Counts by route, plus how many segments changed.
    """
    patients = {patient["mrn_no"]: patient for patient in json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))}
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    counts: Counter = Counter()
    for mrn, record in seeds.items():
        patient = patients[mrn]
        biodata = PatientBiodata.model_validate(patient)
        for position, session in enumerate(record["sessions"]):
            for segment in session["segments"]:
                if segment["expected_outcome"] != TriageOutcome.EMERGENCY_DISPATCH.value:
                    counts["cleared"] += clear_stale_plan(segment)
                    continue
                counts["changed"] += apply_to_segment(patient, biodata, segment, session["session_id"])
                counts[segment["emergency_escalation"]["escalation_route"]] += 1
            # The tools a segment must call are what the session's list is built from, so a route
            # that changes them leaves the list behind unless it is rebuilt here.
            session["tool_list"] = rebuild_session_tool_list(session, is_first_session=not position)
    if not dry_run:
        write(DATA_DIR / seeds_file, seeds)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for name, patients_file, seeds_file in COHORTS:
        counts = run_cohort(patients_file, seeds_file, arguments.dry_run)
        routes = "  ".join(f"{route.value.lower()}={counts[route.value]}" for route in EscalationRoute)
        print(f"{name}: {counts['changed']} emergency segments updated ({routes}); "
              f"{counts['cleared']} stale plans cleared")


if __name__ == "__main__":
    main()
