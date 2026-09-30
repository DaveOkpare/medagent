"""Check a rewritten encounter, and put it in place of the one a template library filled in.

The old encounter is being replaced outright, so nothing about it is protected. What is checked is
whether the new one is a record a laboratory and a clinician could actually have produced: every panel
complete, its numbers agreeing with each other, every abnormal flag agreeing with the range beside it,
and the diagnoses supported by the results that led to them.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import ValidationError

from data.lab_values import outside_range
from jobs.common.doubleword_batch_client import parsed_object, reply_text
from jobs.encounter_regeneration.build_batch_input import COHORTS, DATA_DIR
from jobs.event_timeline.parse_batch_output import assemble_timeline_event
from jobs.emr_refinement.parse_batch_output import _vitals_out_of_range
from sampling.audit_clinical_correlation import (
    broken_relationships,
    contradicted_expectations,
    incomplete_panels,
)
from schema.EMR import GeneratedEncounterNote


def _generated(refined: Dict[str, Any]) -> Optional[GeneratedEncounterNote]:
    """The reply as the shape stage 2 asks for, or `None` when it is not that shape."""
    try:
        return GeneratedEncounterNote.model_validate(refined)
    except ValidationError:
        return None


def rejection(event: Dict[str, Any]) -> Optional[str]:
    """Why this rewritten encounter cannot go into the record, or `None` when it can.

    Args:
        event: The assembled encounter, as it would be stored.

    Returns:
        A short reason, or `None`.
    """
    if not event["metadata"].get("diagnoses"):
        return "no diagnosis recorded"
    impossible = _vitals_out_of_range(event.get("vitals") or {})
    if impossible:
        return f"observations no patient could have: {impossible}"
    absent = next(iter(incomplete_panels(event)), None)
    if absent:
        return f"{absent[0]} reports none of {', '.join(absent[1][:3])}"
    broken = next(iter(broken_relationships(event)), None)
    if broken:
        return f"{broken[0]}: {broken[1]} does not hold"
    disagreeing = [metric.get("name") for panel in event.get("lab_results") or []
                   for metric in panel.get("metrics") or []
                   if outside_range(metric.get("observed_value"), metric.get("reference_range"))
                   not in (None, metric.get("is_abnormal"))]
    if disagreeing:
        return f"the abnormal flag on {disagreeing[0]} contradicts its own range"
    unsupported = next(iter(contradicted_expectations(event)), None)
    return f"a diagnosis its own numbers do not support: {unsupported}" if unsupported else None


def _planned(patient: Dict[str, Any], event_index: int) -> Optional[Dict[str, Any]]:
    """The plan item for one visit."""
    return next((item for item in patient.get("expected_event_timeline") or []
                 if item.get("event_index") == event_index), None)


def _stored(events: List[Dict[str, Any]], event: Dict[str, Any]) -> None:
    """Put the written encounter where the old one stood, or add it where the record held none."""
    for place, standing in enumerate(events):
        if standing["metadata"]["event_index"] == event["metadata"]["event_index"]:
            events[place] = event
            return
    events.append(event)


def merge(output_path: Path) -> Tuple[int, Dict[str, int]]:
    """Check every answer and put the ones that hold up into the record.

    Args:
        output_path: The downloaded batch output.

    Returns:
        (how many encounters were rewritten, counts of refusals by reason).
    """
    held = {cohort: (json.loads((DATA_DIR / files[0]).read_text(encoding="utf-8")),
                     json.loads((DATA_DIR / files[1]).read_text(encoding="utf-8")))
            for cohort, files in COHORTS.items()}
    by_mrn = {mrn: entry for patients, _ in held.values() for entry in patients for mrn in (entry["mrn_no"],)}
    written, refused = 0, {}
    for line in output_path.open(encoding="utf-8"):
        answer = json.loads(line)
        cohort, mrn, index = (str(answer.get("custom_id", "")).split(":") + ["", "", ""])[:3]
        generated = _generated(parsed_object(reply_text(answer)) or {})
        patient = by_mrn.get(mrn)
        planned = _planned(patient, int(index)) if patient and index.isdigit() else None
        if generated is None or planned is None:
            refused["no usable encounter in reply" if planned else "no such planned visit"] = refused.get(
                "no usable encounter in reply" if planned else "no such planned visit", 0) + 1
            continue
        event = assemble_timeline_event(mrn, int(index), planned, generated).model_dump(mode="json")
        reason = rejection(event)
        if reason:
            refused[reason] = refused.get(reason, 0) + 1
            continue
        _stored(held[cohort][1].setdefault(mrn, []), event)
        written += 1
    for cohort, files in COHORTS.items():
        (DATA_DIR / files[1]).write_text(json.dumps(held[cohort][1], indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    return written, refused
