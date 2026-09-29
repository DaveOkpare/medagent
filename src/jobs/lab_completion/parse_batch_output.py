"""Check a completed report, and put it in place of the short one.

The results already recorded are established. Everything else the laboratory hands back is new, so it
is checked for the things that make a printout believable: nothing established altered, every
parameter present, the numbers agreeing with each other and with the range beside each of them, and
the diagnoses still supported by the results that led to them.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import ValidationError

from data.emr_refinement_seeds import canonical_panel, specimen_for
from data.lab_values import outside_range
from jobs.common.doubleword_batch_client import parsed_object, reply_text
from jobs.emr_refinement.parse_batch_output import _metric_values
from jobs.lab_completion.build_batch_input import COHORTS, DATA_DIR
from sampling.audit_clinical_correlation import (
    broken_relationships,
    contradicted_expectations,
    incomplete_panels,
)
from schema.EMR import LabInvestigationReport

MAX_COMPLAINT_CHARS = 90


def _dicts(value: Any) -> List[Dict[str, Any]]:
    """Only the dictionaries in what should have been a list of them."""
    return [entry for entry in value if isinstance(entry, dict)] if isinstance(value, list) else []


def settled(panels: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The reported panels under the names and containers the record keeps them by."""
    for panel in panels:
        panel["panel_name"] = canonical_panel(str(panel.get("panel_name")))
        panel["specimen"] = specimen_for(panel.get("specimen"), panel["panel_name"])
        if not panel.get("day"):
            panel.pop("day", None)
        if not panel.get("indication"):
            panel.pop("indication", None)
    return panels


def _lost_results(reported: List[Dict[str, Any]], event: Dict[str, Any]) -> Optional[str]:
    """A result the report no longer carries, or `None` when every one survived."""
    established = _metric_values(event.get("lab_results") or [])
    kept = _metric_values(reported)
    lost = [metric for metric, values in established.items() if not values <= kept.get(metric, set())]
    return lost[0] if lost else None


def _shape_complaint(reported: List[Dict[str, Any]]) -> Optional[str]:
    """What the reported panels fail to be, or `None` when they are all reports."""
    for panel in reported:
        try:
            LabInvestigationReport.model_validate(panel)
        except ValidationError as complaint:
            first = complaint.errors()[0]
            where = ".".join(str(part) for part in first["loc"] if not isinstance(part, int))
            return f"would not validate: {where} {first['msg']}"[:MAX_COMPLAINT_CHARS]
    return None


def rejection(reported: List[Dict[str, Any]], event: Dict[str, Any]) -> Optional[str]:
    """Why this completed report cannot go into the record, or `None` when it can.

    Args:
        reported: The panels the laboratory handed back, already settled.
        event: The encounter as it stands.

    Returns:
        A short reason, or `None`.
    """
    if len(reported) != len(event.get("lab_results") or []):
        return "a different number of panels came back"
    lost = _lost_results(reported, event)
    if lost:
        return f"changed or dropped the recorded result for {lost}"
    misshapen = _shape_complaint(reported)
    if misshapen:
        return misshapen
    candidate = {**event, "lab_results": reported}
    absent = next(iter(incomplete_panels(candidate)), None)
    if absent:
        return f"{absent[0]} still reports none of {', '.join(absent[1][:3])}"
    broken = next(iter(broken_relationships(candidate)), None)
    if broken:
        return f"{broken[0]}: {broken[1]} does not hold"
    disagreeing = [metric.get("name") for panel in reported for metric in panel.get("metrics") or []
                   if outside_range(metric.get("observed_value"), metric.get("reference_range"))
                   not in (None, metric.get("is_abnormal"))]
    if disagreeing:
        return f"the abnormal flag on {disagreeing[0]} contradicts its own range"
    unsupported = next(iter(contradicted_expectations(candidate)), None)
    return f"a diagnosis its own numbers do not support: {unsupported}"[:MAX_COMPLAINT_CHARS] \
        if unsupported else None


def merge(output_path: Path) -> Tuple[int, Dict[str, int]]:
    """Check every answer and put the reports that hold up into the record.

    Args:
        output_path: The downloaded batch output.

    Returns:
        (how many visits had their report completed, counts of refusals by reason).
    """
    emr = {cohort: json.loads((DATA_DIR / files[1]).read_text(encoding="utf-8"))
           for cohort, files in COHORTS.items()}
    completed, refused = 0, {}
    for line in output_path.open(encoding="utf-8"):
        answer = json.loads(line)
        cohort, mrn, index = (str(answer.get("custom_id", "")).split(":") + ["", "", ""])[:3]
        events = emr.get(cohort, {}).get(mrn) or []
        event = next((item for item in events if str(item["metadata"]["event_index"]) == index), None)
        reported = settled(_dicts((parsed_object(reply_text(answer)) or {}).get("lab_results")))
        reason = ("no such visit" if event is None else
                  "no panels in reply" if not reported else rejection(reported, event))
        if reason:
            refused[reason] = refused.get(reason, 0) + 1
            continue
        event["lab_results"] = reported
        completed += 1
    for cohort, files in COHORTS.items():
        (DATA_DIR / files[1]).write_text(json.dumps(emr[cohort], indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    return completed, refused
