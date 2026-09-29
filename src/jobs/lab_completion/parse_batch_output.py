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

from data.clinical_text import as_name, folded
from data.emr_refinement_seeds import canonical_panel, specimen_for
from data.lab_panels import parameter_named
from data.lab_values import outside_range
from jobs.common.doubleword_batch_client import parsed_object, reply_text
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
    """The reported panels under the names, containers and flags the record keeps them by.

    An abnormal flag is not an independent fact -- it is whether the value falls outside the range
    beside it -- so it is computed rather than taken on trust, and a report is not turned away over a
    field that can be derived from the two numbers next to it.

    Args:
        panels: The panels as the laboratory handed them back, corrected in place.

    Returns:
        The same panels.
    """
    for panel in panels:
        panel["panel_name"] = canonical_panel(str(panel.get("panel_name")))
        panel["specimen"] = specimen_for(panel.get("specimen"), panel["panel_name"])
        if not panel.get("day"):
            panel.pop("day", None)
        if not panel.get("indication"):
            panel.pop("indication", None)
        for metric in _dicts(panel.get("metrics")):
            abnormal = outside_range(metric.get("observed_value"), metric.get("reference_range"))
            if abnormal is not None:
                metric["is_abnormal"] = abnormal
    return panels


def _values_by_parameter(panels: List[Dict[str, Any]]) -> Dict[str, set]:
    """Every recorded value, keyed by the parameter it measures rather than by how it was written.

    The completion is asked to name each parameter as the panel names it, so a result the record kept
    under `platelets` comes back as `Platelet Count`. Keying on the written name would read that as the
    result having been dropped.

    Args:
        panels: An encounter's laboratory reports.

    Returns:
        The folded values recorded for each parameter.
    """
    collected: Dict[str, set] = {}
    for panel in panels:
        named = canonical_panel(str(panel.get("panel_name")))
        for metric in _dicts(panel.get("metrics")):
            parameter = parameter_named(metric.get("name"), named) or as_name(metric.get("name"))
            collected.setdefault(parameter, set()).add(folded(str(metric.get("observed_value"))))
    return collected


def _lost_results(reported: List[Dict[str, Any]], event: Dict[str, Any]) -> Optional[str]:
    """A result the report no longer carries, or `None` when every one survived."""
    established = _values_by_parameter(event.get("lab_results") or [])
    kept = _values_by_parameter(reported)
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


def by_report(reported: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    """The returned reports, keyed by the place in the visit each came from.

    A monitored admission holds the same test several times, so a report is identified by where it sits
    among the visit's reports rather than by its name.

    Args:
        reported: The reports the laboratory handed back.

    Returns:
        Place among the visit's reports to the report, with the identifier taken back out.
    """
    keyed: Dict[int, Dict[str, Any]] = {}
    for panel in reported:
        place = panel.get("report_id")
        if isinstance(place, int) and not isinstance(place, bool):
            keyed[place] = {key: value for key, value in panel.items() if key != "report_id"}
    return keyed


def with_reports(event: Dict[str, Any], returned: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    """The visit as it would stand with those reports in place of the ones they replace.

    Args:
        event: The encounter as it stands.
        returned: The reports, keyed by place.

    Returns:
        A copy of the encounter carrying them.
    """
    panels = list(event.get("lab_results") or [])
    for place, panel in returned.items():
        panels[place] = panel
    return {**event, "lab_results": panels}


def rejection(reported: List[Dict[str, Any]], event: Dict[str, Any]) -> Optional[str]:
    """Why these completed reports cannot go into the record, or `None` when they can.

    Only the reports handed back are judged. The visit's other reports were asked for in another
    request, or were complete already, and holding this answer to them would refuse it for something it
    was never given.

    Args:
        reported: The reports the laboratory handed back, already settled.
        event: The encounter as it stands.

    Returns:
        A short reason, or `None`.
    """
    returned = by_report(reported)
    standing = event.get("lab_results") or []
    if not returned or any(place >= len(standing) for place in returned):
        return "the reports came back without saying which they are"
    for place, panel in returned.items():
        lost = _lost_results([panel], {"lab_results": [standing[place]]})
        if lost:
            return f"changed or dropped the recorded result for {lost}"
    misshapen = _shape_complaint(list(returned.values()))
    if misshapen:
        return misshapen
    answered = {"metadata": event["metadata"], "lab_results": list(returned.values())}
    absent = next(iter(incomplete_panels(answered)), None)
    if absent:
        return f"{absent[0]} still reports none of {', '.join(absent[1][:3])}"
    broken = next(iter(broken_relationships(answered)), None)
    if broken:
        return f"{broken[0]}: {broken[1]} does not hold"
    unsupported = next(iter(contradicted_expectations(with_reports(event, returned))), None)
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
        event["lab_results"] = with_reports(event, by_report(reported))["lab_results"]
        completed += 1
    for cohort, files in COHORTS.items():
        (DATA_DIR / files[1]).write_text(json.dumps(emr[cohort], indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    return completed, refused
