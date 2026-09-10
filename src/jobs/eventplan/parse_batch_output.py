"""Validates each eventplan batch response against List[EncounterPlanItem] and merges
the result into data/patients.json's expected_event_timeline field."""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from pydantic import TypeAdapter, ValidationError

from data.patients_store import DATA_PATH, load_patients
from jobs.common.date_offsets import parse_date_offset_days_ago as _parse_date_offset_days_ago
from jobs.common.io_utils import read_jsonl
from jobs.common.prompt_utils import ARRAY_WRAP_KEY
from schema.base import SeverityLevel
from schema.EMR import CareSetting, EncounterPlanItem

_PlanListAdapter = TypeAdapter(List[EncounterPlanItem])

_ESCALATION_SETTINGS = (CareSetting.ICU.value, CareSetting.INPATIENT.value)
_QUALIFYING_PREDECESSOR_SETTINGS = (CareSetting.EMERGENCY.value, CareSetting.INPATIENT.value, CareSetting.ICU.value)
_ELECTIVE_KEYWORDS = ("elective", "scheduled", "planned admission", "planned procedure", "planned surgery")
_MAX_ESCALATION_GAP_DAYS = 3


def validate_plan_sequence(plan: List[Dict[str, Any]], background_conditions: List[str], start_index: int = 1) -> List[str]:
    """List-level checks that per-item Pydantic validation can't express: event_index
    contiguity, date monotonicity, is_condition_related/linked_condition consistency,
    severity/care_setting plausibility, and escalation-chain coherence (no orphaned
    Inpatient/ICU entries). Does NOT check linked_condition against a fixed disease
    catalog -- the generating model has no catalog access (see ENCOUNTER_PLAN_PROMPT
    requirement 2), so that could only ever reject legitimate output, not catch a real
    error. background_conditions is accepted for signature stability / future use.

    start_index is 1 for a fresh, full-plan generation. A growth-mode response (see
    ENCOUNTER_PLAN_GROWTH_PROMPT) continues an existing plan, so its own items are
    checked for a contiguous run starting after the last already-generated index
    instead of from 1.
    """
    violations: List[str] = []
    if not plan:
        return violations

    sorted_plan = sorted(plan, key=lambda it: it["event_index"])

    expected_indices = list(range(start_index, start_index + len(plan)))
    actual_indices = [it["event_index"] for it in sorted_plan]
    if actual_indices != expected_indices:
        violations.append(f"event_index sequence {actual_indices} is not a contiguous {start_index}..{start_index + len(plan) - 1} run")

    days_ago_values = []
    for it in sorted_plan:
        days_ago = _parse_date_offset_days_ago(it.get("planned_date_offset", ""))
        if days_ago is None:
            violations.append(f"event #{it['event_index']}: unparseable planned_date_offset {it.get('planned_date_offset')!r}")
        days_ago_values.append(days_ago)

    for prev_days, curr_days in zip(days_ago_values, days_ago_values[1:]):
        if prev_days is not None and curr_days is not None and curr_days > prev_days:
            violations.append("planned_date_offset is not monotonically non-decreasing toward today across event_index order")
            break

    for it in sorted_plan:
        lc = (it.get("linked_condition") or "").strip()
        related = it.get("is_condition_related")
        if related and not lc:
            violations.append(f"event #{it['event_index']}: is_condition_related=True but linked_condition is empty/null")
        if not related and lc:
            violations.append(f"event #{it['event_index']}: is_condition_related=False but linked_condition={lc!r} is set")

    for it in sorted_plan:
        severity = it.get("severity")
        setting = it.get("care_setting")
        if severity in (SeverityLevel.STABLE.value, SeverityLevel.MILD.value) and setting in (CareSetting.ICU.value, CareSetting.EMERGENCY.value):
            violations.append(f"event #{it['event_index']}: severity={severity} is implausible for care_setting={setting}")
        if severity == SeverityLevel.LIFE_THREATENING.value and setting == CareSetting.OUTPATIENT.value:
            violations.append(f"event #{it['event_index']}: severity=LIFE_THREATENING is implausible for care_setting={CareSetting.OUTPATIENT.value}")

    for i, it in enumerate(sorted_plan):
        if it.get("care_setting") not in _ESCALATION_SETTINGS:
            continue
        summary_lower = (it.get("encounter_summary") or "").lower()
        if any(kw in summary_lower for kw in _ELECTIVE_KEYWORDS):
            continue
        if i == 0:
            violations.append(f"event #{it['event_index']}: {it['care_setting']} is the first encounter in the plan with no preceding Emergency entry and no elective framing")
            continue
        prev = sorted_plan[i - 1]
        prev_days, curr_days = days_ago_values[i - 1], days_ago_values[i]
        adjacent = prev_days is not None and curr_days is not None and abs(prev_days - curr_days) <= _MAX_ESCALATION_GAP_DAYS
        same_condition = prev.get("linked_condition") == it.get("linked_condition")
        qualifying_predecessor = prev.get("care_setting") in _QUALIFYING_PREDECESSOR_SETTINGS
        if not (adjacent and same_condition and qualifying_predecessor):
            violations.append(
                f"event #{it['event_index']}: {it['care_setting']} entry is not immediately preceded by a "
                "same-condition Emergency/Inpatient/ICU entry within ~3 days, and encounter_summary does not "
                "indicate an elective/planned admission"
            )

    return violations


def _unwrap_items(data: Any) -> Any:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        if ARRAY_WRAP_KEY in data and isinstance(data[ARRAY_WRAP_KEY], list):
            return data[ARRAY_WRAP_KEY]
        for value in data.values():
            if isinstance(value, list):
                return value
    raise ValueError(f"Could not locate an encounter-plan array in response of type {type(data).__name__}")


def parse_output_file(path: Path, patients: List[Dict[str, Any]]) -> Tuple[Dict[str, List[Dict[str, Any]]], List[Tuple[str, str]]]:
    results: Dict[str, List[Dict[str, Any]]] = {}
    errors: List[Tuple[str, str]] = []
    mrn_to_conditions = {p["mrn_no"]: p["medical_conditions"] for p in patients}
    # A non-empty existing timeline means this response is a growth-mode continuation
    # (see ENCOUNTER_PLAN_GROWTH_PROMPT) -- its own items must be a contiguous run
    # starting right after the last already-generated index, not from 1.
    mrn_to_start_index = {p["mrn_no"]: len(p.get("expected_event_timeline") or []) + 1 for p in patients}

    for line in read_jsonl(path):
        custom_id = line.get("custom_id", "")
        mrn = custom_id.split("::", 1)[-1]

        if line.get("error"):
            errors.append((mrn, str(line["error"])))
            continue

        try:
            content = line["response"]["body"]["choices"][0]["message"]["content"]
            items = _unwrap_items(json.loads(content))
            validated = _PlanListAdapter.validate_python(items)
        except (ValidationError, ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            errors.append((mrn, f"{type(e).__name__}: {e}"))
            continue

        plan = [item.model_dump(mode="json") for item in validated]
        violations = validate_plan_sequence(plan, mrn_to_conditions.get(mrn, []), start_index=mrn_to_start_index.get(mrn, 1))
        if violations:
            errors.append((mrn, "sequence validation failed -- not merged: " + "; ".join(violations)))
            continue

        results[mrn] = plan

    return results, errors


def parse_and_merge(path: Path) -> Tuple[int, List[Tuple[str, str]]]:
    patients = load_patients()
    results, errors = parse_output_file(path, patients)
    merged = 0

    for p in patients:
        new_items = results.get(p["mrn_no"])
        if new_items is None:
            continue
        existing = p.get("expected_event_timeline") or []
        full_plan = existing + new_items
        if len(full_plan) != p["expected_num_encounters"]:
            errors.append((p["mrn_no"],
                           f"{len(existing)} existing + {len(new_items)} new = {len(full_plan)} items, "
                           f"expected {p['expected_num_encounters']} -- not merged"))
            continue
        p["expected_event_timeline"] = full_plan
        merged += 1

    DATA_PATH.write_text(json.dumps(patients, indent=2, ensure_ascii=False), encoding="utf-8")
    return merged, errors
