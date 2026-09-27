"""Check a refinement against the record it refines, and merge the ones that hold up.

The refinement adds depth; it must not quietly change what was already established. Every check
here exists because a model given a chart to fill can also, given the chance, move a diagnosis,
round a laboratory value, or invent a stay longer than the observations it charted.

`event_index` is never touched: the encounter is found by it and enriched in place, so every chat
segment that points at it keeps pointing at the same visit.
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from data.emr_refinement_seeds import canonical_panel
from jobs.common.together_batch_client import parsed_object, reply_text
from jobs.emr_refinement.build_batch_input import COHORTS, DATA_DIR, DISCHARGE_NOTE, is_admission

# A chart with fewer rounds than this is not a chart.
MIN_ROUNDS_PER_DAY = 2
# Physiology a human being can have. Anything outside these is a typing slip, not a sick patient.
PLAUSIBLE = {"PR": (25, 230), "RR": (6, 80), "Temp_celsius": (28.0, 43.0), "oxygen_saturation_pct": (40, 100)}


def _metric_values(panels: List[Dict[str, Any]]) -> Dict[Tuple[str, str], set]:
    """Every recorded value, keyed by panel and metric.

    A serial panel holds the same metric once per draw, so this collects a set per key: a refinement
    preserves an established result by carrying it as one of the draws, not as the only one.
    """
    collected: Dict[Tuple[str, str], set] = {}
    for panel in panels or []:
        for metric in panel.get("metrics") or []:
            key = (canonical_panel(str(panel.get("panel_name"))), str(metric.get("name")))
            collected.setdefault(key, set()).add(str(metric.get("observed_value")))
    return collected


def _vitals_out_of_range(vitals: Dict[str, Any]) -> Optional[str]:
    """The first vital sign no patient could have, or `None`."""
    for name, (low, high) in PLAUSIBLE.items():
        value = vitals.get(name)
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            return f"{name} is not a number"
        if not low <= number <= high:
            return f"{name} of {value} is outside anything survivable"
    return None


def _chart_problem(refined: Dict[str, Any], event: Dict[str, Any]) -> Optional[str]:
    """What is wrong with the observation chart, or `None`."""
    chart, nights = refined.get("observation_chart") or [], refined.get("length_of_stay_days")
    if not chart:
        return "no observation chart"
    if not isinstance(nights, int) or nights < 1:
        return "no length of stay"
    # A stay of N nights touches N+1 calendar days: admitted on day 1, discharged on day N+1. The
    # discharge day may hold a single round before the patient goes home.
    days, required = {round_.get("day") for round_ in chart}, set(range(1, nights + 1))
    if not required <= days <= required | {nights + 1}:
        return f"chart covers days {sorted(days)} of a {nights}-night stay"
    for day in sorted(required):
        if sum(1 for round_ in chart if round_.get("day") == day) < MIN_ROUNDS_PER_DAY:
            return f"day {day} has fewer than {MIN_ROUNDS_PER_DAY} rounds"
    for round_ in chart:
        wrong = _vitals_out_of_range(round_.get("vitals") or {})
        if wrong:
            return f"day {round_.get('day')} {round_.get('clock_time')}: {wrong}"
    balance_days = {entry.get("day") for entry in refined.get("fluid_balance") or []}
    if balance_days - days:
        return f"fluid balance charted for days the stay does not have: {sorted(balance_days - days)}"
    return None


def rejection(refined: Dict[str, Any], event: Dict[str, Any]) -> Optional[str]:
    """Why this refinement cannot be trusted into the record, or `None` when it can.

    Args:
        refined: The model's proposed enrichment.
        event: The encounter as it stands.

    Returns:
        A short reason, or `None`.
    """
    note = (event.get("note") or {}).get("note") or {}
    written = refined.get("note")
    if not isinstance(written, dict) or set(written) != set(note):
        return "note fields differ"
    if any(not str(value or "").strip() and str(note.get(field) or "").strip() for field, value in written.items()):
        return "empties a note field the original had filled"
    if len(" ".join(str(v) for v in written.values())) < len(" ".join(str(v) for v in note.values())):
        return "note is shorter than the one it refines"
    established = _metric_values(event.get("lab_results") or [])
    kept = _metric_values(refined.get("lab_results") or [])
    lost = [key for key, values in established.items() if not values <= kept.get(key, set())]
    if lost:
        return f"changed or dropped the recorded result for {lost[0][0]} / {lost[0][1]}"
    if len(refined.get("imaging_results") or []) < len(event.get("imaging_results") or []):
        return "dropped an imaging study"
    if not is_admission(event):
        return None
    wrong = _chart_problem(refined, event)
    if wrong:
        return wrong
    return _discharge_problem(refined) if event["note"].get("note_type") == DISCHARGE_NOTE else None


ADMISSION_NUMBERS = re.compile(r"admission[^.]*\d", re.I)
DISCHARGE_NUMBERS = re.compile(r"discharge[^.]*?\d", re.I)
STAY_LENGTH = re.compile(r"day \d|\d+ days?|\d+ nights?", re.I)


def _discharge_problem(refined: Dict[str, Any]) -> Optional[str]:
    """What a discharge summary still fails to tell the next clinician, or `None`."""
    written = " ".join(str(value) for value in refined["note"].values())
    if not ADMISSION_NUMBERS.search(written):
        return "discharge summary with no observations at admission"
    if not DISCHARGE_NUMBERS.search(written):
        return "discharge summary with no observations at discharge"
    if not STAY_LENGTH.search(written):
        return "discharge summary that never says how long the stay was"
    return None


def _merged(refined: Dict[str, Any], event: Dict[str, Any]) -> None:
    """Write one accepted refinement into the encounter, in place, index untouched."""
    event["note"]["note"] = {field: str(value).strip() for field, value in refined["note"].items()}
    for panel in refined.get("lab_results") or []:
        panel["panel_name"] = canonical_panel(str(panel.get("panel_name")))
    event["lab_results"] = refined.get("lab_results") or event.get("lab_results") or []
    event["imaging_results"] = refined.get("imaging_results") or event.get("imaging_results") or []
    if is_admission(event):
        event["length_of_stay_days"] = refined["length_of_stay_days"]
        event["observation_chart"] = refined["observation_chart"]
        event["fluid_balance"] = refined.get("fluid_balance") or []


STAY_SENTENCE = (" Stayed {nights} night{plural}; observations moved from {first} to {last}"
                 " by day {day}.")


def refresh_plan_item(patient: Dict[str, Any], event: Dict[str, Any]) -> bool:
    """Bring the patient's expected timeline into line with the refined encounter.

    The plan item is the outline the encounter was written from, and the chat segments quote it. Once
    an encounter grows a stay and a chart, the outline has to say so, or the record and the plan
    disagree about how long the patient was in hospital.

    Args:
        patient: The patient's biodata entry, whose timeline is corrected in place.
        event: The refined encounter.

    Returns:
        Whether the timeline changed.
    """
    chart = event.get("observation_chart") or []
    nights = event.get("length_of_stay_days")
    item = next((entry for entry in patient.get("expected_event_timeline") or []
                 if entry.get("event_index") == event["metadata"]["event_index"]), None)
    if item is None or not chart or not nights:
        return False
    first, last = chart[0].get("vitals") or {}, chart[-1].get("vitals") or {}
    summary = STAY_SENTENCE.format(nights=nights, plural="" if nights == 1 else "s",
                                   first=f"BP {first.get('BP')}, PR {first.get('PR')}",
                                   last=f"BP {last.get('BP')}, PR {last.get('PR')}",
                                   day=chart[-1].get("day"))
    if summary.strip() in str(item.get("encounter_summary") or ""):
        return False
    item["encounter_summary"] = str(item.get("encounter_summary") or "").rstrip() + summary
    highlights = item.setdefault("key_highlights", {})
    serial = sorted({str(panel.get("panel_name")) for panel in event.get("lab_results") or [] if panel.get("day")})
    if serial:
        highlights["lab_highlights"] = [f"{name}: repeated through the stay" for name in serial]
    return True


def merge(output_path: Path) -> Tuple[int, Dict[str, int]]:
    """Check every answer and write the ones that hold up into the EMR.

    Args:
        output_path: The downloaded batch output.

    Returns:
        (how many encounters were refined, counts of refusals by reason).
    """
    emr = {cohort: json.loads((DATA_DIR / files[1]).read_text(encoding="utf-8")) for cohort, files in COHORTS.items()}
    patients = {cohort: json.loads((DATA_DIR / files[0]).read_text(encoding="utf-8")) for cohort, files in COHORTS.items()}
    by_mrn = {entry["mrn_no"]: entry for cohort in patients for entry in patients[cohort]}
    index = {(cohort, event["metadata"]["mrn_no"], event["metadata"]["event_index"]): event
             for cohort, cohort_emr in emr.items() for events in cohort_emr.values() for event in events}
    refined_count, refused = 0, {}
    for line in output_path.open(encoding="utf-8"):
        answer = json.loads(line)
        mrn, _, event_index = str(answer.get("custom_id", "")).partition(":")
        found = [event for (cohort, listed_mrn, listed_index), event in index.items()
                 if listed_mrn == mrn and str(listed_index) == event_index]
        refined = parsed_object(reply_text(answer))
        reason = ("no such encounter" if not found else
                  "no JSON in reply" if refined is None else rejection(refined, found[0]))
        if reason:
            refused[reason] = refused.get(reason, 0) + 1
            continue
        _merged(refined, found[0])
        patient = by_mrn.get(found[0]["metadata"]["mrn_no"])
        if patient is not None and refresh_plan_item(patient, found[0]):
            refused["(timelines refreshed)"] = refused.get("(timelines refreshed)", 0) + 1
        refined_count += 1
    for cohort, files in COHORTS.items():
        (DATA_DIR / files[1]).write_text(json.dumps(emr[cohort], indent=2, ensure_ascii=False), encoding="utf-8")
        (DATA_DIR / files[0]).write_text(json.dumps(patients[cohort], indent=2, ensure_ascii=False), encoding="utf-8")
    return refined_count, refused
