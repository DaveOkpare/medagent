"""Check a refinement against the record it refines, and merge the ones that hold up.

The refinement adds depth; it must not quietly change what was already established. Every check
here exists because a model given a chart to fill can also, given the chance, move a diagnosis,
round a laboratory value, or invent a stay longer than the observations it charted.

`event_index` is never touched: the encounter is found by it and enriched in place, so every chat
segment that points at it keeps pointing at the same visit.
"""

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import ValidationError

from data.emr_refinement_seeds import NOT_STATED, canonical_panel, settled_imaging, specimen_for
from schema.EMR import FluidBalance, ImagingInvestigationReport, LabInvestigationReport, ObservationRound

# The corpus writes clinical text with typographic hyphens and thin spaces, so the same panel can be
# spelled two ways. Comparisons fold them; what is stored keeps the spelling it came with.
TYPOGRAPHY = str.maketrans({character: "-" for character in "\u2010\u2011\u2012\u2013\u2014\u2212"}
                           | {character: " " for character in "\u00a0\u2007\u2009\u202f"})


# British and American clinical spelling both appear in the corpus by design, and a model told to
# keep the British forms will hand back `Haemoglobin` for a panel the record calls `Hemoglobin`.
SPELLINGS = (("haem", "hem"), ("oe", "e"), ("ae", "e"))


def _folded(text: str) -> str:
    """A name reduced to what two spellings of it have in common.

    Typographic hyphens and thin spaces fold to their plain forms, and the British clinical spellings
    fold to the American ones, so a comparison turns on the value rather than on the orthography.

    Args:
        text: A panel name, a metric name or a recorded value.

    Returns:
        The folded form, for comparison only.
    """
    folded = " ".join(text.translate(TYPOGRAPHY).lower().split())
    for british, american in SPELLINGS:
        folded = folded.replace(british, american)
    return folded
from jobs.common.doubleword_batch_client import parsed_object, reply_text
from jobs.emr_refinement.build_batch_input import COHORTS, DATA_DIR, DISCHARGE_NOTE, is_admission

# A chart with fewer rounds than this is not a chart.
MIN_ROUNDS_PER_DAY = 2
# A refined note that comes back a few per cent shorter has been tightened, not gutted. Real loss of
# content shows up well below this.
MIN_LENGTH_RATIO = 0.9
# Physiology a human being can have. Anything outside these is a typing slip, not a sick patient.
PLAUSIBLE = {"PR": (25, 230), "RR": (6, 80), "Temp_celsius": (28.0, 43.0), "oxygen_saturation_pct": (40, 100)}
# A child's blood pressure runs lower than an adult's, and a chart that hands a twelve-year-old an
# adult hypertensive reading on the morning they go home is not a chart a paediatric ward kept.
CHILD_MAX_AGE = 13.0
CHILD_MAX_SYSTOLIC = 140
ADULT_MAX_SYSTOLIC = 230


def _dicts(value: Any) -> List[Dict[str, Any]]:
    """Only the dict entries of what should have been a list of them.

    A reply is not a trusted structure. Anything shaped differently is dropped here and caught by
    `_malformed`, so a misshapen answer is refused rather than raising halfway through the merge.
    """
    return [entry for entry in value if isinstance(entry, dict)] if isinstance(value, list) else []


def _malformed(refined: Dict[str, Any]) -> Optional[str]:
    """Which part of the reply is not the shape it was asked for, or `None`."""
    for field in ("lab_results", "imaging_results", "observation_chart", "fluid_balance"):
        value = refined.get(field)
        if value is not None and (not isinstance(value, list) or len(_dicts(value)) != len(value)):
            return f"{field} is not a list of objects"
    for panel in _dicts(refined.get("lab_results")):
        metrics = panel.get("metrics")
        if metrics is not None and (not isinstance(metrics, list) or len(_dicts(metrics)) != len(metrics)):
            return "a laboratory panel's metrics are not a list of objects"
    for round_ in _dicts(refined.get("observation_chart")):
        if not isinstance(round_.get("vitals"), dict):
            return "an observation round has no vitals object"
    return None


def _metric_values(panels: List[Dict[str, Any]]) -> Dict[str, set]:
    """Every recorded value, keyed by the metric it belongs to.

    A serial panel holds the same metric once per draw, so this collects a set per metric: a
    refinement preserves an established result by carrying it as one of the draws, not as the only
    one. Keyed by the metric alone rather than by panel and metric, because a model handing back
    `Haemoglobin A1c` for the panel the record calls `Hemoglobin A1c` has changed a spelling, not a
    result, and `settle_panel_names` is what settles the panel's own name.

    Args:
        panels: The encounter's laboratory reports.

    Returns:
        The folded values recorded for each metric name, both folded.
    """
    collected: Dict[str, set] = {}
    for panel in _dicts(panels):
        for metric in _dicts(panel.get("metrics")):
            collected.setdefault(_folded(_metric_name(panel, metric)), set()).add(
                _folded(str(metric.get("observed_value"))))
    return collected


def _metric_name(panel: Dict[str, Any], metric: Dict[str, Any]) -> str:
    """What the record calls this measurement, falling back to the panel for a single-metric report."""
    return str(metric.get("name") or canonical_panel(str(panel.get("panel_name"))))


def _recorded_names(panels: List[Dict[str, Any]]) -> Dict[str, str]:
    """The name the record writes for each folded metric, so a refusal can quote the record's spelling."""
    return {_folded(_metric_name(panel, metric)): _metric_name(panel, metric)
            for panel in _dicts(panels) for metric in _dicts(panel.get("metrics"))}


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


def _systolic_out_of_range(vitals: Dict[str, Any], age: float) -> Optional[str]:
    """A systolic pressure no patient of this age could have, or `None`."""
    written = str(vitals.get("BP") or "")
    if "/" not in written:
        return None
    try:
        systolic = int(written.split("/")[0].strip())
    except ValueError:
        return f"BP of {written} is not a blood pressure"
    ceiling = CHILD_MAX_SYSTOLIC if age < CHILD_MAX_AGE else ADULT_MAX_SYSTOLIC
    return f"systolic of {systolic} is impossible at age {age:.0f}" if systolic > ceiling else None


def _chart_problem(refined: Dict[str, Any], event: Dict[str, Any]) -> Optional[str]:
    """What is wrong with the observation chart, or `None`."""
    chart, nights = _dicts(refined.get("observation_chart")), refined.get("length_of_stay_days")
    if not chart:
        return "no observation chart"
    if not isinstance(nights, int) or nights < 1:
        return "no length of stay"
    # A stay of N nights touches N+1 calendar days: admitted on day 1, discharged on day N+1. The
    # discharge day may hold a single round before the patient goes home.
    days, required = {round_.get("day") for round_ in chart}, set(range(1, nights + 1))
    if not required <= days <= required | {nights + 1}:
        return f"chart covers days {sorted(days)} of a {nights}-night stay"
    # The final day is the morning the patient goes home, and one set of observations is what a ward
    # takes before a discharge round.
    for day in sorted(required)[:-1]:
        if sum(1 for round_ in chart if round_.get("day") == day) < MIN_ROUNDS_PER_DAY:
            return f"day {day} has fewer than {MIN_ROUNDS_PER_DAY} rounds"
    age = float(event["metadata"].get("age_at_visit") or 0.0) or CHILD_MAX_AGE
    for round_ in chart:
        wrong = (_vitals_out_of_range(round_.get("vitals") or {})
                 or _systolic_out_of_range(round_.get("vitals") or {}, age))
        if wrong:
            return f"day {round_.get('day')} {round_.get('clock_time')}: {wrong}"
    balance_days = {entry.get("day") for entry in _dicts(refined.get("fluid_balance"))}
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
    return _contradiction(refined, event) or _schema_complaint(refined, event)


MAX_COMPLAINT_CHARS = 90


# What a refinement writes, and the shape each has to hold. Only these are validated: a fault
# anywhere else in the encounter predates the refinement, and refusing a sound one over it would
# leave the record no better than it was.
WRITTEN_SHAPES = (("lab_results", LabInvestigationReport), ("imaging_results", ImagingInvestigationReport),
                  ("observation_chart", ObservationRound), ("fluid_balance", FluidBalance))


def _schema_complaint(refined: Dict[str, Any], event: Dict[str, Any]) -> Optional[str]:
    """What this refinement writes that the schema will not accept, or `None`.

    Every other check names one thing a refinement must not do. This one asks the schema whether what
    would be stored is the shape it is declared to be, which is what catches a field the model
    renamed and a value it wrote outside its enum.

    Args:
        refined: The model's proposed enrichment.
        event: The encounter as it stands.

    Returns:
        A short reason, or `None`.
    """
    candidate = deepcopy(event)
    _merged(refined, candidate)
    for field, shape in WRITTEN_SHAPES:
        for entry in candidate.get(field) or []:
            try:
                shape.model_validate(entry)
            except ValidationError as complaint:
                first = complaint.errors()[0]
                where = ".".join(str(part) for part in first["loc"] if not isinstance(part, int))
                return f"{field} would not validate: {where} {first['msg']}"[:MAX_COMPLAINT_CHARS]
    return None


def _contradiction(refined: Dict[str, Any], event: Dict[str, Any]) -> Optional[str]:
    """What this refinement changes that was already established, or `None`."""
    note = (event.get("note") or {}).get("note") or {}
    written = refined.get("note")
    # Extra keys are the model over-delivering -- a signature, a follow-up heading, or the results
    # repeated inside the note. The required fields are what gets stored, so only a missing one is a
    # refusal.
    if not isinstance(written, dict) or set(note) - set(written):
        return "note fields differ"
    misshapen = _malformed(refined)
    if misshapen:
        return misshapen
    if any(not str(written.get(field) or "").strip() and str(note.get(field) or "").strip() for field in note):
        return "empties a note field the original had filled"
    # Measured over the required fields only, since extras are dropped rather than stored.
    before = len(" ".join(str(value) for value in note.values()))
    after = len(" ".join(str(written.get(field) or "") for field in note))
    if before and after < MIN_LENGTH_RATIO * before:
        return "note is much shorter than the one it refines"
    established = _metric_values(event.get("lab_results") or [])
    kept = _metric_values(refined.get("lab_results") or [])
    lost = [metric for metric, values in established.items() if not values <= kept.get(metric, set())]
    if lost:
        named = _recorded_names(event.get("lab_results") or [])
        return f"changed or dropped the recorded result for {named.get(lost[0], lost[0])}"
    if any(not str(metric.get("observed_value") or "").strip()
           for panel in _dicts(refined.get("lab_results")) for metric in _dicts(panel.get("metrics"))):
        return "a laboratory metric carries no observed value"
    if len(_dicts(refined.get("imaging_results"))) < len(event.get("imaging_results") or []):
        return "dropped an imaging study"
    # The shape of a study is settled from what it says, so a key named differently is no refusal --
    # but a study that says nothing has nothing to settle from.
    if any(settled_imaging(study)["description"] == NOT_STATED
           for study in _dicts(refined.get("imaging_results"))):
        return "an imaging study describes nothing"
    if not is_admission(event):
        return None
    wrong = _chart_problem(refined, event)
    if wrong:
        return wrong
    return _discharge_problem(refined, event) if event["note"].get("note_type") == DISCHARGE_NOTE else None


# How a note says the patient had just arrived. Requiring the word "admission" refuses a summary
# whose first line is "Day 1: patient arrived from home, BP 120/76" -- which is the thing being asked
# for, written the way a clinician writes it.
ON_ARRIVAL = re.compile(r"(?:day\s*1|on arrival|admission|admitted|presented|presentation)[^.]{0,160}?\d", re.I)
DAY_MENTION = re.compile(r"\bday\s*(\d{1,2})", re.I)
MIN_DAYS_NAMED = 2


def _discharge_problem(refined: Dict[str, Any], event: Dict[str, Any]) -> Optional[str]:
    """What a discharge summary still fails to tell the next clinician, or `None`."""
    written = " ".join(str(value) for value in refined["note"].values())
    if not ON_ARRIVAL.search(written):
        return "discharge summary that never says how the patient was on arrival"
    named = {int(match.group(1)) for match in DAY_MENTION.finditer(written)}
    if len(named) < MIN_DAYS_NAMED:
        return "discharge summary that never walks through the days of the stay"
    nights = refined.get("length_of_stay_days") or 0
    if named and max(named) < nights:
        return f"discharge summary that stops at day {max(named)} of a {nights}-night stay"
    return None


def _merged(refined: Dict[str, Any], event: Dict[str, Any]) -> None:
    """Write one accepted refinement into the encounter, in place, index untouched."""
    event["note"]["note"] = {field: str(refined["note"][field]).strip() for field in event["note"]["note"]}
    panels = _dicts(refined.get("lab_results"))
    for panel in panels:
        panel["panel_name"] = canonical_panel(str(panel.get("panel_name")))
        panel["specimen"] = specimen_for(panel.get("specimen"), panel["panel_name"])
    event["lab_results"] = panels or event.get("lab_results") or []
    studies = [settled_imaging(study) for study in _dicts(refined.get("imaging_results"))]
    event["imaging_results"] = studies or event.get("imaging_results") or []
    if is_admission(event):
        event["length_of_stay_days"] = refined["length_of_stay_days"]
        event["observation_chart"] = _dicts(refined.get("observation_chart"))
        event["fluid_balance"] = _dicts(refined.get("fluid_balance"))


STAY_SENTENCE = " Stayed {nights} night{plural}; observations moved from {first} to {last} by day {day}."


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
    chart, nights = event.get("observation_chart") or [], event.get("length_of_stay_days")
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
    serial = sorted({str(panel.get("panel_name")) for panel in event.get("lab_results") or [] if panel.get("day")})
    if serial:
        item.setdefault("key_highlights", {})["lab_highlights"] = [
            f"{name}: repeated through the stay" for name in serial]
    return True


def merge(output_path: Path) -> Tuple[int, Dict[str, int], int]:
    """Check every answer and write the ones that hold up into the EMR.

    Args:
        output_path: The downloaded batch output.

    Returns:
        (how many encounters were refined, counts of refusals by reason, how many planned events were
        refreshed to match the record that grew under them).
    """
    emr = {cohort: json.loads((DATA_DIR / files[1]).read_text(encoding="utf-8")) for cohort, files in COHORTS.items()}
    patients = {cohort: json.loads((DATA_DIR / files[0]).read_text(encoding="utf-8")) for cohort, files in COHORTS.items()}
    by_mrn = {entry["mrn_no"]: entry for cohort in patients for entry in patients[cohort]}
    index = {(cohort, event["metadata"]["mrn_no"], event["metadata"]["event_index"]): event
             for cohort, cohort_emr in emr.items() for events in cohort_emr.values() for event in events}
    refined_count, refused, refreshed = 0, {}, 0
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
        found[0]["is_refined"] = True
        patient = by_mrn.get(found[0]["metadata"]["mrn_no"])
        refreshed += bool(patient is not None and refresh_plan_item(patient, found[0]))
        refined_count += 1
    for cohort, files in COHORTS.items():
        (DATA_DIR / files[1]).write_text(json.dumps(emr[cohort], indent=2, ensure_ascii=False), encoding="utf-8")
        (DATA_DIR / files[0]).write_text(json.dumps(patients[cohort], indent=2, ensure_ascii=False), encoding="utf-8")
    return refined_count, refused, refreshed
