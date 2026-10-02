"""Deterministic sweeps over the EMR: the corrections that need no model call.

Each sweep fixes one class of inconsistency the audit found, and each is idempotent. Nothing here
invents clinical content; it settles a name on one spelling, fills a field from what the record
already implies, or moves a number within the band its own clinical meaning allows.

Usage:
    python src/sampling/standardize_emr.py            # apply every sweep
    python src/sampling/standardize_emr.py --dry-run  # report without writing
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "viz"))

from data.emr_refinement_seeds import canonical_panel, settled_imaging, specimen_for
from clinical_rules import LONG_TERM_FAMILIES
from data.derived_results import derivable, measured_elsewhere
from data.lab_panels import in_canonical_unit, parameter_named
from data.lab_values import outside_range, reading
from sampling.add_segment_details import encounter_clause, opener_for
from sampling.fix_pregnancy_timeline import is_postpartum
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORTS: Dict[str, Tuple[str, str, str]] = {
    "train": ("patients.json", "emr.json", "session_seeds.json"),
    "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json"),
}

# ---- vitals ------------------------------------------------------------------------------------

# How far a value may move and still mean the same thing clinically. Wider than the +/-2 the builder
# used, which is why two patients of the same age with the same condition read identically.
VITAL_SPREAD = {"SBP": 7, "DBP": 5, "PR": 7, "RR": 2, "SpO2": 1, "Temp": 0.3}
# Bands a temperature must not cross: hypothermia, unremarkable, low-grade fever, fever.
TEMPERATURE_BANDS = ((-99.0, 35.3), (35.3, 37.3), (37.3, 38.0), (38.0, 99.0))
# Below these a patient is shocked or hypoxic, and a wobble must not lift them out of it.
SHOCK_SBP = 90
HYPOXIA_SPO2 = 94
MIN_RR, MAX_RR, MIN_PR, MAX_PR = 8, 200, 35, 200
VITALS_SENTENCE = re.compile(r"BP (\d{2,3})/(\d{2,3}) mmHg, PR (\d{2,3}) bpm, Temp (\d{2}\.\d)")


def _wobble(key: str, spread: float) -> float:
    """A reproducible offset within `spread` either way, different for every key."""
    digest = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:12], 16)
    steps = int(spread * 20) + 1
    return (digest % (2 * steps + 1) - steps) / 20.0


def _same_band(value: float, moved: float, bands: Tuple[Tuple[float, float], ...]) -> bool:
    """Whether a moved value still sits in the band the original sat in."""
    return any(low <= value < high and low <= moved < high for low, high in bands)


def _moved_vitals(vitals: Dict[str, Any], key: str) -> Dict[str, Any]:
    """The same observations, nudged so that two patients do not read identically.

    Args:
        vitals: The stored observations.
        key: A string unique to this patient and encounter, which seeds the nudge.

    Returns:
        A new dict, with any value that could not move safely left alone.
    """
    moved = dict(vitals)
    systolic, diastolic = _split_pressure(vitals.get("BP"))
    if systolic and diastolic:
        new_systolic = int(systolic + _wobble(key + "sbp", VITAL_SPREAD["SBP"]))
        new_diastolic = int(diastolic + _wobble(key + "dbp", VITAL_SPREAD["DBP"]))
        if (systolic < SHOCK_SBP) == (new_systolic < SHOCK_SBP) and new_diastolic < new_systolic:
            moved["BP"] = f"{new_systolic}/{new_diastolic}"
    for name, field, low, high in (("PR", "PR", MIN_PR, MAX_PR), ("RR", "RR", MIN_RR, MAX_RR)):
        value = vitals.get(field)
        if isinstance(value, int):
            candidate = int(value + _wobble(key + field, VITAL_SPREAD[name]))
            moved[field] = candidate if low <= candidate <= high else value
    temperature = vitals.get("Temp_celsius")
    if isinstance(temperature, (int, float)):
        candidate = round(temperature + _wobble(key + "temp", VITAL_SPREAD["Temp"]), 1)
        moved["Temp_celsius"] = candidate if _same_band(float(temperature), candidate, TEMPERATURE_BANDS) else temperature
    saturation = vitals.get("oxygen_saturation_pct")
    if isinstance(saturation, int):
        candidate = min(100, int(saturation + _wobble(key + "spo2", VITAL_SPREAD["SpO2"])))
        moved["oxygen_saturation_pct"] = candidate if (saturation < HYPOXIA_SPO2) == (candidate < HYPOXIA_SPO2) else saturation
    return moved


def vary_shared_vitals(emr: Dict[str, List[Dict[str, Any]]]) -> int:
    """Give two patients who read identically their own observations.

    Two patients of the same age with the same condition came out of the builder with the same
    numbers, because its per-encounter wobble was only a beat or two wide. Only the repeats move: the
    first record to carry a given set of observations keeps them, so running this twice changes
    nothing the second time.

    Args:
        emr: The cohort's EMR, corrected in place.

    Returns:
        How many encounters were given their own observations.
    """
    sharing: Dict[str, List[Tuple[str, Dict[str, Any]]]] = defaultdict(list)
    for mrn, events in sorted(emr.items()):
        for event in events:
            if event.get("vitals"):
                sharing[json.dumps(event["vitals"], sort_keys=True)].append((mrn, event))
    varied = 0
    for holders in sharing.values():
        for mrn, event in holders[1:]:
            before = dict(event["vitals"])
            after = _moved_vitals(before, f"{mrn}|{event['metadata']['event_index']}")
            if after == before:
                continue
            event["vitals"] = after
            _requote_vitals((event.get("note") or {}).get("note") or {}, before, after)
            varied += 1
    return varied


def _split_pressure(written: Any) -> Tuple[Optional[int], Optional[int]]:
    """A blood pressure as two numbers, or two `None`s when it is not written as one."""
    match = re.fullmatch(r"\s*(\d{2,3})\s*/\s*(\d{2,3})\s*", str(written or ""))
    return (int(match.group(1)), int(match.group(2))) if match else (None, None)


def _requote_vitals(note: Dict[str, Any], before: Dict[str, Any], after: Dict[str, Any]) -> None:
    """Rewrite the observations quoted in a note so they still match the record."""
    swaps = []
    if before.get("BP") != after.get("BP") and before.get("BP"):
        swaps.append((str(before["BP"]), str(after["BP"])))
    for field, suffix in (("PR", " bpm"), ("RR", "/min"), ("oxygen_saturation_pct", "%")):
        if before.get(field) != after.get(field) and before.get(field) is not None:
            swaps.append((f"{before[field]}{suffix}", f"{after[field]}{suffix}"))
    if before.get("Temp_celsius") != after.get("Temp_celsius") and before.get("Temp_celsius") is not None:
        for pattern in ("{}\u00b0C", "{} \u00b0C", "Temp {}", "Temp_celsius {}", "{}C"):
            swaps.append((pattern.format(before["Temp_celsius"]), pattern.format(after["Temp_celsius"])))
    for field, value in list(note.items()):
        if not isinstance(value, str):
            continue
        for old, new in swaps:
            value = value.replace(old, new)
        note[field] = value


# ---- laboratory values -------------------------------------------------------------------------

NUMBER_IN_RESULT = re.compile(r"^(\s*)(\d+(?:\.\d+)?)(\s*\D.*)?$")
# Results repeated this often for one patient are a copied panel, not a stable measurement.
REPEATED_PANEL_THRESHOLD = 3
# How far a laboratory value may move: enough to read as a separate draw, not enough to change what
# it means. The abnormal flag is what carries the meaning, so it is never touched.
LAB_SPREAD = 0.06
# Retries when a nudged panel happens to land on a value another draw already holds.
MAX_NUDGE_ATTEMPTS = 4


def _moved_value(written: str, key: str) -> str:
    """One laboratory value nudged, keeping its units, its precision and its sign."""
    match = NUMBER_IN_RESULT.match(written)
    if not match:
        return written
    lead, number, tail = match.group(1) or "", match.group(2), match.group(3) or ""
    places = len(number.split(".")[1]) if "." in number else 0
    original = float(number)
    moved = round(original * (1 + LAB_SPREAD * _wobble(key + written, 1.0)), places)
    if moved <= 0:
        return written
    return f"{lead}{moved:.{places}f}{tail}" if places else f"{lead}{int(moved)}{tail}"


def vary_repeated_lab_values(events: List[Dict[str, Any]], mrn: str) -> int:
    """Give a panel copied across a patient's visits values that read as separate draws.

    The same panel with byte-identical values at three visits months apart is a copy, not a
    measurement. Which metrics were sent, and whether each was abnormal, are clinical facts and stay
    exactly as recorded; only the numbers move, and only within a band that cannot change the flag.

    Each later draw is computed from the first draw's values rather than from its own, so running
    this again recomputes the same numbers instead of walking them further each time. A qualitative
    result is left alone: a negative malaria test reads negative at every draw.

    Args:
        events: The patient's encounters, corrected in place.
        mrn: The patient's record number, which seeds the nudge.

    Returns:
        How many panels were given fresh values.
    """
    grouped: Dict[str, List[Tuple[Dict[str, Any], int]]] = defaultdict(list)
    for event in events:
        for panel in event.get("lab_results") or []:
            key = json.dumps({"panel_name": panel.get("panel_name"),
                              "metrics": [metric.get("name") for metric in panel.get("metrics") or []]},
                             sort_keys=True)
            grouped[key].append((panel, event["metadata"]["event_index"]))
    changed = 0
    for copies in grouped.values():
        distinct = {json.dumps(panel.get("metrics"), sort_keys=True) for panel, _ in copies}
        if len(copies) < REPEATED_PANEL_THRESHOLD or len(distinct) > 1:
            continue
        reference = [str(metric.get("observed_value")) for metric in copies[0][0].get("metrics") or []]
        for position, (panel, event_index) in enumerate(copies[1:], start=1):
            before = json.dumps(panel.get("metrics"), sort_keys=True)
            for value, metric in zip(reference, panel.get("metrics") or []):
                metric["observed_value"] = _moved_value(value, f"{mrn}|{position}|{metric.get('name')}")
            changed += json.dumps(panel.get("metrics"), sort_keys=True) != before
    return changed


# ---- names, spellings and missing metadata -----------------------------------------------------

FOR_SINCE = re.compile(r"\bfor since\b", re.I)
# Where a note author's cadre and the setting imply the kind of facility they were working in.
TIER_BY_SETTING = {
    "ICU / Intensive Care": "Tertiary/Teaching Hospital",
    "Surgical Inpatient Ward / Operating Room": "District/General Hospital",
    "Inpatient Ward": "District/General Hospital",
    "Emergency Department": "District/General Hospital",
}
PRIMARY_CADRES = re.compile(r"community health|clinical officer|general practitioner|family medicine|nurse|midwif", re.I)
DEFAULT_TIER = "Primary Health Centre"


def settle_panel_names(events: List[Dict[str, Any]]) -> int:
    """Record every investigation under the one name it is known by."""
    changed = 0
    for event in events:
        for panel in event.get("lab_results") or []:
            settled = canonical_panel(str(panel.get("panel_name")))
            if settled != panel.get("panel_name"):
                panel["panel_name"] = settled
                changed += 1
    return changed


def settle_drug_spelling(events: List[Dict[str, Any]], preferred: Dict[str, str]) -> int:
    """Write every drug the way the corpus predominantly writes it."""
    changed = 0
    for event in events:
        for order in event.get("medications") or []:
            written = str(order.get("drug_name") or "")
            settled = preferred.get(written.lower(), written)
            if settled != written:
                order["drug_name"] = settled
                changed += 1
    return changed


def preferred_spellings(emr: Dict[str, List[Dict[str, Any]]]) -> Dict[str, str]:
    """For each drug, the spelling the corpus already uses most often."""
    counts: Dict[str, Counter] = defaultdict(Counter)
    for events in emr.values():
        for event in events:
            for order in event.get("medications") or []:
                written = str(order.get("drug_name") or "")
                counts[written.lower()][written] += 1
    return {lower: spellings.most_common(1)[0][0] for lower, spellings in counts.items()}


def repair_duration_grammar(events: List[Dict[str, Any]]) -> int:
    """Remove the stray 'for' in front of a duration that already reads as one."""
    changed = 0
    for event in events:
        note = (event.get("note") or {}).get("note") or {}
        for field, value in list(note.items()):
            if isinstance(value, str) and FOR_SINCE.search(value):
                note[field] = FOR_SINCE.sub("since", value)
                changed += 1
    return changed


def fill_facility_tier(events: List[Dict[str, Any]]) -> int:
    """Give a note author the kind of facility their setting and cadre imply."""
    changed = 0
    for event in events:
        author = (event.get("note") or {}).get("author_role") or {}
        if author.get("facility_tier") not in (None, "None", ""):
            continue
        setting = event["metadata"].get("setting") or ""
        specialty = str(author.get("specialty") or "")
        tier = TIER_BY_SETTING.get(setting, DEFAULT_TIER)
        if setting == "Outpatient Clinic" and not PRIMARY_CADRES.search(specialty):
            tier = "District/General Hospital"
        author["facility_tier"] = tier
        changed += 1
    return changed


# ---- laboratory field names -----------------------------------------------------------------------

# The generation wrote these on a handful of metrics instead of `observed_value`, which leaves the
# result in the record and invisible to everything that reads one.
MISSPELT_VALUE_KEYS = ("observated_value", "obse rved_value")
# A capillary glucose series was written as bare {time, value} pairs. The range is the standard
# random-glucose one, so the series can be read back like every other panel.
GLUCOSE_RANGE = "4.0-7.8 mmol/L"
GLUCOSE_BOUNDS_MMOL = (4.0, 7.8)


def _renamed_value(metric: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The metric with its value back under `observed_value`, or `None` when nothing needs moving."""
    if str(metric.get("observed_value") or "").strip():
        return None
    written = next((str(metric[key]) for key in MISSPELT_VALUE_KEYS if metric.get(key)), None)
    if written is None:
        return None
    settled = {key: value for key, value in metric.items() if key not in MISSPELT_VALUE_KEYS}
    settled["observed_value"] = written
    return settled


def _glucose_reading(metric: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """A bare {time, value} pair written up as the metric it should have been.

    Args:
        metric: The stored metric.

    Returns:
        The metric a glucose series entry should carry, or `None` when this is not one.
    """
    if metric.get("name") or not (metric.get("time") and metric.get("value")):
        return None
    floor, ceiling = GLUCOSE_BOUNDS_MMOL
    try:
        millimoles = float(str(metric["value"]).split()[0])
    except ValueError:
        return None
    return {"name": f"Capillary blood glucose at {metric['time']}", "observed_value": str(metric["value"]),
            "reference_range": GLUCOSE_RANGE, "is_abnormal": not floor <= millimoles <= ceiling}


def settle_metric_field_names(events: List[Dict[str, Any]]) -> int:
    """Put every laboratory value under the field name its readers look for.

    Args:
        events: The patient's encounters, corrected in place.

    Returns:
        How many metrics were put right.
    """
    settled = 0
    for event in events:
        for panel in event.get("lab_results") or []:
            metrics = panel.get("metrics") or []
            for place, metric in enumerate(metrics):
                corrected = _glucose_reading(metric) or _renamed_value(metric)
                if corrected is None:
                    continue
                metrics[place] = corrected
                settled += 1
    return settled


def settle_specimen_names(events: List[Dict[str, Any]]) -> int:
    """Record every sample in one of the containers the schema knows.

    A note names a specimen the way a request form does -- arterial blood for a gas, serum for a
    chemistry -- or leaves it off entirely, and neither validates against `SpecimenType`. The
    container is settled from what was written, or from the investigation's own name when nothing was.

    Args:
        events: The patient's encounters, corrected in place.

    Returns:
        How many reports were given a valid container.
    """
    settled = 0
    for event in events:
        for panel in event.get("lab_results") or []:
            container = specimen_for(panel.get("specimen"), str(panel.get("panel_name") or ""))
            if panel.get("specimen") == container:
                continue
            panel["specimen"] = container
            settled += 1
    return settled


# A day numbered zero is a same-day draw written from zero rather than from one; the schema counts the
# day of arrival as day 1.
FIRST_DAY = 1
# What a report says instead of a boolean when it flags a result.
ABNORMAL_WORDS = ("true", "yes", "abnormal", "high", "low", "raised", "elevated", "reduced", "positive")
NO_RANGE_STATED = "Not stated"


def _settled_flag(metric: Dict[str, Any]) -> bool:
    """Whether this result is out of range, from whatever the report wrote in place of a boolean."""
    written = metric.get("is_abnormal")
    if isinstance(written, bool):
        return written
    return str(written or "").strip().lower() in ABNORMAL_WORDS


def settle_report_shapes(events: List[Dict[str, Any]]) -> int:
    """Put every laboratory and imaging report into the shape the schema declares for it.

    A model asked for a report hands one back in its own shape: the narrative under `report` or
    `findings`, the study named under `study_name` rather than as a modality and a site, a flag
    written as the word `abnormal`, a day numbered from zero, and now and then a laboratory panel
    filed among the imaging. Nothing here is invented; every field is filled from what the report
    already says, or marked as not stated.

    Args:
        events: The patient's encounters, corrected in place.

    Returns:
        How many reports were reshaped.
    """
    settled = 0
    for event in events:
        misfiled = [entry for entry in event.get("imaging_results") or [] if entry.get("metrics")]
        if misfiled:
            event["lab_results"] = (event.get("lab_results") or []) + misfiled
            event["imaging_results"] = [entry for entry in event["imaging_results"] if entry not in misfiled]
            settled += len(misfiled)
        settled += _settled_panels(event.get("lab_results") or [])
        settled += _settled_studies(event)
    return settled


def _settled_panels(panels: List[Dict[str, Any]]) -> int:
    """Correct the day, the flags and the missing ranges on one encounter's laboratory reports."""
    settled = 0
    for panel in panels:
        if panel.get("day") is not None and int(panel["day"]) < FIRST_DAY:
            panel["day"] = FIRST_DAY
            settled += 1
        for metric in panel.get("metrics") or []:
            flag = _settled_flag(metric)
            stated = str(metric.get("reference_range") or "").strip() or NO_RANGE_STATED
            written = str(metric.get("observed_value") or "")
            if (metric.get("is_abnormal") is flag and metric.get("reference_range") == stated
                    and metric.get("observed_value") == written):
                continue
            metric["is_abnormal"], metric["reference_range"], metric["observed_value"] = flag, stated, written
            settled += 1
    return settled


def _settled_studies(event: Dict[str, Any]) -> int:
    """Put one encounter's imaging reports into the shape the schema declares."""
    settled = 0
    studies = event.get("imaging_results") or []
    for place, study in enumerate(studies):
        shaped = settled_imaging(study)
        if shaped.get("day") is not None and int(shaped["day"]) < FIRST_DAY:
            shaped["day"] = FIRST_DAY
        if shaped != study:
            studies[place] = shaped
            settled += 1
    return settled


def settle_abnormal_flags(events: List[Dict[str, Any]]) -> int:
    """Make every result's abnormal flag agree with the number and the range beside it.

    The flag is not an independent fact: a sodium of 132 against a range of 135-145 is abnormal, and
    recording it as normal contradicts the two numbers it sits between. Results that do not compare as
    plain numbers -- a titre, a viral load, a qualitative `Positive` -- are left as they were recorded.

    Args:
        events: The patient's encounters, corrected in place.

    Returns:
        How many flags were put right.
    """
    settled = 0
    for event in events:
        for panel in event.get("lab_results") or []:
            for metric in panel.get("metrics") or []:
                abnormal = outside_range(metric.get("observed_value"), metric.get("reference_range"))
                if abnormal is None or metric.get("is_abnormal") is abnormal:
                    continue
                metric["is_abnormal"] = abnormal
                settled += 1
    return settled


def preferred_condition_names(patients: List[Dict[str, Any]]) -> Dict[str, str]:
    """The name this corpus writes for each long-term condition, taken from the lists that carry it.

    A problem list says `Hypertension`, not `Essential (primary) hypertension` -- that is the name a
    diagnosis carries. Reading the corpus for it keeps one vocabulary rather than introducing a second.

    Args:
        patients: Every patient in the cohort.

    Returns:
        Condition family to the name the corpus uses for it.
    """
    written: Dict[str, Counter] = defaultdict(Counter)
    for patient in patients:
        for condition in patient.get("medical_conditions") or []:
            for family, pattern in LONG_TERM_FAMILIES.items():
                if pattern.search(str(condition)):
                    written[family][str(condition)] += 1
    return {family: names.most_common(1)[0][0] for family, names in written.items()}


def settle_chronic_list(patient: Dict[str, Any], events: List[Dict[str, Any]],
                        preferred: Dict[str, str]) -> int:
    """Put a long-term condition the record diagnoses onto the problem list.

    A review recording essential hypertension alongside the chronic kidney disease it caused has made
    a diagnosis; a problem list that omits it is behind the record rather than shorter than it.

    Args:
        patient: The patient's biodata entry, corrected in place.
        events: The patient's encounters, read for the diagnoses recorded.
        preferred: The name the corpus writes for each family, from `preferred_condition_names`.

    Returns:
        How many conditions were added to the list.
    """
    listed = " ; ".join(str(condition) for condition in patient.get("medical_conditions") or [])
    recorded = [str(entry.get("name") or "") for event in events
                for entry in event["metadata"].get("diagnoses") or []]
    added = 0
    for family, pattern in LONG_TERM_FAMILIES.items():
        if family not in preferred or pattern.search(listed):
            continue
        if any(pattern.search(name) for name in recorded):
            patient.setdefault("medical_conditions", []).append(preferred[family])
            listed += f" ; {preferred[family]}"
            added += 1
    return added


def derive_dependent_results(patient: Dict[str, Any], events: List[Dict[str, Any]]) -> int:
    """Fill in the results a report's own numbers determine.

    Most of a panel is independent measurement and none of it is guessed at here. What is filled in are
    the parameters that are not measured at all: the red cell indices are ratios of the values above
    them, a bicarbonate follows from the pH and the carbon dioxide, an estimated filtration rate follows
    from the creatinine. A report that carries the inputs already answers for them. One more is taken
    from elsewhere in the same encounter rather than computed: a blood gas that does not report the
    oxygen saturation is given the one the observations recorded, which is the same measurement.

    Args:
        patient: The patient's biodata entry, read for the age and sex a filtration rate needs.
        events: The patient's encounters, corrected in place.

    Returns:
        How many results were filled in.
    """
    filled = 0
    for event in events:
        for panel in event.get("lab_results") or []:
            named = canonical_panel(str(panel.get("panel_name") or ""))
            held: Dict[str, float] = {}
            for metric in panel.get("metrics") or []:
                parameter = parameter_named(metric.get("name"), named)
                value = reading(metric.get("observed_value"))
                if parameter and value is not None:
                    held.setdefault(parameter,
                                    in_canonical_unit(parameter, value, metric.get("observed_value")))
            added = list(derivable(named, held, patient))
            added += list(measured_elsewhere(named, held, event.get("vitals") or {}))
            if added:
                panel.setdefault("metrics", []).extend(added)
                filled += len(added)
    return filled


# ---- dates -------------------------------------------------------------------------------------

DAYS_PER_MONTH = 30.44
# Encounters genuinely on one day happen; a pile of them on the same month or year boundary is the
# offset vocabulary being coarse, so they are spread across the month around it instead.
MAX_ENCOUNTERS_PER_OFFSET = 2
COARSE_OFFSET = re.compile(r"month|year", re.I)
# Days put between visits pulled off a shared offset. Five reads as separate visits without moving
# one far enough to belong to a different month.
SPREAD_DAYS = 5
# Room inside the month an offset names, so a spread visit still falls within that month.
MONTH_ROOM = int(DAYS_PER_MONTH) - 2


def _index_of(event: Dict[str, Any]) -> int:
    """An encounter's event index, which is also its place in the patient's story."""
    return int(event["metadata"].get("event_index") or 0)


def _pile_ups(events: List[Dict[str, Any]]) -> Iterator[List[Dict[str, Any]]]:
    """Groups of encounters sharing one month-granularity offset.

    Args:
        events: The patient's encounters.

    Yields:
        Each over-full group, ordered by `event_index`.
    """
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for event in sorted(events, key=_index_of):
        grouped[str(event["metadata"].get("date_offset"))].append(event)
    for offset, sharing in grouped.items():
        if len(sharing) > MAX_ENCOUNTERS_PER_OFFSET and COARSE_OFFSET.search(offset):
            yield sharing


def _room_before(events: List[Dict[str, Any]], group: List[Dict[str, Any]]) -> int:
    """How far a group's leading visits may move earlier without passing the visit before them.

    Args:
        events: The patient's encounters.
        group: One pile-up, ordered by `event_index`.

    Returns:
        Days of room, which is zero when the preceding visit leaves none.
    """
    anchor = days_ago(str(group[0]["metadata"].get("date_offset") or "")) or 0.0
    earlier = [days_ago(str(event["metadata"].get("date_offset") or "")) or 0.0
               for event in events if _index_of(event) < _index_of(group[0])]
    if not earlier:
        return MONTH_ROOM
    return max(0, min(MONTH_ROOM, int(min(earlier) - anchor) - 1))


def _redate(event: Dict[str, Any], timeline: List[Dict[str, Any]], days_before_now: int) -> None:
    """Move one encounter, and the planned event it realises, to a day offset.

    Args:
        event: The encounter, corrected in place.
        timeline: The patient's expected event timeline, corrected in place.
        days_before_now: How many days ago the visit happened.
    """
    written = f"-{days_before_now} days"
    event["metadata"]["date_offset"] = written
    for item in timeline:
        if item.get("event_index") == _index_of(event):
            item["planned_date_offset"] = written


def spread_same_day_encounters(events: List[Dict[str, Any]], timeline: List[Dict[str, Any]]) -> int:
    """Spread a pile-up of encounters sharing one date offset across the month it names.

    The leading visits move earlier and the last ones keep the offset, so the dates still run in
    `event_index` order. Moving a later visit earlier instead would put it before the visit that
    preceded it, and moving anything later would risk landing it after a conversation that refers
    back to it.

    Args:
        events: The patient's encounters, corrected in place.
        timeline: The patient's expected event timeline, corrected in place.

    Returns:
        How many encounters were given a new date.
    """
    moved = 0
    for group in _pile_ups(events):
        movers = group[:len(group) - MAX_ENCOUNTERS_PER_OFFSET]
        step = min(SPREAD_DAYS, _room_before(events, group) // len(movers))
        anchor = int(days_ago(str(group[0]["metadata"].get("date_offset") or "")) or 0)
        if step < 1 or anchor < 1:
            continue
        for place, event in enumerate(movers):
            _redate(event, timeline, anchor + (len(movers) - place) * step)
            moved += 1
    return moved


# How far apart two offsets may read and still mean the same day: '-2 years' and '-24 months' differ
# by hours once converted, and that is not a coherence problem.
DATE_SLACK_DAYS = 3


def _window(before: Dict[str, Any], after: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    """The days-ago range a visit between these two neighbours belongs in.

    Args:
        before: The encounter one event index earlier.
        after: The encounter one event index later.

    Returns:
        The earlier and later bound, or `None` when the neighbours are themselves out of order.
    """
    earlier = days_ago(str(before["metadata"].get("date_offset") or "")) or 0.0
    later = days_ago(str(after["metadata"].get("date_offset") or "")) or 0.0
    return (earlier, later) if earlier > later else None


def resequence_out_of_order_visits(events: List[Dict[str, Any]], timeline: List[Dict[str, Any]]) -> int:
    """Move a visit dated outside its neighbours' window back in between them.

    A visit stamped months away from the two it sits between is a misdating in the generated plan,
    not a story about the patient. It is moved only when the window is earlier than where it stands,
    because a visit nudged later can end up after the conversation that refers back to it; a visit
    whose own date is the coherent one and whose index is the odd thing out is left alone. An
    obstetric visit is left alone too: its date belongs to the pregnancy the record already times,
    and `fix_pregnancy_timeline` is what settles it.

    Args:
        events: The patient's encounters, corrected in place.
        timeline: The patient's expected event timeline, corrected in place.

    Returns:
        How many visits were redated.
    """
    ordered = sorted(events, key=_index_of)
    moved = 0
    for before, event, after in zip(ordered, ordered[1:], ordered[2:]):
        window = _window(before, after)
        standing = days_ago(str(event["metadata"].get("date_offset") or "")) or 0.0
        if window is None or window[1] - DATE_SLACK_DAYS <= standing <= window[0] + DATE_SLACK_DAYS:
            continue
        if is_postpartum(event):
            continue
        settled = int((window[0] + window[1]) / 2)
        if settled <= standing:
            continue
        _redate(event, timeline, settled)
        moved += 1
    return moved


# ---- grounding the conversations in the record --------------------------------------------------

# Discussion types where reaching for the patient's own record is part of the task. A myth-busting
# question about someone else's illness is not made better by attaching a visit to it.
GROUNDABLE_DISCUSSIONS = re.compile(
    r"Requires Consulting|New Case Presentation|Collaborative Care|Lifestyle-Change|Educational Inquiry"
    r"|Administrative|Grounded in a Past EMR|Past EMR Visit|Retrieval/Clarification", re.I)
# A conversation cannot refer to a visit that has not happened yet. The day's slack was meant to cover
# a visit and a call about it on the same day, but offsets written in days and weeks are exact, so it
# let seventeen chats cite the visit that followed them the next morning. A visit on the chat's own day
# is still citable; one a day later is not.
SAME_DAY_SLACK = 0
# A one-off acute visit this long ago is not what a conversation today is about; a long-term problem
# can be cited at any age, because it is still the patient's problem.
STALE_ACUTE_DAYS = 365
ACUTE_ACUITY = re.compile(r"^Acute|^Subacute", re.I)


def _normalised(name: Any) -> str:
    """A condition name reduced to what two spellings of it have in common."""
    return re.sub(r"[^a-z0-9]+", " ", str(name or "").lower()).strip()


def _record_index(events: List[Dict[str, Any]]) -> List[Tuple[str, int, float, bool]]:
    """Every name this patient's record knows, with the encounter, its date, and whether it was acute."""
    known = []
    for event in events:
        meta = event["metadata"]
        when = days_ago(meta.get("date_offset") or "") or 0.0
        acute = bool(ACUTE_ACUITY.match(str(meta.get("acuity") or "")))
        for name in [meta.get("linked_condition")] + [d.get("name") for d in meta.get("diagnoses") or []]:
            if name:
                known.append((_normalised(name), meta["event_index"], when, acute))
    return known


def _matching_encounter(topic: str, known: List[Tuple[str, int, float, bool]], session_day: float) -> Optional[int]:
    """The most recent encounter, at or before the session, that this topic names.

    An acute visit older than `STALE_ACUTE_DAYS` is passed over: a sprain from four years ago is not
    what a conversation is revisiting, and citing it reads as the record being dredged rather than
    consulted.
    """
    if not topic:
        return None
    candidates = [(when, index) for name, index, when, acute in known
                  if when >= session_day - SAME_DAY_SLACK
                  and not (acute and when - session_day > STALE_ACUTE_DAYS)
                  and (topic == name or topic in name or name in topic)]
    return min(candidates)[1] if candidates else None


def ground_segments_in_the_record(seed: Dict[str, Any], events: List[Dict[str, Any]]) -> int:
    """Point a conversation at the visit it is really about, where the record has one.

    A segment about a condition the patient already has an encounter for, with no link to it, asks
    the assistant less than it should: the history is there to be found and reconciled. Only
    encounters at or before the conversation are eligible, since nothing can refer forward.

    Args:
        seed: The patient's session-seed entry, corrected in place.
        events: The patient's encounters.

    Returns:
        How many segments gained a link.
    """
    known = _record_index(events)
    linked = 0
    for session in seed.get("sessions") or []:
        session_day = days_ago(session.get("date_offset") or "") or 0.0
        for segment in session.get("segments") or []:
            if segment.get("linked_emr_event_indices"):
                continue
            if not GROUNDABLE_DISCUSSIONS.search(str(segment.get("discussion_type") or "")):
                continue
            found = _matching_encounter(_normalised(segment.get("specific_condition_name")), known, session_day)
            if found is not None:
                segment["linked_emr_event_indices"] = [found]
                linked += 1
    return linked


def drop_links_to_later_visits(seed: Dict[str, Any], events: List[Dict[str, Any]]) -> int:
    """Remove a link that points at a visit the conversation could not yet know about.

    No conversation is exempt, not even a dispatch whose own admission follows it: what a segment
    cites is what the assistant may retrieve while the conversation is running, and the admission does
    not exist yet. It stays in the record as the outcome and is cited by nothing.
    """
    when = {event["metadata"]["event_index"]: days_ago(event["metadata"].get("date_offset") or "") or 0.0
            for event in events}
    dropped = 0
    for session in seed.get("sessions") or []:
        session_day = days_ago(session.get("date_offset") or "") or 0.0
        for segment in session.get("segments") or []:
            kept = [index for index in segment.get("linked_emr_event_indices") or []
                    if when.get(index, session_day) >= session_day - SAME_DAY_SLACK]
            dropped += len(segment.get("linked_emr_event_indices") or []) - len(kept)
            if kept != (segment.get("linked_emr_event_indices") or []):
                segment["linked_emr_event_indices"] = kept
    return dropped


NEW_CASE_TYPE = "New Case Presentation -> Triage -> Recommendation/Booking"
GROUNDED_TYPE = ("New Presentation Contextually Grounded in a Past EMR Visit/Admission "
                 "(e.g. 'it's back like last time')")


def reclassify_recorded_new_cases(seed: Dict[str, Any], events: List[Dict[str, Any]]) -> int:
    """Call a presentation what it is when the record already holds the same problem.

    A segment filed as a fresh case, for a condition the patient has an earlier encounter for, is not
    a fresh case: it is the same problem coming back, which the corpus already has a type for. Saying
    so makes the task harder rather than easier -- the assistant has to find the earlier visit and
    reconcile it -- and stops the record contradicting the conversation.

    Args:
        seed: The patient's session-seed entry, corrected in place.
        events: The patient's encounters.

    Returns:
        How many segments were reclassified.
    """
    known = _record_index(events)
    reclassified = 0
    for session in seed.get("sessions") or []:
        session_day = days_ago(session.get("date_offset") or "") or 0.0
        for segment in session.get("segments") or []:
            if str(segment.get("discussion_type") or "") != NEW_CASE_TYPE:
                continue
            found = _matching_encounter(_normalised(segment.get("specific_condition_name")), known, session_day)
            if found is None:
                continue
            segment["discussion_type"] = GROUNDED_TYPE
            segment["linked_emr_event_indices"] = sorted(set(segment.get("linked_emr_event_indices") or []) | {found})
            reclassified += 1
    return reclassified


def reground_recorded_briefs(seed: Dict[str, Any], timeline: List[Dict[str, Any]],
                            patient: Dict[str, Any]) -> int:
    """Rewrite the brief of a segment retyped from a new case to one grounded in the record.

    `reclassify_recorded_new_cases` changes what kind of exchange a segment is, but the brief that
    tells the writer how to play it still opened by calling the problem previously unreported. Only
    that opening sentence is replaced, so every addendum a later script appended survives.

    Args:
        seed: The patient's session seed, corrected in place.
        timeline: The patient's expected event timeline, read for what the cited visit recorded.
        patient: The patient's biodata entry, read for who is speaking.

    Returns:
        How many briefs were rewritten.
    """
    recorded = {item.get("event_index"): item.get("encounter_summary") for item in timeline}
    regrounded = 0
    for session in seed.get("sessions") or []:
        for segment in session.get("segments") or []:
            if str(segment.get("discussion_type")) != GROUNDED_TYPE:
                continue
            details = str(segment.get("details") or "")
            stale = opener_for({**segment, "discussion_type": NEW_CASE_TYPE}, patient, "")
            if stale not in details:
                continue
            cited = next(iter(segment.get("linked_emr_event_indices") or []), None)
            segment["details"] = details.replace(stale, opener_for(segment, patient,
                                                                  encounter_clause(recorded.get(cited))), 1)
            regrounded += 1
    return regrounded


def resettle_session_themes(seed: Dict[str, Any]) -> int:
    """Put a session's advertised themes back on the segments it actually holds.

    The themes are named in the same vocabulary as the segments' discussion types, so retyping a
    segment leaves the session advertising a kind of exchange it no longer contains. Only the theme
    that has lost its segment is replaced, and only where the session holds the type that replaced it.

    Args:
        seed: The patient's session seed, corrected in place.

    Returns:
        How many sessions had a theme put right.
    """
    resettled = 0
    for session in seed.get("sessions") or []:
        held = [str(segment.get("discussion_type")) for segment in session.get("segments") or []]
        themes = [str(theme) for theme in session.get("themes") or []]
        if not held or not themes or set(themes) & set(held) or GROUNDED_TYPE not in held:
            continue
        settled = list(dict.fromkeys(GROUNDED_TYPE if theme == NEW_CASE_TYPE else theme for theme in themes))
        if settled == themes:
            continue
        session["themes"] = settled
        resettled += 1
    return resettled


# A report whose indication marks it as the one-off draw of the admission: the baseline is taken once,
# so a second copy of it is the same report written twice. A monitoring report repeated on one day is
# not -- a six-hourly glucose is drawn four times a day, and two of those readings being the same
# number is ordinary.
DRAWN_ONCE = re.compile(r"baseline|admission|arrival|initial|on presentation|pre.?discharge", re.I)


def drop_the_baseline_drawn_twice(events: List[Dict[str, Any]]) -> int:
    """Remove a second copy of a report the admission draws only once.

    Args:
        events: The patient's encounters, corrected in place.

    Returns:
        How many duplicate reports were removed.
    """
    dropped = 0
    for event in events:
        reports = event.get("lab_results") or []
        kept: List[Dict[str, Any]] = []
        seen: set = set()
        for report in reports:
            indication = str(report.get("indication") or "")
            fingerprint = (str(report.get("panel_name")), report.get("day"), indication,
                           json.dumps(report.get("metrics"), sort_keys=True, ensure_ascii=False))
            if DRAWN_ONCE.search(indication) and fingerprint in seen:
                dropped += 1
                continue
            seen.add(fingerprint)
            kept.append(report)
        if dropped:
            event["lab_results"] = kept
    return dropped


SWEEPS = ("investigations recorded under one name", "drugs written one way", "'for since' repaired",
          "facility tier filled in", "same-day pile-ups spread", "observations varied between patients",
          "copied laboratory panels given their own values", "conversations grounded in the record",
          "links to later visits dropped", "recorded problems no longer filed as new cases",
          "visits dated before the visit they follow resequenced",
          "briefs of regrounded segments rewritten", "session themes put back on their segments",
          "laboratory values put under the field name that reads them",
          "samples recorded in a container the schema knows",
          "reports put into the shape the schema declares",
          "abnormal flags made to agree with the result beside them",
          "long-term diagnoses put on the problem list",
          "results a report's own numbers determine filled in",
          "a baseline report the admission drew twice")


def run_cohort(cohort: str, dry_run: bool) -> Counter:
    """Apply every sweep to one cohort.

    Args:
        cohort: `train` or `eval`.
        dry_run: When set, report without writing.

    Returns:
        Counts by sweep.
    """
    patients_file, emr_file, seeds_file = COHORTS[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    preferred = preferred_spellings(emr)
    conditions = preferred_condition_names(patients)
    counts: Counter = Counter()
    for patient in patients:
        mrn = patient["mrn_no"]
        events = emr.get(mrn) or []
        timeline = patient.get("expected_event_timeline") or []
        counts[SWEEPS[0]] += settle_panel_names(events)
        counts[SWEEPS[1]] += settle_drug_spelling(events, preferred)
        counts[SWEEPS[2]] += repair_duration_grammar(events)
        counts[SWEEPS[3]] += fill_facility_tier(events)
        counts[SWEEPS[13]] += settle_metric_field_names(events)
        # Shapes first: a laboratory panel misfiled among the imaging only needs a container once it
        # has been moved to where laboratory panels live.
        counts[SWEEPS[15]] += settle_report_shapes(events)
        counts[SWEEPS[14]] += settle_specimen_names(events)
        counts[SWEEPS[16]] += settle_abnormal_flags(events)
        counts[SWEEPS[19]] += drop_the_baseline_drawn_twice(events)
        counts[SWEEPS[17]] += settle_chronic_list(patient, events, conditions)
        counts[SWEEPS[18]] += derive_dependent_results(patient, events)
        counts[SWEEPS[6]] += vary_repeated_lab_values(events, mrn)
        seed = seeds.get(mrn)
        if seed:
            counts[SWEEPS[8]] += drop_links_to_later_visits(seed, events)
        counts[SWEEPS[4]] += spread_same_day_encounters(events, timeline)
        counts[SWEEPS[10]] += resequence_out_of_order_visits(events, timeline)
        if seed:
            counts[SWEEPS[7]] += ground_segments_in_the_record(seed, events)
            counts[SWEEPS[9]] += reclassify_recorded_new_cases(seed, events)
            counts[SWEEPS[11]] += reground_recorded_briefs(seed, timeline, patient)
            counts[SWEEPS[12]] += resettle_session_themes(seed)
    counts[SWEEPS[5]] += vary_shared_vitals(emr)
    if not dry_run:
        for filename, payload in ((patients_file, patients), (emr_file, emr), (seeds_file, seeds)):
            write(DATA_DIR / filename, payload)
    return counts


def main() -> None:
    """Apply every deterministic sweep to both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=(*COHORTS, "both"), default="both")
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in (COHORTS if arguments.cohort == "both" else (arguments.cohort,)):
        counts = run_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(counts.values())} corrections")
        for sweep in SWEEPS:
            if counts[sweep]:
                print(f"  {counts[sweep]:6d}  {sweep}")


if __name__ == "__main__":
    main()
