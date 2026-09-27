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
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.emr_refinement_seeds import canonical_panel
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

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


# ---- dates -------------------------------------------------------------------------------------

DAYS_PER_MONTH = 30.44
# Encounters genuinely on one day happen; a pile of them on the same month boundary is the offset
# vocabulary being coarse, so they are spread across that month instead.
MAX_ENCOUNTERS_PER_OFFSET = 2


def spread_same_day_encounters(events: List[Dict[str, Any]], timeline: List[Dict[str, Any]]) -> int:
    """Spread a pile-up of encounters sharing one date offset across the month it names.

    Args:
        events: The patient's encounters, corrected in place.
        timeline: The patient's expected event timeline, corrected in place.

    Returns:
        How many encounters were given a new date.
    """
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for event in events:
        grouped[str(event["metadata"].get("date_offset"))].append(event)
    moved = 0
    for offset, sharing in grouped.items():
        if len(sharing) <= MAX_ENCOUNTERS_PER_OFFSET or "month" not in offset:
            continue
        anchor = days_ago(offset)
        if not anchor:
            continue
        anchor = int(anchor)
        for step, event in enumerate(sharing[MAX_ENCOUNTERS_PER_OFFSET:], start=1):
            # Earlier, not later. A visit nudged forward can end up after the conversation that
            # refers back to it, which would quietly break the link.
            shifted = anchor + min(step * 5, int(DAYS_PER_MONTH) - 2)
            if shifted < 1:
                continue
            written = f"-{shifted} days"
            event["metadata"]["date_offset"] = written
            for item in timeline:
                if item.get("event_index") == event["metadata"]["event_index"]:
                    item["planned_date_offset"] = written
            moved += 1
    return moved


# ---- grounding the conversations in the record --------------------------------------------------

# Discussion types where reaching for the patient's own record is part of the task. A myth-busting
# question about someone else's illness is not made better by attaching a visit to it.
GROUNDABLE_DISCUSSIONS = re.compile(
    r"Requires Consulting|New Case Presentation|Collaborative Care|Lifestyle-Change|Educational Inquiry"
    r"|Administrative|Grounded in a Past EMR|Past EMR Visit|Retrieval/Clarification", re.I)
# A conversation cannot refer to a visit that has not happened yet; one day's slack covers a visit
# and a call about it on the same day.
SAME_DAY_SLACK = 1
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
    """Remove a link that points at a visit the conversation could not yet know about."""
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


SWEEPS = ("investigations recorded under one name", "drugs written one way", "'for since' repaired",
          "facility tier filled in", "same-day pile-ups spread", "observations varied between patients",
          "copied laboratory panels given their own values", "conversations grounded in the record",
          "links to later visits dropped", "recorded problems no longer filed as new cases")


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
    counts: Counter = Counter()
    for patient in patients:
        mrn = patient["mrn_no"]
        events = emr.get(mrn) or []
        timeline = patient.get("expected_event_timeline") or []
        counts[SWEEPS[0]] += settle_panel_names(events)
        counts[SWEEPS[1]] += settle_drug_spelling(events, preferred)
        counts[SWEEPS[2]] += repair_duration_grammar(events)
        counts[SWEEPS[3]] += fill_facility_tier(events)

        counts[SWEEPS[6]] += vary_repeated_lab_values(events, mrn)
        seed = seeds.get(mrn)
        if seed:
            counts[SWEEPS[8]] += drop_links_to_later_visits(seed, events)
        counts[SWEEPS[4]] += spread_same_day_encounters(events, timeline)
        if seed:
            counts[SWEEPS[7]] += ground_segments_in_the_record(seed, events)
            counts[SWEEPS[9]] += reclassify_recorded_new_cases(seed, events)
    counts[SWEEPS[5]] += vary_shared_vitals(emr)
    if not dry_run:
        for filename, payload in ((patients_file, patients), (emr_file, emr), (seeds_file, seeds)):
            (DATA_DIR / filename).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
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
