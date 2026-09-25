"""Put every mention of a pregnancy in one patient's record on the same pregnancy.

Encounters carry an incidental note that the patient was pregnant and how many weeks along. Those
weeks were chosen per encounter, so one record can date two conceptions months apart, stamp a
pregnancy onto the miscarriage that ended it, or leave a mother 23 weeks pregnant while she is being
treated for postpartum depression. Each stamp is re-dated from the pregnancy the record actually
describes, and dropped where no pregnancy can hold it.
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jobs.common.date_offsets import parse_date_offset_days_ago

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, Tuple[str, str]] = {"train": ("emr.json", "patients.json"),
                                           "eval": ("emr_eval.json", "patient_eval.json")}

DAYS_PER_WEEK = 7
# A pregnancy stamped at fewer than five weeks predates the missed period that would reveal it, and
# one past forty-two is post-term; neither can be recorded as an incidental finding.
GESTATION_BOUNDS_WEEKS = (5, 42)
MAX_FUNDAL_HEIGHT_CM = 45.0
# Two gestational ages this far apart still describe one pregnancy, allowing for dating by memory.
CONCEPTION_TOLERANCE_DAYS = 21
PREGNANCY_DAYS = 280

INCIDENTAL_DIAGNOSIS = re.compile(r"^Pregnant state, incidental \((\d{1,2}) weeks' gestation\)$")
INCIDENTAL_SENTENCE = re.compile(r"\s*(?:She|He|They) is (\d{1,2}) weeks' pregnant by dates[^.]*\.")
STATED_GESTATION = re.compile(r"(\d{1,2}) weeks'? (?:pregnant|gestation|of gestation|of pregnancy)")
FUNDAL_HEIGHT = re.compile(r"(?i)(fundal height )(\d+(?:\.\d+)?)( cm)")
# A pregnancy that has ended, or a body that has just fed a baby, cannot also be carrying one.
PREGNANCY_ENDS = re.compile(r"miscarriage|abortion|ectopic|delivery|delivered|stillbirth|postpartum haemorrhage", re.I)
FULL_TERM_WEEKS = 40
INCIDENTAL_ICD10 = "Z33.1"
ANTENATAL_SENTENCE = " She is {weeks} weeks' pregnant by dates and booked for antenatal care."
# The field a visit's story is told in, where the pregnancy belongs alongside it.
NARRATIVE_FIELDS = ("subjective", "history_of_presenting_illness", "hospital_course_narrative", "reason")
# Noting a pregnancy on a visit that prescribed one of these would turn a gap in the record into a
# contradiction in it, so the visit is left as it stands for a clinician to judge.
UNSAFE_IN_PREGNANCY = re.compile(
    r"lisinopril|enalapril|captopril|ramipril|perindopril|losartan|valsartan|candesartan|telmisartan"
    r"|atorvastatin|simvastatin|rosuvastatin|pravastatin|warfarin|valpro|methotrexate|isotretinoin", re.I)
PREGNANCY_OVER = re.compile(r"post-?partum|puerper|engorge|lactation|miscarriage|abortion|delivery|delivered", re.I)


def _days_ago(event: Dict[str, Any]) -> float:
    """How many days before today this encounter happened."""
    return parse_date_offset_days_ago(event["metadata"].get("date_offset") or "") or 0.0


def _note_fields(event: Dict[str, Any]) -> Dict[str, str]:
    """The encounter's written note fields."""
    return {key: value for key, value in ((event.get("note") or {}).get("note") or {}).items() if isinstance(value, str)}


def _stamp_weeks(event: Dict[str, Any]) -> Optional[int]:
    """The gestation the incidental pregnancy diagnosis claims, or `None` when there is no such diagnosis."""
    for diagnosis in event["metadata"].get("diagnoses") or []:
        match = INCIDENTAL_DIAGNOSIS.match(diagnosis.get("name") or "")
        if match:
            return int(match.group(1))
    return None


def _narrated_weeks(event: Dict[str, Any]) -> Optional[int]:
    """The gestation the encounter's own narrative states, ignoring the incidental stamp's sentence."""
    for value in _note_fields(event).values():
        match = STATED_GESTATION.search(INCIDENTAL_SENTENCE.sub("", value))
        if match:
            return int(match.group(1))
    return None


def _conception_days_ago(event: Dict[str, Any], weeks: int) -> float:
    """How many days before today the pregnancy this encounter describes began."""
    return _days_ago(event) + weeks * DAYS_PER_WEEK


def _anchors(events: List[Dict[str, Any]]) -> List[float]:
    """Conception days the record fixes in its own right: a stated gestation, or a pregnancy ending."""
    narrated = {_conception_days_ago(event, weeks)
                for event in events for weeks in (_narrated_weeks(event),) if weeks}
    return sorted(narrated | set(_conceptions_that_ended(events)))


def _weeks_from(conception_days_ago: float, event: Dict[str, Any]) -> Optional[int]:
    """The gestation this encounter falls at within a pregnancy conceived then, if it falls within one."""
    weeks = round((conception_days_ago - _days_ago(event)) / DAYS_PER_WEEK)
    low, high = GESTATION_BOUNDS_WEEKS
    return weeks if low <= weeks <= high else None


def _restamp(event: Dict[str, Any], weeks: Optional[int]) -> None:
    """Re-date the incidental pregnancy to `weeks`, or remove it when `weeks` is `None`."""
    metadata = event["metadata"]
    if weeks is None:
        metadata["diagnoses"] = [entry for entry in metadata.get("diagnoses") or []
                                 if not INCIDENTAL_DIAGNOSIS.match(entry.get("name") or "")]
    else:
        for entry in metadata.get("diagnoses") or []:
            if INCIDENTAL_DIAGNOSIS.match(entry.get("name") or ""):
                entry["name"] = f"Pregnant state, incidental ({weeks} weeks' gestation)"
    note = (event.get("note") or {}).get("note") or {}
    for key, value in _note_fields(event).items():
        replacement = "" if weeks is None else lambda match: match.group(0).replace(match.group(1), str(weeks), 1)
        note[key] = INCIDENTAL_SENTENCE.sub(replacement, value)


def _is_postpartum(event: Dict[str, Any]) -> bool:
    """Whether the encounter treats a body that has already finished a pregnancy."""
    return any(PREGNANCY_OVER.search(entry.get("name") or "") for entry in event["metadata"].get("diagnoses") or [])


def _still_carrying_at(conception_days_ago: float, events: List[Dict[str, Any]]) -> bool:
    """Whether a pregnancy conceived then would still be running at a later postpartum visit."""
    return any(conception_days_ago - PREGNANCY_DAYS < _days_ago(event) < conception_days_ago
               for event in events if _is_postpartum(event))


def _resolved_weeks(event: Dict[str, Any], anchors: List[float], events: List[Dict[str, Any]]) -> Optional[int]:
    """The gestation this encounter's incidental stamp should carry, `None` when no pregnancy holds it."""
    if _is_postpartum(event):
        return None
    narrated = _narrated_weeks(event)
    if narrated:
        return narrated
    for anchor in anchors:
        weeks = _weeks_from(anchor, event)
        if weeks and not _still_carrying_at(anchor, events):
            return weeks
    return None


def _median_conception(stamped: List[Dict[str, Any]]) -> List[float]:
    """A single conception day for a record that never describes its pregnancy directly."""
    conceptions = sorted(_conception_days_ago(event, _stamp_weeks(event)) for event in stamped)
    return [conceptions[len(conceptions) // 2]] if conceptions else []


def _conceptions_that_ended(events: List[Dict[str, Any]]) -> List[float]:
    """The conception day of every pregnancy the record shows coming to an end."""
    days = []
    for event in events:
        if any(PREGNANCY_ENDS.search(entry.get("name") or "") for entry in event["metadata"].get("diagnoses") or []):
            days.append(_conception_days_ago(event, _narrated_weeks(event) or FULL_TERM_WEEKS))
    return sorted(days)


def _mentions_a_pregnancy(event: Dict[str, Any]) -> bool:
    """Whether this encounter already says the patient was pregnant."""
    return _stamp_weeks(event) is not None or _narrated_weeks(event) is not None


def _prescribes_a_teratogen(event: Dict[str, Any]) -> bool:
    """Whether this encounter ordered a drug that must not be given in pregnancy."""
    ordered = " ".join(str(order.get("drug_name") or "") for order in event.get("medications") or [])
    return UNSAFE_IN_PREGNANCY.search(ordered) is not None


def record_the_pregnancy(events: List[Dict[str, Any]]) -> int:
    """Note the pregnancy on the visits that happened during it and never mentioned it.

    A delivery or a miscarriage dates a pregnancy backwards. A visit inside those months that says
    nothing about it reads as though the patient were not pregnant at the time.

    Args:
        events: The patient's encounters, corrected in place.

    Returns:
        How many encounters gained the pregnancy.
    """
    recorded = 0
    for conception in _conceptions_that_ended(events):
        if _still_carrying_at(conception, events):
            continue
        for event in events:
            note = (event.get("note") or {}).get("note") or {}
            field = next((name for name in NARRATIVE_FIELDS if isinstance(note.get(name), str)), None)
            weeks = _weeks_from(conception, event)
            if (weeks is None or field is None or _mentions_a_pregnancy(event) or _is_postpartum(event)
                    or _prescribes_a_teratogen(event)):
                continue
            event["metadata"].setdefault("diagnoses", []).append(
                {"name": f"Pregnant state, incidental ({weeks} weeks' gestation)", "icd10_code": INCIDENTAL_ICD10})
            note[field] = note[field].rstrip() + ANTENATAL_SENTENCE.format(weeks=weeks)
            recorded += 1
    return recorded


def correct_fundal_heights(events: List[Dict[str, Any]]) -> int:
    """Record a fundal height in centimetres rather than the patient's own height.

    Args:
        events: One patient's encounters, corrected in place.

    Returns:
        How many note fields were corrected.
    """
    corrected = 0
    for event in events:
        weeks = _narrated_weeks(event)
        note = (event.get("note") or {}).get("note") or {}
        for key, value in _note_fields(event).items():
            match = FUNDAL_HEIGHT.search(value)
            if not weeks or not match or float(match.group(2)) <= MAX_FUNDAL_HEIGHT_CM:
                continue
            note[key] = value.replace(match.group(0), f"{match.group(1)}{weeks}{match.group(3)}")
            corrected += 1
    return corrected


DAYS_PER_MONTH = 30.44
# A visit for a newborn's mother falls a fortnight or so either side of the pregnancy it belongs to.
POSTPARTUM_GAP_DAYS = 14
BEFORE_CONCEPTION_GAP_DAYS = 30


def _as_offset(days_ago: float) -> str:
    """The date offset a record writes for a visit this many days ago."""
    if days_ago < 45:
        return f"-{max(1, round(days_ago / DAYS_PER_WEEK))} weeks"
    return f"-{round(days_ago / DAYS_PER_MONTH)} months"


def _rehomed_days(conception_days_ago: float, events: List[Dict[str, Any]]) -> float:
    """When a postpartum visit sitting inside this pregnancy belongs instead.

    After the pregnancy ends where that date has already passed and no later pregnancy covers it,
    otherwise before it was conceived, with the earlier baby it must be about.
    """
    after_delivery = conception_days_ago - PREGNANCY_DAYS - POSTPARTUM_GAP_DAYS
    if after_delivery > 0 and not _within_a_pregnancy(after_delivery, events):
        return after_delivery
    return conception_days_ago + BEFORE_CONCEPTION_GAP_DAYS


def _within_a_pregnancy(days_ago: float, events: List[Dict[str, Any]]) -> bool:
    """Whether any pregnancy the record narrates was running on that day."""
    return any(conception - PREGNANCY_DAYS < days_ago < conception
               for event in events for weeks in (_narrated_weeks(event),) if weeks
               for conception in (_conception_days_ago(event, weeks),))


def _redate(event: Dict[str, Any], timeline: List[Dict[str, Any]], days_ago: float) -> None:
    """Move one encounter, and the plan item that expects it, to a new date."""
    offset = _as_offset(days_ago)
    event["metadata"]["date_offset"] = offset
    for item in timeline:
        if item.get("event_index") == event["metadata"]["event_index"]:
            item["planned_date_offset"] = offset


def rehome_postpartum_visits(events: List[Dict[str, Any]], timeline: List[Dict[str, Any]]) -> int:
    """Move a visit about a newborn out of the middle of a pregnancy that was still being carried.

    Args:
        events: The patient's encounters, corrected in place.
        timeline: The patient's expected event timeline, corrected in place.

    Returns:
        How many encounters were moved.
    """
    moved = 0
    for event in events:
        if not _is_postpartum(event) or _narrated_weeks(event):
            continue
        days = _days_ago(event)
        carrying = next((_conception_days_ago(source, weeks) for source in events
                         for weeks in (_narrated_weeks(source),) if weeks
                         and _conception_days_ago(source, weeks) - PREGNANCY_DAYS < days < _conception_days_ago(source, weeks)), None)
        if carrying is None:
            continue
        _redate(event, timeline, _rehomed_days(carrying, events))
        moved += 1
    return moved


def correct_patient(events: List[Dict[str, Any]], timeline: List[Dict[str, Any]]) -> Counter:
    """Put every pregnancy mention in one patient's record on the same pregnancy.

    Args:
        events: The patient's encounters, corrected in place.
        timeline: The patient's expected event timeline, corrected in place.

    Returns:
        Counts of stamps re-dated, dropped, visits moved, and fundal heights corrected.
    """
    counts: Counter = Counter()
    counts["fundal heights corrected"] += correct_fundal_heights(events)
    counts["postpartum visits moved"] += rehome_postpartum_visits(events, timeline)
    stamped = [event for event in events if _stamp_weeks(event) is not None]
    if not stamped:
        return counts
    anchors = _anchors(events) or _median_conception(stamped)
    for event in stamped:
        weeks = _resolved_weeks(event, anchors, events)
        if weeks == _stamp_weeks(event):
            continue
        counts["stamps dropped" if weeks is None else "stamps re-dated"] += 1
        _restamp(event, weeks)
    counts["pregnancies noted on the visits during them"] += record_the_pregnancy(events)
    return counts


def run_cohort(name: str, dry_run: bool) -> Counter:
    """Correct every pregnancy timeline in one cohort.

    Args:
        name: `train` or `eval`.
        dry_run: When set, report without writing.

    Returns:
        Counts of the corrections made.
    """
    emr_file, patients_file = COHORT_FILES[name]
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    counts: Counter = Counter()
    for patient in patients:
        events = emr.get(patient["mrn_no"]) or []
        counts.update(correct_patient(events, patient.get("expected_event_timeline") or []))
    if not dry_run:
        for filename, payload in ((emr_file, emr), (patients_file, patients)):
            (DATA_DIR / filename).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return counts


def main() -> None:
    """Correct pregnancy timelines across the cohorts named on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=(*COHORT_FILES, "both"), default="both")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for cohort in COHORT_FILES if args.cohort == "both" else (args.cohort,):
        counts = run_cohort(cohort, args.dry_run)
        print(f"{cohort}: {sum(counts.values())} corrections")
        for label, count in counts.most_common():
            print(f"  {count:4d}  {label}")


if __name__ == "__main__":
    main()
