"""Stop two visits in one record arriving with the same abnormal observations.

A documented finding sets a floor or a ceiling in `encounter_vitals`, and clamping to it discards
the per-encounter wobble: every encounter with the same finding and the same severity lands on the
band's edge. Sixty-four groups of visits share one abnormal reading for that reason -- a
hypertensive at 148/92 at two reviews two years apart, an atrial fibrillation rate-controlled at
130/80 and 78 beats at four, a child febrile at 38.6 at two visits fourteen months apart, and an
intensive-care admission for an exacerbation reading exactly like the clinic review before it.

`encounter_vitals` now moves the bound inwards by a variation of the encounter's own, salted per
vital, which stops the class recurring. This pass applies the same rule to the readings already
stored: every visit after the first of a group is moved off the edge, in the direction its own
findings allow, and the figures quoted in its note, its observation chart and its planned summary
follow. A reading that is unremarkable is left alone -- a normal set repeating across three hundred
visits is the design, not a fault -- and so is the first visit of each group, which keeps the
corpus's distribution of abnormal physiology where it was.

Nothing is moved unless every figure it changes can be found again afterwards: a visit whose note
still quotes the old reading in a vital's own position after the rewrite is reported and left as it
was, because a note contradicting its chart is worse than two visits that read alike.

Usage:
    python src/sampling/let_two_visits_not_share_one_abnormal_reading.py [--dry-run]
"""

import argparse
import collections
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.encounter_vitals import (ADULT_UNREMARKABLE_MAX_MMHG, UNREMARKABLE_MAX_TEMPERATURE_C,
                                       UNREMARKABLE_PULSE_FRACTIONS, Finding, _inwards,
                                       documented_findings, normal_vitals)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

# The three the builder varies. The respiratory rate and the saturation have never carried a
# wobble, so two visits agreeing on them is the generator's design and not a duplication.
THE_VARIED_VITALS = ("BP", "PR", "Temp_celsius")
# A plan that says the observations were unremarkable is not describing an abnormal reading.
IT_WAS_UNREMARKABLE = re.compile(r"within normal|normal limits|no abnormal", re.I)
# What the examination documents, read the way `repair_acute_vitals` reads it.
THE_EXAMINATION_FIELDS = ("objective", "observations", "hospital_course_narrative", "daily_notes")
# Which way a finding lets a reading move: a floor can only be exceeded, a ceiling undercut.
UPWARDS = (Finding.FEVER, Finding.LOW_GRADE_FEVER, Finding.HYPERTENSION,
           Finding.SEVERE_HYPERTENSION, Finding.TACHYCARDIA, Finding.TACHYPNOEA)
DOWNWARDS = (Finding.HYPOTHERMIA, Finding.HYPOTENSION, Finding.BRADYCARDIA, Finding.HYPOXIA)
A_TEMPERATURE_STEP_C = 0.1
# How far past its own variation a reading may step to find a figure no other visit of the record
# holds. Beyond this the band itself is too narrow to hold them all apart, and the visit is left.
HOW_FAR_A_READING_MAY_STEP_OUT = 4
# A figure quoted in a vital's own position: the label it belongs to, then the figure. A weight of
# 78 kg and the 78 of a blood pressure of 128/78 are not a pulse, so a pulse is only read where a
# pulse is named.
A_QUOTED_PRESSURE = re.compile(r"(?<![\d/])(?P<figure>\d{2,3}/\d{2,3})(?=(?:\s| | )*mmHg)")
A_QUOTED_PULSE = re.compile(
    r"(?P<label>\b(?:PR|HR|pulse|heart[\s‑-]*rate)\b(?:(?:\s| | )*(?:of|was|is|at))?"
    r"(?:\s| | )*~?(?:\s| | )*)(?P<figure>\d{2,3})(?!\d)", re.I)
A_QUOTED_TEMPERATURE = re.compile(
    r"(?P<label>\b(?:Temp|temperature)\b(?:(?:\s| | )*(?:of|was|is|at))?"
    r"(?:\s| | )*)(?P<figure>\d{2}(?:\.\d)?)(?!\d)", re.I)


def the_examination_of(encounter: Dict[str, Any]) -> str:
    """The prose a finding is documented in."""
    body = (encounter.get("note") or {}).get("note") or {}
    return " ".join(str(body.get(field, "")) for field in THE_EXAMINATION_FIELDS)


def the_pressure_in(reading: Dict[str, Any]) -> Optional[Tuple[int, int]]:
    """A recorded blood pressure as a pair of whole numbers, or `None` where it is unreadable."""
    try:
        systolic, diastolic = (int(part) for part in str(reading.get("BP", "")).split("/"))
    except (TypeError, ValueError):
        return None
    return systolic, diastolic


def the_way_it_may_move(findings, vital: str) -> int:
    """Which direction a reading may move in and still document what the examination documents.

    Args:
        findings: The findings the examination documents.
        vital: `BP`, `PR` or `Temp_celsius`.

    Returns:
        1 to move up, -1 to move down.
    """
    of_this_vital = {
        "BP": (Finding.HYPERTENSION, Finding.SEVERE_HYPERTENSION, Finding.HYPOTENSION),
        "PR": (Finding.TACHYCARDIA, Finding.BRADYCARDIA),
        "Temp_celsius": (Finding.FEVER, Finding.LOW_GRADE_FEVER, Finding.HYPOTHERMIA),
    }[vital]
    for finding in of_this_vital:
        if finding in findings:
            return 1 if finding in UPWARDS else -1
    return -1


def it_stays_unremarkable(value: float, floor: float, ceiling: float) -> bool:
    """Whether a reading with no finding on it is still inside the unremarkable band."""
    return floor <= value <= ceiling


def the_reading_moved(reading: Dict[str, Any], key: str, findings, age: float,
                      taken: Tuple[Tuple[Any, ...], ...] = (), step_out: int = 0) -> Dict[str, Any]:
    """One recorded reading moved off the band's edge by this encounter's own variation.

    A reading moved onto one another visit of the same record already holds has not been settled,
    only passed on, so the variation steps further out until the reading is this visit's alone.

    Args:
        reading: The encounter's recorded vital signs.
        key: Identifies the encounter, for the reproducible variation.
        findings: The findings its examination documents.
        age: The patient's age.
        taken: The readings the record's other visits hold.
        step_out: How far past the encounter's own variation this attempt is.

    Returns:
        The fields that change, which is empty where none safely can.
    """
    normal, moved = normal_vitals(age), {}
    further = step_out
    pressure = the_pressure_in(reading)
    if pressure is not None:
        step = (_inwards(key, "systolic") + further) * the_way_it_may_move(findings, "BP")
        systolic, diastolic = pressure[0] + step, pressure[1]
        if (Finding.HYPERTENSION in findings or Finding.SEVERE_HYPERTENSION in findings
                or Finding.HYPOTENSION in findings
                or it_stays_unremarkable(systolic, normal["SBP"] * 0.86,
                                         ADULT_UNREMARKABLE_MAX_MMHG[0] if age >= 18
                                         else normal["SBP"] * 1.12)):
            moved["BP"] = f"{systolic}/{diastolic}"
    pulse = reading.get("PR")
    if pulse:
        step = (_inwards(key, "pulse") + further) * the_way_it_may_move(findings, "PR")
        low, high = (normal["PR"] * fraction for fraction in UNREMARKABLE_PULSE_FRACTIONS)
        if (Finding.TACHYCARDIA in findings or Finding.BRADYCARDIA in findings
                or it_stays_unremarkable(pulse + step, low, high)):
            moved["PR"] = int(pulse + step)
    temperature = reading.get("Temp_celsius")
    if temperature:
        step = ((_inwards(key, "temperature") + further) * A_TEMPERATURE_STEP_C
                * the_way_it_may_move(findings, "Temp_celsius"))
        candidate = round(temperature + step, 1)
        if (Finding.FEVER in findings or Finding.LOW_GRADE_FEVER in findings
                or Finding.HYPOTHERMIA in findings
                or candidate <= UNREMARKABLE_MAX_TEMPERATURE_C):
            moved["Temp_celsius"] = candidate
    if not moved:
        return moved
    settled = tuple({**reading, **moved}.get(vital) for vital in THE_VARIED_VITALS)
    if settled not in taken:
        return moved
    if step_out >= HOW_FAR_A_READING_MAY_STEP_OUT:
        return {}
    return the_reading_moved(reading, key, findings, age, taken, step_out + 1)


def the_figures_rewritten(text: str, was: Dict[str, Any], now: Dict[str, Any]) -> str:
    """One field with every figure quoted in a vital's own position brought to the new reading.

    Args:
        text: The field as stored.
        was: The reading as it was.
        now: The fields that have changed.

    Returns:
        The field, rewritten.
    """
    for vital, finds_it in (("BP", A_QUOTED_PRESSURE), ("PR", A_QUOTED_PULSE),
                            ("Temp_celsius", A_QUOTED_TEMPERATURE)):
        if vital not in now:
            continue
        before, after = str(was[vital]), str(now[vital])

        def one(found: "re.Match[str]") -> str:
            if found.group("figure") != before:
                return found.group(0)
            return (found.groupdict().get("label") or "") + after

        text = finds_it.sub(one, text)
    return text


def it_still_quotes_the_old_reading(encounter: Dict[str, Any], was: Dict[str, Any],
                                   now: Dict[str, Any]) -> bool:
    """Whether any figure in a vital's own position still reads as the reading that has gone."""
    for field, text in ((encounter.get("note") or {}).get("note") or {}).items():
        if not isinstance(text, str):
            continue
        for vital, finds_it in (("BP", A_QUOTED_PRESSURE), ("PR", A_QUOTED_PULSE),
                                ("Temp_celsius", A_QUOTED_TEMPERATURE)):
            if vital in now and any(found.group("figure") == str(was[vital])
                                    for found in finds_it.finditer(text)):
                return True
    return False


def the_chart_and_the_plan_follow(encounter: Dict[str, Any], planned: Optional[Dict[str, Any]],
                                  was: Dict[str, Any], now: Dict[str, Any]) -> int:
    """Bring the arrival row of the observation chart and the planned summary to the new reading.

    Args:
        encounter: The visit, corrected in place.
        planned: The plan's entry for the visit, corrected in place.
        was: The reading as it was.
        now: The fields that have changed.

    Returns:
        How many places changed.
    """
    changed = 0
    chart = encounter.get("observation_chart") or []
    if chart:
        arrival = min(chart, key=lambda row: (row.get("day") or 0, str(row.get("clock_time") or "")))
        charted = arrival.get("vitals")
        if isinstance(charted, dict):
            for vital, value in now.items():
                if charted.get(vital) == was.get(vital):
                    charted[vital] = value
                    changed += 1
    for field in ("encounter_summary",):
        written = (planned or {}).get(field)
        if isinstance(written, str):
            settled = the_figures_rewritten(written, was, now)
            settled = settled.replace(f"BP {was['BP']}", f"BP {now['BP']}") if "BP" in now else settled
            if settled != written:
                planned[field] = settled
                changed += 1
    return changed


def the_groups_in(encounters: List[Dict[str, Any]], timeline: Dict[int, Dict[str, Any]]) -> List[List[int]]:
    """Every set of this record's visits that share one abnormal reading, oldest first.

    Args:
        encounters: The patient's visits.
        timeline: The planned entries, by event index, read for whether the plan calls the
            observations abnormal at all.

    Returns:
        One list of event indices per group of two or more.
    """
    seen: Dict[Tuple[Any, ...], List[int]] = collections.defaultdict(list)
    for encounter in encounters:
        reading = encounter.get("vitals") or {}
        if any(reading.get(vital) is None for vital in THE_VARIED_VITALS):
            continue
        index = (encounter.get("metadata") or {}).get("event_index")
        said = ((timeline.get(index) or {}).get("key_highlights") or {}).get("vitals_highlights") or []
        if not [one for one in said if not IT_WAS_UNREMARKABLE.search(str(one))]:
            continue
        seen[tuple(reading.get(vital) for vital in THE_VARIED_VITALS)].append(index)
    return [sorted(where) for where in seen.values() if len(where) > 1]


def the_record_settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]],
                       tally: collections.Counter) -> int:
    """Move every visit after the first of each group off the reading it shares, in place.

    Args:
        patient: The patient, whose planned timeline is corrected in place.
        encounters: Their visits, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many visits moved.
    """
    timeline = {entry.get("event_index"): entry
                for entry in patient.get("expected_event_timeline") or ()}
    byindex = {(one.get("metadata") or {}).get("event_index"): one for one in encounters}
    age = float(patient.get("age") or 0)
    moved = 0
    for group in the_groups_in(encounters, timeline):
        for index in group[1:]:
            encounter = byindex[index]
            was = dict(encounter.get("vitals") or {})
            findings = documented_findings(the_examination_of(encounter))
            taken = tuple(tuple((one.get("vitals") or {}).get(vital) for vital in THE_VARIED_VITALS)
                          for one in encounters
                          if (one.get("metadata") or {}).get("event_index") != index)
            now = the_reading_moved(was, f"{patient['mrn_no']}-{index}", findings, age, taken)
            if not now:
                tally["a reading no finding let move"] += 1
                continue
            note = (encounter.get("note") or {}).get("note") or {}
            rewritten = {field: the_figures_rewritten(text, was, now)
                         for field, text in note.items() if isinstance(text, str)}
            for field, text in rewritten.items():
                note[field] = text
            encounter["vitals"].update(now)
            if it_still_quotes_the_old_reading(encounter, was, now):
                for field, text in note.items():
                    if isinstance(text, str):
                        note[field] = the_figures_rewritten(text, now, was)
                encounter["vitals"].update({vital: was[vital] for vital in now})
                tally["a reading whose note still quoted the old figure, left alone"] += 1
                continue
            tally["a visit moved off a reading it shared with another"] += 1
            tally["the note, the chart and the plan following it"] += the_chart_and_the_plan_follow(
                encounter, timeline.get(index), was, now)
            moved += 1
    return moved


def correct(cohort: str, dry_run: bool) -> collections.Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: collections.Counter = collections.Counter()
    moved = sum(the_record_settled(patient, emr.get(patient["mrn_no"]) or [], tally)
                for patient in patients)
    if moved and not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patient_file, patients)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, args.dry_run)
        print(f"{cohort}: {tally['a visit moved off a reading it shared with another']} visits moved")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
