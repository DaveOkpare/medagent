"""
Writes the pregnancy into a visit that happened during one and never mentioned it.

Every visit added for an emergency was written from the plan for that emergency, and the plan did not
say the woman was pregnant. Four of them landed in the months before a delivery the record already
holds, so the chart now has a woman going through diabetic ketoacidosis or a hypoxic pneumonia with no
sign anywhere that she was carrying a baby at the time -- and an emergency in a pregnant woman is
managed differently, which is the point.

The pregnancy is written in as the corpus already writes an incidental one: a diagnosis naming the
gestation, a sentence in the history, and a line in the plan for the obstetric review such a visit
would actually have triggered. The gestation is counted back from the delivery the record holds rather
than chosen.

Usage:
    python src/sampling/note_the_pregnancy.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "viz"))

import semantic_checks as checks

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

DAYS_PER_WEEK = 7
FULL_TERM_WEEKS = 40
# The corpus's own name for a pregnancy that is not what the visit is about, and its ICD-10 code.
INCIDENTAL_PREGNANCY = "Pregnant state, incidental ({weeks} weeks' gestation)"
INCIDENTAL_PREGNANCY_CODE = "Z33.1"
# Where the pregnancy is stated in the prose, and what a visit like this does about it.
HISTORY_SENTENCE = "She is {weeks} weeks pregnant, and the pregnancy is otherwise uncomplicated."
PLAN_SENTENCE = ("Obstetric review requested, given that she is {weeks} weeks pregnant, and fetal "
                 "heart rate monitored alongside her own observations.")
# The note fields the two sentences belong in, in the order they are tried.
HISTORY_FIELDS = ("subjective", "interval_history", "reason_for_visit", "hospital_course_narrative")
PLAN_FIELDS = ("plan", "post_discharge_plan", "disposition")


def gestation_at(record: checks.PatientRecord, encounter: checks.Encounter) -> Optional[int]:
    """How many weeks pregnant the woman was at a visit, counted back from her delivery.

    Args:
        record: The patient as the viewer reads them.
        encounter: The visit in question.

    Returns:
        Weeks of gestation, or `None` when no delivery follows the visit closely enough to say.
    """
    following = [visit for visit in record.encounters
                 if checks._is_delivery(visit) and visit.days > encounter.days]
    if not following:
        return None
    delivery = min(following, key=lambda visit: visit.days)
    carried = checks._stated_weeks(delivery.note) or FULL_TERM_WEEKS
    weeks = carried - (delivery.days - encounter.days) / DAYS_PER_WEEK
    return round(weeks) if 1 <= weeks <= FULL_TERM_WEEKS else None


def unrecorded_pregnancies(record: checks.PatientRecord) -> Dict[int, int]:
    """The visits of one patient that happened during a pregnancy and never said so.

    Args:
        record: The patient as the viewer reads them.

    Returns:
        Event index to the gestation in weeks at that visit.
    """
    wanted: Dict[int, int] = {}
    for finding in checks.check_pregnancy_episodes(record, checks.CohortContext()):
        if finding.code != "pregnancy_unrecorded":
            continue
        for node in finding.nodes:
            visit = next((item for item in record.encounters if item.node == node), None)
            if visit is None or checks._is_delivery(visit):
                continue
            weeks = gestation_at(record, visit)
            if weeks is not None:
                wanted[visit.index] = weeks
    return wanted


def note_pregnancies(events: List[Dict[str, Any]], wanted: Dict[int, int], tally: Counter) -> int:
    """Write the pregnancy into every visit of one patient that happened during one.

    Args:
        events: The patient's encounters, corrected in place.
        wanted: Event index to the gestation in weeks.
        tally: Counter of what was written, updated in place.

    Returns:
        How many visits were corrected.
    """
    changed = 0
    for event in events:
        weeks = wanted.get(event["metadata"]["event_index"])
        if weeks is None:
            continue
        event["metadata"].setdefault("diagnoses", []).append(
            {"name": INCIDENTAL_PREGNANCY.format(weeks=weeks), "icd10_code": INCIDENTAL_PREGNANCY_CODE})
        _add_sentence(event, HISTORY_FIELDS, HISTORY_SENTENCE.format(weeks=weeks))
        _add_sentence(event, PLAN_FIELDS, PLAN_SENTENCE.format(weeks=weeks))
        tally[f"a visit at {weeks} weeks' gestation that did not mention the pregnancy"] += 1
        changed += 1
    return changed


def _add_sentence(event: Dict[str, Any], fields: tuple, sentence: str) -> None:
    """Append a sentence to the first of these note fields the encounter actually wrote.

    Args:
        event: The encounter, whose note is corrected in place.
        fields: The fields to try, in order.
        sentence: What to append.
    """
    note = (event.get("note") or {}).get("note") or {}
    for field in fields:
        written = note.get(field)
        if isinstance(written, str) and written.strip():
            note[field] = f"{written.rstrip()} {sentence}"
            return


def note_cohort(cohort: str, dry_run: bool) -> Counter:
    """Write the pregnancy into every visit of one cohort that happened during one.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        Counter of what was written.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    for patient in patients:
        events = emr.get(patient["mrn_no"]) or []
        record = checks.build_record(patient, events, {})
        note_pregnancies(events, unrecorded_pregnancies(record), tally)
    if not dry_run:
        (DATA_DIR / emr_file).write_text(json.dumps(emr, indent=2, ensure_ascii=False), encoding="utf-8")
    return tally


def main() -> None:
    """Writes the pregnancy into the visits that happened during one and never said so."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = note_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} visits")
        for reason, count in tally.most_common():
            print(f"  {count:5d}  {reason}")


if __name__ == "__main__":
    main()
