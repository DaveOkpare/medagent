"""Rebuild encounters whose clinical story was written for a different patient.

A condition's template tells one story: a fall that breaks an osteoporotic hip, leakage from a pelvic
floor weakened by childbirth. Where the patient is a child or a man, that story is wrong rather than
merely unusual. `encounter_clinical_library.template_for_patient` now picks the fitting variant, and
this script rebuilds the encounters that were written before it did.

An encounter is also quoted twice outside the EMR: by the plan item on the patient's expected timeline
and, through it, by the chat segments that ask about the visit. Rebuilding refreshes both, so a visit
cannot be remembered as an illness it was not.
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

from data.encounter_clinical_library import ClinicalTemplate, has_template, template_for, template_for_patient
from sampling.emr_encounter_builder import (
    DAYS_PER_YEAR, MENARCHE_AGE, MENOPAUSE_AGE, ClinicianRoster, PatientRecord, build_encounter,
    parse_date_offset_days_ago, recorded_weights,
)

DATA_DIR = ROOT / "data"

COHORT_FILES: Dict[str, Tuple[str, str, str]] = {
    "train": ("patients.json", "emr.json", "session_seeds.json"),
    "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json"),
}
_DIAGNOSED_WITH = re.compile(r"Diagnosed with (.+?);")
# `build_encounter` derives the visit's age from the patient's age and the encounter's date offset,
# so a variant is chosen against the age the patient was on the day, not the age they are now.
_PRESERVED_METADATA = ("event_index", "date_offset", "severity", "linked_condition")


# The negatives the builder now drops for a patient who cannot menstruate or conceive.
_FEMALE_REPRODUCTIVE_NEGATIVE = re.compile(r"[Nn]o (?:heavy periods|vaginal discharge|missed period)[^.]*")


def _note_body(event: Dict[str, Any]) -> str:
    """Every written field of one encounter's note, joined for searching."""
    note = (event.get("note") or {}).get("note") or {}
    return " ".join(value for value in note.values() if isinstance(value, str))


def _quotes(template: ClinicalTemplate, body: str) -> bool:
    """Whether the note was written from this template, judged by the sentences only it authors."""
    return any(authored and authored in body
               for authored in (template.exam, template.severe_exam, template.reasoning, template.severe_reasoning))


def _tells_another_patients_story(event: Dict[str, Any], patient: Dict[str, Any]) -> bool:
    """Whether the note quotes a template written for someone other than this patient.

    Comparing quoted sentences rather than the recorded diagnosis keeps the check honest for a variant
    that reaches the same diagnosis by another route, and lets the script run twice without rebuilding
    the same encounter twice.
    """
    condition = event["metadata"].get("linked_condition") or ""
    if not has_template(condition):
        return False
    base = template_for(condition)
    if not base.variants:
        return False
    fitting = template_for_patient(base, _age_at_visit(event, patient), str(patient.get("sex") or ""))
    body = _note_body(event)
    if _quotes(fitting, body):
        return False
    return any(_quotes(candidate, body) for candidate in (base, *(variant.template for variant in base.variants)))


def _age_at_visit(event: Dict[str, Any], patient: Dict[str, Any]) -> float:
    """The patient's age on the day of the encounter, as the builder computes it."""
    days_ago = parse_date_offset_days_ago(event["metadata"].get("date_offset") or "") or 0.0
    return max(0.0, float(patient.get("age") or 0.0) - days_ago / DAYS_PER_YEAR)


def _asks_an_impossible_question(event: Dict[str, Any], patient: Dict[str, Any]) -> bool:
    """Whether the note records a negative about periods or pregnancy the patient could not have."""
    age, sex = _age_at_visit(event, patient), str(patient.get("sex") or "")
    if sex.upper().startswith("F") and MENARCHE_AGE <= age < MENOPAUSE_AGE:
        return False
    return bool(_FEMALE_REPRODUCTIVE_NEGATIVE.search(_note_body(event)))


def _recorded_diagnosis(event: Dict[str, Any]) -> str:
    """The name of the encounter's first recorded diagnosis."""
    return ((event["metadata"].get("diagnoses") or [{}])[0].get("name")) or ""


def _timeline_item(patient: Dict[str, Any], event: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The plan item on the patient's expected timeline that summarises this encounter."""
    index = event["metadata"].get("event_index")
    return next((item for item in patient.get("expected_event_timeline") or [] if item.get("event_index") == index), None)


def _remembered_as_another_illness(event: Dict[str, Any], patient: Dict[str, Any]) -> bool:
    """Whether the plan item summarising this encounter names a diagnosis the encounter does not."""
    item = _timeline_item(patient, event)
    if item is None:
        return False
    summarised = _DIAGNOSED_WITH.search(item.get("encounter_summary") or "")
    return summarised is not None and summarised.group(1) != _recorded_diagnosis(event)


def needs_rebuild(event: Dict[str, Any], patient: Dict[str, Any]) -> bool:
    """Whether this encounter was written for a different kind of patient.

    A summary naming a different diagnosis is not grounds for rebuilding. The summary summarises the
    visit, so where the two disagree the record is the authority and `restate_diagnosis` brings the
    summary onto it -- rebuilding from a template would throw away a note written as a clinician
    writes one to make it agree with its own outline.

    Args:
        event: One EMR encounter.
        patient: The patient's biodata entry.

    Returns:
        `True` when the story or the questions asked belong to someone else.
    """
    return _tells_another_patients_story(event, patient) or _asks_an_impossible_question(event, patient)


def restate_diagnosis(patient: Dict[str, Any], event: Dict[str, Any]) -> bool:
    """Make the plan item's summary name the diagnosis the encounter actually records.

    Args:
        patient: The patient's biodata entry, whose timeline is corrected in place.
        event: The encounter the summary describes.

    Returns:
        Whether the summary was restated.
    """
    item = _timeline_item(patient, event)
    recorded = _recorded_diagnosis(event)
    if item is None or not recorded or not _remembered_as_another_illness(event, patient):
        return False
    summary = str(item.get("encounter_summary") or "")
    item["encounter_summary"] = _DIAGNOSED_WITH.sub(lambda _: f"Diagnosed with {recorded};", summary, count=1)
    return item["encounter_summary"] != summary


def rebuild(event: Dict[str, Any], patient: Dict[str, Any], events: List[Dict[str, Any]],
            roster: ClinicianRoster) -> Dict[str, Any]:
    """Rewrite one encounter from the template that fits the patient.

    Args:
        event: The encounter to replace.
        patient: The patient's biodata entry.
        events: The patient's encounters, read for the weights already recorded.
        roster: Clinicians available in this cohort.

    Returns:
        The rebuilt encounter and the plan item that summarises it.
    """
    metadata = {key: event["metadata"][key] for key in _PRESERVED_METADATA}
    record = PatientRecord(patient=patient, weights=tuple(recorded_weights(events)))
    rebuilt = build_encounter(metadata, record, roster)
    return rebuilt, rebuilt.pop("_plan_item")


def requote(patient: Dict[str, Any], seed: Optional[Dict[str, Any]], plan_item: Dict[str, Any]) -> None:
    """Replace the old summary of one encounter wherever it is quoted.

    Args:
        patient: The patient's biodata entry, whose expected timeline holds the summary.
        seed: The patient's session-seed entry, whose segments quote it, or `None`.
        plan_item: The freshly built plan item.
    """
    item = next((entry for entry in patient.get("expected_event_timeline") or []
                 if entry.get("event_index") == plan_item["event_index"]), None)
    if item is None:
        return
    stale, fresh = item.get("encounter_summary") or "", plan_item["encounter_summary"]
    item.update(plan_item)
    if not stale or stale == fresh or seed is None:
        return
    for session in seed.get("sessions") or []:
        for segment in session.get("segments") or []:
            if stale in (segment.get("details") or ""):
                segment["details"] = segment["details"].replace(stale, fresh)


def run_cohort(name: str, dry_run: bool) -> Counter:
    """Rebuild every misfitting encounter in one cohort.

    Args:
        name: `train` or `eval`.
        dry_run: When set, report without writing.

    Returns:
        Counts of encounters rebuilt, by the diagnosis they used to carry.
    """
    patients_file, emr_file, seeds_file = COHORT_FILES[name]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    roster = ClinicianRoster(emr, {entry["mrn_no"]: entry["nationality"] for entry in patients})
    counts: Counter = Counter()
    for patient in patients:
        events = emr.get(patient["mrn_no"]) or []
        for position, event in enumerate(events):
            if needs_rebuild(event, patient):
                counts[_recorded_diagnosis(event)] += 1
                events[position], plan_item = rebuild(event, patient, events, roster)
                requote(patient, seeds.get(patient["mrn_no"]), plan_item)
            elif restate_diagnosis(patient, event):
                counts["plan summaries brought onto the diagnosis recorded"] += 1
    if not dry_run:
        for filename, payload in ((patients_file, patients), (emr_file, emr), (seeds_file, seeds)):
            (DATA_DIR / filename).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return counts


def main() -> None:
    """Rebuild misfitting encounters across the cohorts named on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=(*COHORT_FILES, "both"), default="both")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for cohort in COHORT_FILES if args.cohort == "both" else (args.cohort,):
        counts = run_cohort(cohort, args.dry_run)
        print(f"{cohort}: {sum(counts.values())} encounters rebuilt or summaries restated")
        for diagnosis, count in counts.most_common():
            print(f"  {count:4d}  {diagnosis}")


if __name__ == "__main__":
    main()
