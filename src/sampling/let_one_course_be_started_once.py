"""Let one course of tuberculosis treatment be started once.

Ten visits in the eval cohort start a six-month tuberculosis regimen a patient is already taking.
Sefou's chart begins the intensive phase at three separate visits across seven months. Njoroge is
told at one visit that he has "never received anti-tuberculous medication" after nineteen months of
it, and his chart says at different visits that he has completed the treatment, is currently
receiving it, and is continuing the intensive phase. Aichatou is initiated on a retreatment regimen
and then, on the same day, presented as a fresh diagnosis denying any prior tuberculosis treatment.

The fault is in the authored plan, not only in the notes. Twenty-nine eval timeline summaries carry
the same sentence -- "Diagnosed with Bacteriologically confirmed drug-susceptible pulmonary
tuberculosis; start 6-month regimen (2 months RHZE, 4 months RH) under DOT, pyridoxine, HIV test,
household contact screening and nutritional support" -- and the notes were written from it, so each
visit for the illness reads as the day it was found. One of EV000153's even says so in the summary:
"This was the second such episode recorded".

Tuberculosis is one of the few illnesses whose treatment the corpus itself dates: six months, two
of them intensive. So the visits are grouped into courses by their own spacing, with a gap of more
than eight months beginning a new one, and only the first visit of a course starts anything. The
later ones become what they are -- a review on treatment -- in the summary, in the acuity, and in
the sentences that claimed otherwise.

Nothing is renumbered and no visit is removed: each kept its own observations, its own laboratory
work and its own concerns about the cost of the medicines, which is what these conversations are
built on.

A genuine second episode is left alone. EV000153's third visit for it falls two hundred and fifty
days after the second, past the end of any course, and EV000215's relapses are three years apart
and say so; those start their own regimens. What EV000153's third episode does lose is the claim
that she denies "any previous treatment for tuberculosis", which by then she has had twice.

Nineteen patients across both cohorts have more than one visit for tuberculosis. The nine left
untouched either space them more than a course apart or already read as reviews.

Usage:
    python src/sampling/let_one_course_be_started_once.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from schema.base import AcuityLevel

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

IT_IS_TUBERCULOSIS = re.compile(r"ubercul", re.I)
# Six months of treatment with two months' grace. A visit further than this from the one before it
# is the start of its own course rather than a point inside the last one.
A_COURSE_RUNS_FOR_DAYS = 240.0
# A note that says the treatment is already under way, whatever the spacing of the visits says.
# EV000153's last episode begins at a visit the chart does not hold, and its own note dates the
# therapy to a fortnight earlier while its summary starts the regimen afresh.
IT_SAYS_IT_IS_ALREADY_RUNNING = re.compile(
    r"started anti[\u2011-]?TB therapy[^.;\n]{0,30}ago|in the intensive phase of treatment|"
    r"currently on (?:a )?(?:therapy|retreatment)|already on (?:the )?(?:anti[\u2011-]?TB|treatment)|"
    r"has been on the (?:four[\u2011-]?drug|standard) regimen", re.I)

# The authored summary that starts a course, and the one that continues it.
AS_THE_SUMMARY_STARTS_A_COURSE = (
    "Diagnosed with Bacteriologically confirmed drug-susceptible pulmonary tuberculosis; start "
    "6-month regimen (2 months RHZE, 4 months RH) under DOT, pyridoxine, HIV test, household "
    "contact screening and nutritional support.")
AS_THE_SUMMARY_SHOULD_READ = (
    "Continuing the 6-month regimen (2 months RHZE, 4 months RH) for bacteriologically confirmed "
    "drug-susceptible pulmonary tuberculosis under directly observed therapy, with pyridoxine and "
    "nutritional support.")
# How the same summaries open, which dates the illness to this visit rather than to the one that
# found it.
AS_THE_SUMMARY_OPENS = re.compile(
    r"^(\w+) (?:was seen in clinic with|presents with|comes in reporting|is seen today for|"
    r"presented with) productive cough, evening fevers, drenching night sweats and weight loss "
    r"for [\w\s-]+\.")
AS_THE_OPENING_SHOULD_READ = r"\1 attended a review on treatment for pulmonary tuberculosis."
# A clause that counts the visit as a fresh episode of the illness.
IT_COUNTS_A_SECOND_EPISODE = "This was the second such episode recorded, with "
AS_THE_READINGS_ARE_GIVEN = "Recorded at this review: "

# Sentences inside a note that start a course the patient is already on, as
# (record, visit, note field, written, instead).
A_NOTE_THAT_STARTS_A_RUNNING_COURSE: Tuple[Tuple[str, int, str, str, str], ...] = (
    ("EV000015", 15, "subjective",
     "Beatrice presents with a six\u2011week history of a productive cough, evening fevers, drenching night sweats and unintended weight loss. She reports no prior anti\u2011TB medication.",
     "Beatrice attends a review on treatment. The productive cough, evening fevers, drenching night sweats and weight loss she first came in with have eased, and she has taken the four\u2011drug regimen daily under directly observed therapy since."),
    ("EV000015", 15, "plan",
     "2. Commence standard 6\u2011month anti\u2011TB regimen: intensive",
     "2. Continue the standard 6\u2011month anti\u2011TB regimen: intensive"),
    ("EV000090", 10, "subjective",
     "He has never received anti\u2011tuberculous medication and was told the GeneXpert result showed Mycobacterium tuberculosis without rifampicin resistance.",
     "He has been taking the four\u2011drug regimen under directly observed therapy since the course was started, and was told the GeneXpert result showed Mycobacterium tuberculosis without rifampicin resistance."),
    ("EV000090", 10, "plan",
     "1. Start fixed\u2011dose combination rifampicin",
     "1. Continue fixed\u2011dose combination rifampicin"),
    ("EV000090", 10, "plan",
     "3. Enrol patient on directly observed therapy (DOT) \u2013 2\u2011month intensive phase followed by 4\u2011month continuation phase with rifampicin/isoniazid.",
     "3. Keep the patient on directly observed therapy (DOT) through the intensive phase and the 4\u2011month continuation phase with rifampicin/isoniazid."),
    ("EV000090", 11, "subjective",
     "He denies any prior anti\u2011TB medication and is unaware of any drug resistance.",
     "He has been on the four\u2011drug regimen under directly observed therapy and is unaware of any drug resistance."),
    ("EV000153", 3, "subjective",
     "She denies prior tuberculosis treatment, visual disturbances, rash or vomiting.",
     "This is her second episode, two years after her first course; she denies visual disturbances, rash or vomiting."),
    ("EV000153", 3, "plan",
     "1. Initiate fixed\u2011dose combination rifampicin",
     "1. Begin the retreatment regimen agreed at today's earlier consultation: fixed\u2011dose combination rifampicin"),
    ("EV000153", 6, "subjective",
     "She denies haemoptysis, chest pain, recent travel, or any previous treatment for tuberculosis.",
     "She denies haemoptysis, chest pain or recent travel; she has completed treatment for tuberculosis twice before."),
    ("EV000177", 7, "subjective",
     "presents with a two\u2011month history of a productive cough that worsens in the evenings, accompanied by low\u2011grade fever, drenching night sweats and a gradual loss of weight. He reports that he has never received treatment for tuberculosis before and expresses concern about the cost of care.",
     "attends a review on treatment. The productive cough that worsened in the evenings, the low\u2011grade fever, the drenching night sweats and the weight loss have all eased since the regimen was started, and he expresses concern about the cost of care."),
    ("EV000177", 7, "plan",
     "The patient was started on the standard six\u2011month anti\u2011tubercular regimen, beginning with a two\u2011month intensive phase of rifampicin, isoniazid, pyrazinamide and ethambutol 600\u202fmg taken orally once daily, followed by the continuation phase as per national protocol.",
     "The patient remains on the standard six\u2011month anti\u2011tubercular regimen: the two\u2011month intensive phase of rifampicin, isoniazid, pyrazinamide and ethambutol 600\u202fmg orally once daily is complete, and the continuation phase follows as per national protocol."),
    ("EV000177", 9, "subjective",
     "He reports a six\u2011week history of a productive cough that is worse in the evenings, accompanied by night\u2011time fever spikes, drenching sweats and a noticeable loss of weight. He denies any previous TB treatment and is unaware of drug resistance. He expresses concern about the cost of the medication and asks whether the same regimen as before can be provided at an affordable price.",
     "He reports that the productive cough, the night\u2011time fever spikes, the drenching sweats and the weight loss have all eased since the regimen was started. He is unaware of any drug resistance. He expresses concern about the cost of the medication and asks whether the same regimen can be continued at an affordable price."),
    ("EV000177", 9, "plan",
     "   a. Rifampicin/isoniazid/pyrazinamide/ethambutol 600\u202fmg oral once daily for 2\u202fmonths (intensive phase).",
     "   a. Continue rifampicin/isoniazid/pyrazinamide/ethambutol 600\u202fmg oral once daily to the end of the 2\u202fmonth intensive phase."),
    ("EV000164", 18, "assessment",
     "despite adherence to directly observed therapy",
     "two years after a course completed under directly observed therapy"),
    ("EV000164", 18, "plan",
     "1. Continue the current anti\u2011TB regimen of rifampicin, isoniazid, pyrazinamide and ethambutol at 600\u202fmg once daily for the remaining intensive phase,",
     "1. Start a retreatment regimen of rifampicin, isoniazid, pyrazinamide and ethambutol at 600\u202fmg once daily for a two\u2011month intensive phase,"),
    ("EV000215", 19, "subjective",
     "Zanele Mokoena, a 64\u2011year\u2011old retired teacher, presents for evaluation after a new diagnosis of pulmonary tuberculosis.",
     "Zanele Mokoena, a 64\u2011year\u2011old retired teacher, presents for review two weeks into the retreatment regimen for a relapse of pulmonary tuberculosis."),
)


def the_note_of(encounter: Dict[str, Any]) -> Dict[str, Any]:
    """The note's own fields, which sit one level inside `note`."""
    return (encounter.get("note") or {}).get("note") or {}


def the_courses_of(encounters: List[Dict[str, Any]]) -> List[List[int]]:
    """One patient's visits for tuberculosis, grouped into courses by their own spacing.

    Args:
        encounters: The patient's whole record.

    Returns:
        A list of courses, each a list of event indices in the order they happened.
    """
    visits = sorted(
        ((encounter["metadata"]["event_index"],
          days_ago(encounter["metadata"].get("date_offset") or ""))
         for encounter in encounters
         if IT_IS_TUBERCULOSIS.search(str(encounter["metadata"].get("linked_condition") or ""))),
        key=lambda visit: -(visit[1] or 0.0))
    courses: List[List[int]] = []
    last: float = 0.0
    for index, day in visits:
        if day is None:
            continue
        if not courses or last - day > A_COURSE_RUNS_FOR_DAYS:
            courses.append([index])
        else:
            courses[-1].append(index)
        last = day
    return courses


def the_visits_inside_a_running_course(encounters: List[Dict[str, Any]]) -> List[int]:
    """Every tuberculosis visit that is not the one its own course began at.

    Args:
        encounters: The patient's whole record.

    Returns:
        Event indices, from the spacing of the visits and from any note that says the treatment
        is already under way.
    """
    inside = {index for course in the_courses_of(encounters) for index in course[1:]}
    for encounter in encounters:
        if not IT_IS_TUBERCULOSIS.search(str(encounter["metadata"].get("linked_condition") or "")):
            continue
        written = " ".join(value for value in the_note_of(encounter).values()
                           if isinstance(value, str))
        if IT_SAYS_IT_IS_ALREADY_RUNNING.search(written):
            inside.add(encounter["metadata"]["event_index"])
    return sorted(inside)


def the_summary_continued(summary: str) -> str:
    """One timeline summary rewritten as a review rather than a first diagnosis.

    Args:
        summary: The entry's `encounter_summary`.

    Returns:
        The summary, rewritten where it started a course.
    """
    rewritten = AS_THE_SUMMARY_OPENS.sub(AS_THE_OPENING_SHOULD_READ, summary)
    rewritten = rewritten.replace(AS_THE_SUMMARY_STARTS_A_COURSE, AS_THE_SUMMARY_SHOULD_READ)
    return rewritten.replace(IT_COUNTS_A_SECOND_EPISODE, AS_THE_READINGS_ARE_GIVEN)


def the_reviews_settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]],
                        tally: Counter) -> int:
    """Make every visit inside a running course read as a review of it.

    Args:
        patient: The patient, whose timeline is corrected in place.
        encounters: Their whole record, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many entries and visits changed.
    """
    inside = set(the_visits_inside_a_running_course(encounters))
    if not inside:
        return 0
    changed = 0
    for entry in patient.get("expected_event_timeline") or ():
        if entry.get("event_index") not in inside:
            continue
        summary = str(entry.get("encounter_summary") or "")
        if AS_THE_SUMMARY_STARTS_A_COURSE not in summary:
            continue
        entry["encounter_summary"] = the_summary_continued(summary)
        entry["acuity"] = AcuityLevel.CHRONIC_STABLE.value
        tally["a summary starting a course the patient is already on"] += 1
        changed += 1
    for encounter in encounters:
        if encounter["metadata"].get("event_index") not in inside:
            continue
        if encounter["metadata"].get("acuity") == AcuityLevel.ACUTE_NEW.value:
            encounter["metadata"]["acuity"] = AcuityLevel.CHRONIC_STABLE.value
            tally["a review on treatment filed as a new presentation"] += 1
            changed += 1
    return changed


def the_notes_corrected(emr: Dict[str, Any], counted: Counter) -> int:
    """Rewrite each sentence that starts a course the patient is already on.

    Args:
        emr: The eval cohort's EMR, corrected in place.
        counted: Counter of what was corrected, updated in place.

    Returns:
        How many passages changed.
    """
    changed = 0
    for mrn, event_index, field, written, instead in A_NOTE_THAT_STARTS_A_RUNNING_COURSE:
        for encounter in emr.get(mrn) or ():
            if encounter["metadata"].get("event_index") != event_index:
                continue
            note = the_note_of(encounter)
            held = note.get(field)
            if not isinstance(held, str) or written not in held:
                continue
            note[field] = held.replace(written, instead)
            counted["a note starting a course the patient is already on"] += 1
            changed += 1
    return changed


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    patient_path, emr_path = DATA_DIR / patient_file, DATA_DIR / emr_file
    patients = json.loads(patient_path.read_text(encoding="utf-8"))
    emr = json.loads(emr_path.read_text(encoding="utf-8"))
    tally: Counter = Counter()
    changed = sum(the_reviews_settled(patient, emr.get(patient["mrn_no"]) or [], tally)
                  for patient in patients)
    changed += the_notes_corrected(emr, tally)
    if changed and not dry_run:
        write(emr_path, emr)
        write(patient_path, patients)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, args.dry_run)
        print(f"{cohort}: {sum(tally.values())} corrections")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
