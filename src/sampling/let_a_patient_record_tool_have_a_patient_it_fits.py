"""Let a tool that computes from the patient's own measurements be required only of a patient it fits.

`calculate_growth_percentile` plots a child's growth and `calculate_bmi` computes the body mass index of the
patient in the record. Two kinds of educational question require one without the patient being the subject.

- A growth-monitoring or failure-to-thrive question from an adult who consults for themselves (PT000018 at
  43, PT000373 at 38, EV000101 at 28, EV000130 at 57): a growth percentile is not defined for an adult, and the
  question is about somebody else's child.
- A growth-monitoring question (PT000460, 17) and an obesity question (PT000306, 15) from a minor who
  consults for themselves and asks "for somebody else in the household" or "out of general curiosity": an
  educational question is waived from the fit checks, so what is asked about is not the asker's own body, and
  the tool would measure the asker for it.

An adult asking an educational question about obesity keeps `calculate_bmi` (their own measurements are
what the answer turns on, and 31 such segments do), as does a parent's question about their own child's
growth. The pass takes the tool off these six segments and rebuilds the session's tool list. The brief's tools
clause follows from `let_the_brief_say_what_the_segment_holds`, and the held-out cohort's difficulty from
`let_every_graded_session_be_scored_on_todays_corpus`; run them after this one.

Usage:
    python src/sampling/let_a_patient_record_tool_have_a_patient_it_fits.py [--dry-run]
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from data.corpus_files import read, write
from sampling.let_a_segment_describe_a_conversation_the_record_allows import the_tool_list_rebuilt
from sampling.let_somebody_present_who_can_speak import THE_PATIENT_HOLDS_IT
from schema.tools import AbstractTask

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("session_seeds.json", "patients.json"),
                "eval": ("session_seeds_eval.json", "patient_eval.json")}
GROWTH = AbstractTask.CALCULATE_GROWTH_PERCENTILE.value
BMI = AbstractTask.CALCULATE_BMI.value
A_QUESTION = "Educational Inquiry"
AN_ADULT_IS_FROM = 18.0


def tools_the_patient_does_not_fit(segment: Dict[str, Any], patient: Dict[str, Any]) -> tuple:
    """The measuring tools a segment requires of a patient they do not fit.

    Args:
        segment: The segment.
        patient: The patient.

    Returns:
        The tools to take off: the growth percentile of an adult who asks for themselves, and either
        measuring tool of a minor who asks an educational question for themselves.
    """
    if patient.get("consultation_type") != THE_PATIENT_HOLDS_IT:
        return ()
    adult = float(patient["age"]) >= AN_ADULT_IS_FROM
    asks_a_question = str(segment["discussion_type"]).startswith(A_QUESTION)
    if adult:
        return (GROWTH,) if asks_a_question else ()
    return (GROWTH, BMI) if asks_a_question else ()


def record_settled(patient: Dict[str, Any], record: Dict[str, Any]) -> Dict[str, int]:
    """Take the measuring tools a patient does not fit off one record's segments, in place.

    Args:
        patient: The patient.
        record: The patient's conversations, corrected in place.

    Returns:
        The count of tools removed and of session tool lists rebuilt.
    """
    done = {"measuring tools taken off a patient they do not fit": 0, "session tool lists rebuilt": 0}
    for sitting in record.get("sessions") or []:
        touched = False
        for segment in sitting.get("segments") or []:
            for tool in tools_the_patient_does_not_fit(segment, patient):
                if tool in segment["mandatory_tools"]:
                    segment["mandatory_tools"] = [one for one in segment["mandatory_tools"] if one != tool]
                    done["measuring tools taken off a patient they do not fit"] += 1
                    touched = True
        if touched and the_tool_list_rebuilt(record, sitting):
            done["session tool lists rebuilt"] += 1
    return done


def settle_cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle the measuring tools of one cohort.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        What changed, empty where nothing did.
    """
    seeds_file, patients_file = COHORT_FILES[cohort]
    seeds = read(DATA_DIR / seeds_file)
    people = {one["mrn_no"]: one for one in read(DATA_DIR / patients_file)}
    totals: Dict[str, int] = {}
    for mrn, record in seeds.items():
        for name, count in record_settled(people[mrn], record).items():
            totals[name] = totals.get(name, 0) + count
    if not any(totals.values()):
        return {}
    if not dry_run:
        write(DATA_DIR / seeds_file, seeds)
    return totals


def main() -> None:
    """Let every measuring tool a segment requires fit its patient."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: settle_cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
