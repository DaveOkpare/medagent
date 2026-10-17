"""
Makes one record's kidney figures say what its own stage labels, and its own emergency notes, say.

PT000173 is a 91-year-old woman whose record carries chronic kidney disease for seven years. The
stage labels on her visits move the way a kidney does: discovered as stage 3 at the routine screen
of 84 months ago, stage 3b at 66 months, stage 4 from 42 months, stage 5 after the acute injury of
two years ago. The figures beside them do not move at all. Every visit from the screen to the injury
reports a serum creatinine of 3.5 mg/dL and a filtration rate of 12 -- which is stage 5 on each of
them, so the same two numbers were read as stage 3, then 3b, then 4, and one note states outright
that "eGFR 12 mL/min/1.73 m2 (reference >=60, consistent with stage 4 CKD)".

Her own emergency notes say which of the two is the intruder. The admission of two years ago
records "baseline creatinine ~2.0 mg/dL" three separate times, and a baseline of 2.0 is a filtration
rate near 22 at her age, which is stage 4 -- exactly the stage her label carried on the visit
before. The labels are the record; the flat 3.5 was applied over the top of them.

So the figures follow the labels down: a creatinine of 1.05 at the screen, rising through 1.45,
1.8 and 2.1 over the seven years to the stage 4 the admission found. From the admission onwards the
figures already progress properly (4.0, 4.2, 4.4) and are left alone, with one consequence
followed through: a kidney that is at 22 before an acute injury and at 10 after it has not
recovered, so the three summaries saying her function came "back near baseline" say instead that
the admission stepped her down into stage 5, which is where every label after it already sits.

Three smaller things the figures were hiding are settled with them: the stage 4 written as a
"moderate reduction in GFR" when stage 4 is a severe one, four lab panels still requisitioned for
the stage she was at years ago, and the ICD codes, which used N18.3 for stage 3a, stage 4 and
stage 5 alike.

Usage:
    python src/sampling/let_the_kidney_stage_and_its_figures_agree.py [--dry-run]
"""

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_record_name_the_patient_it_belongs_to import every_string_about_the_patient

DATA_DIR = ROOT / "data"
EMR_FILE = "emr.json"
PATIENTS_FILE = "patients.json"
SEED_FILE = "session_seeds.json"
WHOSE_RECORD = "PT000173"

# A narrow no-break space and a non-breaking hyphen run through these notes.
_GAP = r"[\s  ]*"


@dataclass(frozen=True)
class AVisitsKidney:
    """What one visit should report, and what it reports now.

    The stage is held as the digit and suffix alone, so a pattern can keep whichever spacing and
    capitalisation the note around it already uses.
    """

    stage_was: str
    stage_now: str
    creatinine_was: Optional[str]
    creatinine_now: Optional[str]
    rate_was: Optional[str]
    rate_now: Optional[str]
    code_was: Optional[str] = None
    code_now: Optional[str] = None


# The course her labels describe, keyed by event index. A kidney found at stage 3a and progressing
# to stage 4 over seven years, then stepped down into stage 5 by the injury at 24 months.
THE_COURSE: Dict[int, AVisitsKidney] = {
    4: AVisitsKidney("3", "3a", "3.5", "1.05", "12", "52", "N18.3", "N18.31"),
    5: AVisitsKidney("3", "3a", "3.5", "1.15", "12", "47", "N18.3", "N18.31"),
    6: AVisitsKidney("3b", "3b", "3.5", "1.45", "12", "35", "N18.9", "N18.32"),
    7: AVisitsKidney("4", "3b", "3.5", "1.6", "12", "31"),
    8: AVisitsKidney("4", "4", "3.5", "1.8", "12", "27"),
    9: AVisitsKidney("4", "4", "3.5", "1.9", "12", "25", "N18.3", "N18.4"),
    10: AVisitsKidney("4", "4", "3.5", "2.1", "12", "22", "N18.3", "N18.4"),
    # The injury, and everything after it, already progresses; only the codes and one acute
    # figure that sat at the new baseline instead of above it are corrected.
    13: AVisitsKidney("5", "5", None, None, None, None, "N18.3", "N18.5"),
    14: AVisitsKidney("5", "5", "4.2", "5.0", "10", "8", "N19", "N17.9"),
    19: AVisitsKidney("5", "5", None, None, None, None, "N18.3", "N18.5"),
    28: AVisitsKidney("5", "5", None, None, None, None, "N18.3", "N18.5"),
    30: AVisitsKidney("5", "5", "4.2", "4.5", None, None, "N18.3", "N18.5"),
}
# The three visits whose panels report in micromoles, where 4.4 mg/dL is 389 and not 379.
AS_THE_SAME_CREATININE_IN_MICROMOLES = (18, 23, 27)
A_STALE_MICROMOLE = "379"
THE_SAME_IN_MICROMOLES = "389"

# Lines the flat figures were hiding, which the stage substitutions cannot reach, by event index.
AS_THE_VISIT_SHOULD_READ: Dict[int, Tuple[Tuple[str, str], ...]] = {
    7: ((rf"serum creatinine unchanged and eGFR remains ≈",
         "serum creatinine has risen a little and eGFR is now "),),
    9: ((r"given CKD stage 3b and antihypertensive therapy",
         "given CKD stage 4 and antihypertensive therapy"),),
    10: ((r"stage 4 \(moderate reduction in GFR\)", "stage 4 (severe reduction in GFR)"),),
    13: ((r"Her CKD remains stable with serum creatinine",
          "Her filtration has not come back to the stage 4 it held before the admission, and her "
          "kidney disease is now staged 5, with serum creatinine"),),
    14: ((r"\(baseline 2\.0\)", "(baseline 4.2)"),),
    17: ((rf"stage 5[‐-―-]4 \(baseline creatinine 2\.0{_GAP}mg/dL, now 2\.2{_GAP}mg/dL\)",
          "stage 5 (baseline creatinine 4.2 mg/dL, unchanged today)"),),
    18: ((r"renal function in the context of stage 3 CKD",
          "renal function in the context of stage 5 CKD"),),
    26: ((r"stage 5 \(N18\.4\)", "stage 5 (N18.5)"),),
    28: ((r"Routine monitoring of renal function in stage 3 CKD",
          "Routine monitoring of renal function in stage 5 CKD"),),
    29: ((rf"baseline creatinine ~2\.0{_GAP}mg/dL", "baseline creatinine ~4.4 mg/dL"),),
    30: ((r"Monitoring chronic kidney disease stage 3b",
          "Monitoring chronic kidney disease stage 5"),),
}

# A kidney at 22 before an injury and at 10 after it did not come back to baseline, whichever of
# the three summaries of that admission and its follow-up says so.
AS_THE_ADMISSION_ACTUALLY_ENDED = (
    ("She improved over several days and was discharged with her renal function back near "
     "baseline.",
     "She improved over several days, but her filtration did not come back to where it had been, "
     "and she was discharged with her kidney disease staged 5."),
    ("Post-discharge follow-up confirmed her kidney function had recovered well after the acute "
     "illness.",
     "Post-discharge follow-up confirmed her kidney function had settled, though at a lower level "
     "than before the illness, which now stages her kidney disease at 5."),
    ("Her family was relieved at her successful recovery given her advanced age.",
     "Her family was relieved she had come through it at all, given her advanced age."),
)


def the_readings_for(visit: AVisitsKidney) -> Tuple[Tuple[str, str], ...]:
    """The substitutions one visit's figures and stage label need.

    Args:
        visit: What that visit should report, and what it reports now.

    Returns:
        Ordered pattern and replacement pairs, the figures before the stage label so that a
        rewritten label cannot swallow the figure beside it.
    """
    readings: List[Tuple[str, str]] = []
    if visit.creatinine_was and visit.creatinine_now:
        readings.append((rf"(?<![\d.]){re.escape(visit.creatinine_was)}{_GAP}mg/dL",
                         f"{visit.creatinine_now} mg/dL"))
    if visit.rate_was and visit.rate_now:
        readings.append((rf"(?<![\d.]){re.escape(visit.rate_was)}{_GAP}mL/min",
                         f"{visit.rate_now} mL/min"))
    if visit.stage_was != visit.stage_now:
        readings.append((rf"([Ss]tage{_GAP}){re.escape(visit.stage_was)}(?![\dab])",
                         rf"\g<1>{visit.stage_now}"))
    return tuple(readings)


def the_figures_settled(encounter: Dict[str, Any], visit: Optional[AVisitsKidney]) -> int:
    """Put one visit's figures and stage label to the course the record describes, in place.

    Args:
        encounter: The visit, corrected in place.
        visit: What it should report, or `None` for a visit whose figures already progress and
            which only carries a line the flat ones left behind.

    Returns:
        How many pieces of prose changed.
    """
    readings = (the_readings_for(visit) if visit else ()) + AS_THE_VISIT_SHOULD_READ.get(
        encounter["metadata"]["event_index"], ())
    if not readings:
        return 0
    changed = 0
    for container, key, written in list(every_string_about_the_patient(encounter)):
        corrected = written
        for pattern, instead in readings:
            corrected = re.sub(pattern, instead, corrected)
        if corrected != written:
            container[key] = corrected
            changed += 1
    return changed


def the_code_settled(encounter: Dict[str, Any], visit: AVisitsKidney) -> int:
    """Put one visit's kidney diagnosis on the code its stage has, in place.

    Args:
        encounter: The visit, corrected in place.
        visit: What it should report.

    Returns:
        How many codes changed.
    """
    if not visit.code_was or not visit.code_now:
        return 0
    changed = 0
    for diagnosis in encounter["metadata"].get("diagnoses") or []:
        if (diagnosis.get("icd10_code") == visit.code_was
                and re.search(r"kidney|renal", str(diagnosis.get("name")), re.I)):
            diagnosis["icd10_code"] = visit.code_now
            changed += 1
    return changed


def the_micromoles_settled(encounter: Dict[str, Any]) -> int:
    """Put a panel reporting in micromoles onto the same creatinine the others report, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many pieces of prose changed.
    """
    stale = rf"(?<![\d.]){A_STALE_MICROMOLE}({_GAP}[µu]mol/L)"
    changed = 0
    for container, key, written in list(every_string_about_the_patient(encounter)):
        corrected = re.sub(stale, rf"{THE_SAME_IN_MICROMOLES}\1", written)
        if corrected != written:
            container[key] = corrected
            changed += 1
    return changed


def the_admission_settled(summaries: Iterable[Dict[str, Any]], record: Dict[str, Any]) -> int:
    """Say that the admission left her kidney lower than it found it, in place.

    Args:
        summaries: Her planned timeline, corrected in place.
        record: Her conversations, which quote the summaries.

    Returns:
        How many summaries changed.
    """
    changed = 0
    for entry in summaries:
        was = str(entry.get("encounter_summary") or "")
        corrected = was
        for said, instead in AS_THE_ADMISSION_ACTUALLY_ENDED:
            corrected = corrected.replace(said, instead)
        if corrected != was:
            entry["encounter_summary"] = corrected
            changed += 1
    if changed:
        for container, key, written in list(every_string_about_the_patient(record)):
            corrected = written
            for said, instead in AS_THE_ADMISSION_ACTUALLY_ENDED:
                corrected = corrected.replace(said, instead)
            if corrected != written:
                container[key] = corrected
    return changed


def the_course_settled(encounters: List[Dict[str, Any]], patient: Dict[str, Any],
                       record: Dict[str, Any]) -> Dict[str, int]:
    """Hold one record's kidney to the single course its own labels describe, in place.

    Args:
        encounters: Her visits, corrected in place.
        patient: Her patient entry, whose timeline is corrected in place.
        record: Her conversations, which quote the timeline.

    Returns:
        A tally of what changed, by what it was.
    """
    counted = {"a figure that now matches the stage beside it": 0,
               "a kidney diagnosis now on the code its stage has": 0,
               "a creatinine in micromoles brought onto the same figure": 0}
    for encounter in encounters:
        index = encounter["metadata"]["event_index"]
        visit = THE_COURSE.get(index)
        counted["a figure that now matches the stage beside it"] += the_figures_settled(
            encounter, visit)
        if visit:
            counted["a kidney diagnosis now on the code its stage has"] += the_code_settled(
                encounter, visit)
        if index in AS_THE_SAME_CREATININE_IN_MICROMOLES:
            counted["a creatinine in micromoles brought onto the same figure"] += (
                the_micromoles_settled(encounter))
    settled = the_admission_settled(patient.get("expected_event_timeline") or [], record)
    if settled:
        counted["a summary that no longer claims a recovery that did not happen"] = settled
    return {name: how_many for name, how_many in counted.items() if how_many}


def _cohort(dry_run: bool) -> Dict[str, int]:
    """Let the one record whose kidney figures contradict its stages agree with itself."""
    emr = json.loads((DATA_DIR / EMR_FILE).read_text(encoding="utf-8"))
    patients = json.loads((DATA_DIR / PATIENTS_FILE).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / SEED_FILE).read_text(encoding="utf-8"))
    patient = next(entry for entry in patients if entry["mrn_no"] == WHOSE_RECORD)
    counted = the_course_settled(emr.get(WHOSE_RECORD) or [], patient,
                                 seeds.get(WHOSE_RECORD) or {})
    if counted and not dry_run:
        for path, held in ((EMR_FILE, emr), (PATIENTS_FILE, patients), (SEED_FILE, seeds)):
            write(DATA_DIR / path, held)
    return counted


def main() -> None:
    """Let the kidney stage and the figures beside it agree."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({"train": _cohort(arguments.dry_run)}, indent=1))


if __name__ == "__main__":
    main()
