"""Let an imaging report describe the stage the record beside it is treating.

A staging study is the one place a cancer's extent is measured, so a report that denies the spread
its own visit is registered for leaves the record with two answers and no way to choose. The
corpus holds fourteen cervical studies whose impression reads "Early-stage cervical carcinoma".
Twelve sit beside a diagnosis of "Squamous cell carcinoma of the cervix" graded Mild or Moderate,
which is the same claim twice and correct. Two do not:

    PT000489 visit 1     Registered "Locally advanced cervical cancer" (C53.9), graded Severe. The
                         discharge narrative examines "a 5 cm cervical tumour extending to the left
                         parametrium" and the MRI filed beside it reports "1.86 cm cervical mass
                         without parametrial invasion or hydronephrosis".
    PT000489 visit 7     The same registered diagnosis fourteen months later, readmitting her with
                         "a bulky 5 cm cervical lesion extending to the left parametrium". Its
                         narrative restates the study as 2.1 cm and the study itself still says
                         1.86 cm, so three figures disagree inside one note.

The sentence is a template: twelve studies across eight patients report "{size} cm cervical mass
without parametrial invasion or hydronephrosis" under the impression "Early-stage cervical
carcinoma", and every one of the other seven patients is coded "Squamous cell carcinoma of the
cervix". PT000489 is the only record coded locally advanced, and it was handed the same sentence.

The diagnosis block is the side that holds. It is the registered condition in both visits, it is
graded Severe in both, both examinations find the parametrium involved, and the care the record
gives follows from it: visit 1 refers her for "radical hysterectomy or chemoradiation", and
`let_a_reported_operation_follow_the_visit_that_arranged_it` records that visit 7 is the readmission
which refutes the hysterectomy, because locally advanced disease takes the chemoradiation. A 1.86 cm
mass with a clear parametrium would have had the operation.

Parametrial involvement without hydronephrosis or nodal disease is FIGO stage IIB, which is the
stage "locally advanced" names, so each report is written to the extent its own examination found
and the impression says which stage that is. The examination sentences are not touched: they are
what the record measures the tumour by.

Usage:
    python src/sampling/let_the_imaging_report_the_stage_the_record_treats.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}


class AStudySettled(NamedTuple):
    """One imaging report, as it was filed and as the stage its record treats reads."""

    mrn: str
    at: int
    was_described: str
    described: str
    was_impressed: str
    impressed: str


class ARestatementSettled(NamedTuple):
    """A narrative sentence quoting the study filed beside it."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


A_PARAMETRIUM_THE_RECORD_FOUND = (
    "5.0 cm cervical mass with left parametrial invasion and no hydronephrosis")
THE_STAGE_IT_NAMES = "Locally advanced cervical carcinoma (FIGO stage IIB)"
AS_FILED = "1.86 cm cervical mass without parametrial invasion or hydronephrosis"

A_STUDY_SETTLED: Tuple[AStudySettled, ...] = (
    AStudySettled("PT000489", 1, AS_FILED, A_PARAMETRIUM_THE_RECORD_FOUND,
                  "Early-stage cervical carcinoma", THE_STAGE_IT_NAMES),
    # Visit 7's impression spells its hyphen with U+2011, as the rest of that note does.
    AStudySettled("PT000489", 7, AS_FILED, A_PARAMETRIUM_THE_RECORD_FOUND,
                  "Early‑stage cervical carcinoma", THE_STAGE_IT_NAMES),
)

A_RESTATEMENT_SETTLED: Tuple[ARestatementSettled, ...] = (
    ARestatementSettled("PT000489", 7, "hospital_course_narrative",
                        "MRI pelvis demonstrated a 2.1 cm cervical mass without parametrial "
                        "invasion or hydronephrosis.",
                        "MRI pelvis demonstrated a 5.0 cm cervical mass with left parametrial "
                        "invasion and no hydronephrosis."),
)


def the_cohort_of(mrn: str) -> str:
    """Which chart a record is written in, which its own prefix says."""
    return "eval" if mrn.startswith("EV") else "train"


def the_visit_at(events: List[Dict[str, Any]], at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_study_settled(event: Dict[str, Any], row: AStudySettled) -> bool:
    """Write one imaging report to the extent its own record found, in place.

    Args:
        event: The visit whose imaging block is rewritten in place.
        row: The report as filed and as the record's stage reads.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If no study of the visit reports the words it was measured on.
    """
    for study in event.get("imaging_results") or ():
        if study.get("description") == row.described:
            return False
        if study.get("description") == row.was_described:
            study["description"] = row.described
            study["clinical_impression"] = row.impressed
            return True
    msg = f"No study of {row.mrn} visit {row.at} describes {row.was_described!r}"
    raise ValueError(msg)


def the_restatement_settled(event: Dict[str, Any], row: ARestatementSettled) -> bool:
    """Write one narrative sentence to the study it quotes, in place.

    Args:
        event: The visit whose note is rewritten in place.
        row: The sentence as written and as the study beside it reads.

    Returns:
        Whether it was written, which is `False` once it already reads the new way.

    Raises:
        ValueError: If the note does not hold the old sentence exactly once.
    """
    note = (event.get("note") or {}).get("note") or {}
    written = note.get(row.field) or ""
    if row.was not in written and row.instead in written:
        return False
    if written.count(row.was) != 1:
        msg = (f"{row.mrn} visit {row.at} {row.field} says {row.was!r} "
               f"{written.count(row.was)} times, not once")
        raise ValueError(msg)
    note[row.field] = written.replace(row.was, row.instead)
    return True


def _visit_for(chart: Dict[str, Any], mrn: str, at: int) -> Dict[str, Any]:
    """The visit a row names, which the chart must still hold.

    Raises:
        ValueError: If the chart no longer holds that visit.
    """
    event = the_visit_at(chart.get(mrn) or [], at)
    if event is None:
        msg = f"No visit {at} of {mrn}"
        raise ValueError(msg)
    return event


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's staging studies report the stage their records treat."""
    chart_path = DATA_DIR / CHART_FILES[cohort]
    chart = json.loads(chart_path.read_text(encoding="utf-8"))
    studies = sum(the_study_settled(_visit_for(chart, row.mrn, row.at), row)
                  for row in A_STUDY_SETTLED if the_cohort_of(row.mrn) == cohort)
    sentences = sum(the_restatement_settled(_visit_for(chart, row.mrn, row.at), row)
                    for row in A_RESTATEMENT_SETTLED if the_cohort_of(row.mrn) == cohort)
    if (studies or sentences) and not dry_run:
        write(chart_path, chart)
    counted = {"a study denying the registered stage": studies,
               "a narrative quoting the study": sentences}
    return {name: count for name, count in counted.items() if count}


def main() -> None:
    """Let every imaging report describe the stage the record beside it treats."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
