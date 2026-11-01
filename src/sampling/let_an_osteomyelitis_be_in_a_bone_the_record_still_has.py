"""Let an osteomyelitis be in a bone the record still has, and let the amputation follow its cause.

PT000440 is a twenty-one-year-old whose problem list records a "Below-knee amputation after chronic
osteomyelitis", and whose chart tells that story out of order.

Visit 4, thirteen months ago, is the osteomyelitis: a draining sinus over the anterior tibia with a
radiographic sequestrum and involucrum. Visit 5, eleven months ago, is the first prosthetic review,
and it opens "Zara reports a prosthetic review 6 months after a below-knee amputation" -- which puts
the amputation seventeen months ago, four months *before* the disease the problem list says caused
it. Nothing in the record holds an amputation visit, so the only dates that can place it are visits
4 and 5, and between them is two months, not six.

Visit 8, three hundred and one days ago, is the osteomyelitis again, and this time it is in a bone
she no longer has. Four days after visit 7 reviews her "well-healed below-knee amputation site", visit
8 reports "a draining sinus ... over the anterior tibia", a tibial radiograph showing "a sequestrum
and involucrum in the mid-tibia", and an assessment of "chronic osteomyelitis of the tibia" -- a
mid-tibial lesion in a leg amputated below the knee. Its planned summary attributes it to "an old
open fracture", which is the same sentence visit 4 carries and which the limb record contradicts:
`let_the_record_say_what_took_the_limb` has this patient's leg taken by chronic osteomyelitis.

The visit is not deleted. Osteomyelitis of the residual tibia is a known complication of a
below-knee amputation, it is what a draining sinus over a stump with a sequestrum actually is, and
every other finding at visit 8 already fits it -- the full knee range, the independent gait, the
two-month history. So the site follows the body the record has: seven passages, one study and three
highlights move from the tibia to the residual tibia, and the summary dates the recurrence from the
amputation rather than from a fracture the record does not hold.

What this pass leaves alone. Visits 8 and 9 sit three days out of index order, which the corpus does
in three hundred and ninety-three records and which `let_a_planned_visit_be_dated_after_the_one_
before_it` has already read. Visit 4's own prose stays as it is: at thirteen months the leg was
still there, and a sinus over the anterior tibia is exactly what it had.

Usage:
    python src/sampling/let_an_osteomyelitis_be_in_a_bone_the_record_still_has.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_epilepsy_record_be_epilepsy_throughout import the_one_span

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, Tuple[str, str]] = {"main": ("patients.json", "emr.json"),
                                            "eval": ("patient_eval.json", "emr_eval.json")}

THE_RECORD = "PT000440"
THE_OSTEOMYELITIS_BEFORE_THE_AMPUTATION = 4
THE_FIRST_PROSTHETIC_REVIEW = 5
THE_OSTEOMYELITIS_AFTER_THE_AMPUTATION = 8
# Visits 4 and 5 are the only dates that can place an amputation the record holds no visit for.
THE_MONTHS_BETWEEN_THE_DISEASE_AND_THE_REVIEW = 2


class AsThePassageReads(NamedTuple):
    """One passage siting the disease in the bone the amputation removed, or misdating it."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_PASSAGE_READS: Tuple[AsThePassageReads, ...] = (
    AsThePassageReads(
        THE_RECORD, THE_FIRST_PROSTHETIC_REVIEW, "subjective",
        "a prosthetic review 6 months after a below‑knee amputation",
        "a prosthetic review 2 months after a below‑knee amputation"),
    AsThePassageReads(
        THE_RECORD, THE_OSTEOMYELITIS_AFTER_THE_AMPUTATION, "subjective",
        "a draining sinus on the anterior shin that has persisted for about two months",
        "a draining sinus over the front of her residual limb that has persisted for about two "
        "months"),
    AsThePassageReads(
        THE_RECORD, THE_OSTEOMYELITIS_AFTER_THE_AMPUTATION, "objective",
        "A draining sinus is visible over the anterior tibia with surrounding induration and "
        "tender bone",
        "A draining sinus is visible over the anterior aspect of the residual limb with "
        "surrounding induration and tender bone"),
    AsThePassageReads(
        THE_RECORD, THE_OSTEOMYELITIS_AFTER_THE_AMPUTATION, "objective",
        "a sequestrum and involucrum in the mid‑tibia",
        "a sequestrum and involucrum in the residual tibia"),
    AsThePassageReads(
        THE_RECORD, THE_OSTEOMYELITIS_AFTER_THE_AMPUTATION, "assessment",
        "consistent with chronic osteomyelitis of the tibia, moderate in severity",
        "consistent with chronic osteomyelitis of the residual tibia, moderate in severity"),
)


class AsTheStudyReads(NamedTuple):
    """The radiograph reporting a lesion in the part of the bone that was removed."""

    mrn: str
    at: int
    site: str
    was: str
    instead: str


AS_THE_STUDY_READS: Tuple[AsTheStudyReads, ...] = (
    AsTheStudyReads(
        THE_RECORD, THE_OSTEOMYELITIS_AFTER_THE_AMPUTATION, "Tibia",
        "a sequestrum and involucrum in the mid tibia",
        "a sequestrum and involucrum in the residual tibia"),
)


class AsThePlanReads(NamedTuple):
    """One planned summary or highlight reciting the site, or the cause the limb record denies."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


THE_SUMMARY = "encounter_summary"
THE_NOTE_HIGHLIGHTS = "note_highlights"
THE_IMAGING_HIGHLIGHTS = "imaging_highlights"

AS_THE_PLAN_READS: Tuple[AsThePlanReads, ...] = (
    AsThePlanReads(
        THE_RECORD, THE_FIRST_PROSTHETIC_REVIEW, THE_SUMMARY,
        "a prosthetic review 6 months after a below-knee amputation",
        "a prosthetic review 2 months after a below-knee amputation"),
    AsThePlanReads(
        THE_RECORD, THE_OSTEOMYELITIS_AFTER_THE_AMPUTATION, THE_SUMMARY,
        "a discharging sinus over the shin with intermittent pain and fever for 2 months, "
        "following an old open fracture. Draining sinus over the anterior tibia with surrounding "
        "induration",
        "a discharging sinus over her residual limb with intermittent pain and fever for 2 "
        "months, ten months after the below-knee amputation. Draining sinus over the anterior "
        "aspect of the residual limb with surrounding induration"),
    AsThePlanReads(
        THE_RECORD, THE_OSTEOMYELITIS_AFTER_THE_AMPUTATION, THE_NOTE_HIGHLIGHTS,
        "Draining sinus over the anterior tibia with surrounding induration, tender bone, no "
        "joint effusion",
        "Draining sinus over the anterior aspect of the residual limb with surrounding "
        "induration, tender bone, no joint effusion"),
    AsThePlanReads(
        THE_RECORD, THE_OSTEOMYELITIS_AFTER_THE_AMPUTATION, THE_IMAGING_HIGHLIGHTS,
        "Tibia XRAY: Cortical thickening with a sequestrum and involucrum in the mid tibia",
        "Tibia XRAY: Cortical thickening with a sequestrum and involucrum in the residual tibia"),
)


def the_passage_settled(encounters: Sequence[Dict[str, Any]], row: AsThePassageReads) -> int:
    """Rewrite one passage of a note.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The passage as it reads and as it should.

    Returns:
        1 if it moved, 0 if it already reads that way.
    """
    encounter = _the_visit(encounters, row.at)
    body = (encounter.get("note") or {}).get("note") or {} if encounter else {}
    written = body.get(row.field)
    if not isinstance(written, str) or row.instead in written:
        return 0
    start, end = the_one_span(written, row.was, f"{row.mrn} visit {row.at}")
    body[row.field] = written[:start] + row.instead + written[end:]
    return 1


def the_study_settled(encounters: Sequence[Dict[str, Any]], row: AsTheStudyReads) -> int:
    """Report the lesion in the part of the bone the patient still has.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The study, its description as it reads and as it should.

    Returns:
        1 if it moved, 0 if it already reads that way.
    """
    encounter = _the_visit(encounters, row.at)
    for study in (encounter or {}).get("imaging_results") or ():
        if str(study.get("anatomical_site") or "") != row.site:
            continue
        written = str(study.get("description") or "")
        if row.instead in written or row.was not in written:
            return 0
        study["description"] = written.replace(row.was, row.instead)
        return 1
    return 0


def the_plan_settled(patient: Dict[str, Any], row: AsThePlanReads) -> int:
    """Rewrite one planned summary, or one highlight of a planned visit.

    Args:
        patient: The patient, edited in place.
        row: The text as it reads and as it should.

    Returns:
        1 if it moved, 0 if it already reads that way.
    """
    planned = next((one for one in patient.get("expected_event_timeline") or ()
                    if one.get("event_index") == row.at), None)
    if not planned:
        return 0
    if row.field == THE_SUMMARY:
        written = planned.get(THE_SUMMARY)
        if not isinstance(written, str) or row.instead in written or row.was not in written:
            return 0
        planned[THE_SUMMARY] = written.replace(row.was, row.instead)
        return 1
    highlights = (planned.get("key_highlights") or {}).get(row.field)
    if not isinstance(highlights, list) or row.was not in highlights:
        return 0
    highlights[highlights.index(row.was)] = row.instead
    return 1


def _the_visit(encounters: Sequence[Dict[str, Any]], at: int):
    """The encounter at one event index.

    Args:
        encounters: The record's whole chart.
        at: The event index.

    Returns:
        The encounter, or `None` when the record does not hold it.
    """
    return next((one for one in encounters
                 if (one.get("metadata") or {}).get("event_index") == at), None)


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort.

    Args:
        cohort: "main" or "eval".
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    patients_file, emr_file = COHORT_FILES[cohort]
    patients_path, emr_path = DATA_DIR / patients_file, DATA_DIR / emr_file
    patients = json.loads(patients_path.read_text())
    emr = json.loads(emr_path.read_text())
    held = {str(one["mrn_no"]): one for one in patients}
    counted: Dict[str, int] = {}

    def tally(reason: str, how_many: int) -> None:
        counted[reason] = counted.get(reason, 0) + how_many

    for row in AS_THE_PASSAGE_READS:
        if row.mrn in emr:
            tally("a passage siting the disease in a bone that is gone",
                  the_passage_settled(emr[row.mrn], row))
    for row in AS_THE_STUDY_READS:
        if row.mrn in emr:
            tally("a study reporting the part that was removed",
                  the_study_settled(emr[row.mrn], row))
    for row in AS_THE_PLAN_READS:
        if row.mrn in held:
            tally("a planned summary or highlight reciting it",
                  the_plan_settled(held[row.mrn], row))
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(patients_path, patients)
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let an osteomyelitis be in a bone the record still has."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
