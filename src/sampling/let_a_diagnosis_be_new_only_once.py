"""Let a diagnosis be newly made once, not twice in the same record.

Four records code a "newly diagnosed" or "first-episode" name at more than one visit, and they
divide cleanly. PT000144's and PT001253's name is "First-episode psychotic disorder", coded at an
admission and again at the review that follows it -- and the episode is still the first one, so
both are right. The other two name the act of diagnosis, which happens once.

    PT000418    "HIV infection, newly diagnosed" at a ward admission and again twenty-seven days
                later. Both admissions give tenofovir/lamivudine/dolutegravir, co-trimoxazole and
                fluconazole at the same doses; both weigh him 68 kg; both report a reactive
                HIV-1/2 antibody, a CD4 count of 86 cells/µL and a negative cryptococcal antigen;
                both run five days and discharge him two kilograms heavier with his oral lesions
                resolved. Nobody is newly diagnosed twice on the same CD4 count.
    PT000287    the same, three weeks apart, on the same three drugs and the same CD4 of 86. Here
                the later visit argues against itself: its discharge plan says to "Begin ART
                ... immediately after discharge" when the earlier admission had already started
                it and told her to continue.

The earlier visit keeps the diagnosis in both, because in both it is the one that documents the
act: PT000418's first admission says "ART was commenced on Day 1", and PT000287's first says the
baseline labs were drawn. The later becomes what its own dates make it -- an admission a few weeks
into treatment, in a patient whose CD4 of 86 is exactly why advanced HIV disease still admits
people after it is diagnosed. Its name, its admission and discharge diagnoses, the sentences that
claim the serology as new and the ART as just begun, its planned diagnosis highlight and its
planned summary all follow.

Nothing about either admission's course changes. A patient with a CD4 of 86 readmitted at three or
four weeks of antiretroviral therapy with candidiasis and diarrhoea is the ordinary shape of
advanced HIV disease, and that is what each of these two visits already describes.

Usage:
    python src/sampling/let_a_diagnosis_be_new_only_once.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, Tuple[str, str]] = {"main": ("patients.json", "emr.json"),
                                            "eval": ("patient_eval.json", "emr_eval.json")}

AS_IT_WAS_NEWLY_DIAGNOSED = "HIV infection, newly diagnosed"
AS_IT_READS_ON_TREATMENT = "Advanced HIV disease on antiretroviral therapy"
AS_A_SUMMARY_NAMES_IT = "Diagnosed with {name}"
WHERE_A_DIAGNOSIS_IS_HIGHLIGHTED = "diagnosis_highlights"

NAMES_CODED_NEW_AT_TWO_VISITS = 4
OF_THOSE_AN_EPISODE_STAYS_THE_FIRST = 2
RECORDS_DIAGNOSED_TWICE = 2


class AsTheLaterVisitReads(NamedTuple):
    """One visit that codes a diagnosis its own record already made."""

    cohort: str
    mrn: str
    at: int
    was: str
    instead: str


THE_VISITS_DIAGNOSED_AGAIN: Tuple[AsTheLaterVisitReads, ...] = (
    AsTheLaterVisitReads("main", "PT000418", 9, AS_IT_WAS_NEWLY_DIAGNOSED,
                         AS_IT_READS_ON_TREATMENT),
    AsTheLaterVisitReads("main", "PT000287", 2, AS_IT_WAS_NEWLY_DIAGNOSED,
                         AS_IT_READS_ON_TREATMENT),
)


class AsThePassageReads(NamedTuple):
    """One passage claiming the diagnosis, or the treatment, as new."""

    cohort: str
    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_PASSAGE_READS: Tuple[AsThePassageReads, ...] = (
    AsThePassageReads(
        "main", "PT000418", 9, "admission_diagnosis",
        "Newly diagnosed HIV infection with severe immunosuppression (CD4 86 cells/µL)",
        "Advanced HIV disease on antiretroviral therapy with severe immunosuppression "
        "(CD4 86 cells/µL)"),
    AsThePassageReads(
        "main", "PT000418", 9, "discharge_diagnosis",
        AS_IT_WAS_NEWLY_DIAGNOSED, AS_IT_READS_ON_TREATMENT),
    AsThePassageReads(
        "main", "PT000418", 9, "hospital_course_narrative",
        "HIV‑1/2 antibody was reactive and CD4 count 86 cells/µL; serum CrAg was "
        "negative",
        "HIV serology had been confirmed at the admission four weeks earlier, the CD4 count was "
        "86 cells/µL and serum CrAg was negative",),
    AsThePassageReads(
        "main", "PT000418", 9, "hospital_course_narrative",
        "oral lesions began to soften after initiation of ART",
        "oral lesions began to soften four weeks into ART"),
    AsThePassageReads(
        "main", "PT000287", 2, "admission_diagnosis",
        "Newly diagnosed HIV infection with advanced immunosuppression (CD4 86 cells/µL)",
        "Advanced HIV disease on antiretroviral therapy, CD4 86 cells/µL"),
    AsThePassageReads(
        "main", "PT000287", 2, "discharge_diagnosis",
        "Newly diagnosed HIV infection, immunocompromised",
        "Advanced HIV disease on antiretroviral therapy, immunocompromised"),
    AsThePassageReads(
        "main", "PT000287", 2, "hospital_course_narrative",
        "Baseline labs confirmed HIV (reactive HIV‑1/2 antibody), CD4 86 cells/µL",
        "Labs repeated from the admission three weeks earlier confirmed HIV (reactive "
        "HIV‑1/2 antibody), CD4 86 cells/µL"),
    AsThePassageReads(
        "main", "PT000287", 2, "hospital_course_narrative",
        "responded well to ART initiation, co\u2011trimoxazole prophylaxis",
        "responded well to ART, co\u2011trimoxazole prophylaxis"),
    AsThePassageReads(
        "main", "PT000287", 2, "post_discharge_plan",
        "Begin ART with tenofovir/lamivudine/dolutegravir immediately after discharge following "
        "counselling;",
        "Continue ART with tenofovir/lamivudine/dolutegravir, begun at the admission three weeks "
        "earlier;"),
)


def the_diagnosis_settled(encounters: Sequence[Dict[str, Any]],
                          row: AsTheLaterVisitReads) -> int:
    """Rename the coded diagnosis of one visit that its record had already made.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The visit, and the name as it reads and should.

    Returns:
        1 if the name moved, 0 if it already reads that way.
    """
    encounter = _the_visit(encounters, row.at)
    for diagnosis in (encounter or {}).get("metadata", {}).get("diagnoses") or ():
        if diagnosis.get("name") != row.was:
            continue
        diagnosis["name"] = row.instead
        return 1
    return 0


def the_passage_settled(encounters: Sequence[Dict[str, Any]], row: AsThePassageReads) -> int:
    """Rewrite one passage that claims the diagnosis, or the treatment, as new.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The passage as it reads and as it should.

    Returns:
        1 if the passage moved, 0 if it already reads that way.

    Raises:
        ValueError: If the field holds neither reading.
    """
    encounter = _the_visit(encounters, row.at)
    body = (encounter.get("note") or {}).get("note") or {} if encounter else {}
    written = body.get(row.field)
    if not isinstance(written, str):
        return 0
    # Read as settled only once the old passage is gone: a replacement can be a substring of what
    # it replaces, and asking whether it is present would call such a row settled before it ran.
    if row.was not in written:
        if row.instead in written:
            return 0
        msg = f"{row.mrn} visit {row.at} [{row.field}] does not hold {row.was[:50]!r}"
        raise ValueError(msg)
    body[row.field] = written.replace(row.was, row.instead)
    return 1


def the_timeline_settled(patient: Dict[str, Any], row: AsTheLaterVisitReads) -> int:
    """Let the planned highlight and summary name the diagnosis the visit now codes.

    Args:
        patient: The patient, edited in place.
        row: The visit, and the name as it reads and should.

    Returns:
        How many of the two moved.
    """
    planned = next((one for one in patient.get("expected_event_timeline") or ()
                    if one.get("event_index") == row.at), None)
    if planned is None:
        return 0
    settled = 0
    highlights = (planned.get("key_highlights") or {}).get(WHERE_A_DIAGNOSIS_IS_HIGHLIGHTED)
    if isinstance(highlights, list) and row.was in highlights:
        highlights[highlights.index(row.was)] = row.instead
        settled += 1
    written = str(planned.get("encounter_summary") or "")
    said = AS_A_SUMMARY_NAMES_IT.format(name=row.was)
    if said in written:
        planned["encounter_summary"] = written.replace(
            said, AS_A_SUMMARY_NAMES_IT.format(name=row.instead))
        settled += 1
    return settled


def _the_visit(encounters: Sequence[Dict[str, Any]], at: int) -> Optional[Dict[str, Any]]:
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

    for row in THE_VISITS_DIAGNOSED_AGAIN:
        if row.cohort != cohort or row.mrn not in emr:
            continue
        tally("a diagnosis coded new a second time", the_diagnosis_settled(emr[row.mrn], row))
        if row.mrn in held:
            tally("a planned highlight or summary naming it",
                  the_timeline_settled(held[row.mrn], row))
    for row in AS_THE_PASSAGE_READS:
        if row.cohort == cohort and row.mrn in emr:
            tally("a passage claiming the diagnosis or the treatment as new",
                  the_passage_settled(emr[row.mrn], row))
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(patients_path, patients)
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let a diagnosis be newly made once, not twice in the same record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
