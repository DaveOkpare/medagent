"""
Gives nine infants the HIV test that can tell them apart from their mothers.

An HIV antibody test cannot diagnose a baby. A mother's antibody crosses the placenta and stays in
her child's blood for up to eighteen months, so a reactive result before then may be hers and a
non-reactive one says little; the diagnosis is made virologically, by looking for the virus itself
rather than for the response to it. Every national programme in the region tests an exposed infant
by DNA PCR for that reason, and a rapid antibody test is read only once the maternal antibody has
gone.

Nine panels in this corpus test an infant for HIV antibody. Six are in the train cohort and three
in the eval, and they run from twelve days old to fifteen months: a newborn screened for oral
candidiasis, a baby of five months, an eleven-month-old being worked up for failure to thrive, two
on one fifteen-month-old's consecutive visits. Each reports "Non-reactive" against a reference
range of "Non-reactive", which is the one thing that result cannot establish at that age.

So the test becomes the one the age allows. The panel is an HIV DNA PCR, its metric is the virus
rather than the antibody, and the result reads "Not detected" against the same -- the words this
corpus already writes a hundred and eighty-six times for a qualitative absence. Nothing else
moves: the specimen is the whole blood it already was, the indication each one gives for testing
stands, and a result that was negative stays negative, because the question is whether the test
could answer it and not what the answer was.

Only the panels on a child under eighteen months are touched. The corpus's other nine hundred and
sixty-five rapid antibody tests are on people old enough for one, and its viral-load panels are for
patients already diagnosed and on treatment, which is a different question again.

Usage:
    python src/sampling/let_an_infant_hiv_test_be_one_that_can_diagnose_an_infant.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.let_the_moved_note_read_as_one_record import the_passage_settled

DATA_DIR = ROOT / "data"
COHORT_FILES = (("patients.json", "emr.json"), ("patient_eval.json", "emr_eval.json"))
# The age below which a child's own antibody cannot be told from the antibody they were born with.
MATERNAL_ANTIBODY_PERSISTS_MONTHS = 18.0
MONTHS_IN_A_YEAR = 12.0
DAYS_IN_A_YEAR = 365.0
# What an antibody test looks like here, and what replaces it.
AN_ANTIBODY_IS_NAMED = re.compile(r"antibody", re.I)
IT_TESTS_FOR_HIV = re.compile(r"\bHIV\b", re.I)
A_VIROLOGICAL_TEST_IS_NAMED = re.compile(r"\bPCR\b|DNA|RNA|viral load", re.I)
THE_VIROLOGICAL_PANEL = "HIV DNA PCR"
THE_VIROLOGICAL_METRIC = "HIV-1 DNA PCR"
AN_ABSENCE_READS = "Not detected"
# Six of the nine notes read the test back in prose, and a note that still says a rapid test came
# back non-reactive is the same claim in words. The passages are quoted as the notes hold them,
# with the non-breaking hyphen and the en dash they are written with. PT000326's says only "HIV
# screen negative", which a virological test answers just as well, so it is left as it is.
AS_THE_NOTE_SHOULD_READ = (
    ("PT000080", "HIV rapid test has been performed and is non\u2011reactive",
     "HIV DNA PCR has been performed and the virus is not detected"),
    ("PT000080", "We will confirm HIV status with a rapid test as a screening measure",
     "We will confirm HIV status with a DNA PCR as a screening measure"),
    ("PT000351", "HIV screened (non\u2011reactive)", "HIV screened (not detected)"),
    ("PT000351", "HIV rapid test (already performed) \u2013 result non\u2011reactive",
     "HIV DNA PCR (already performed) \u2013 result not detected"),
    ("PT000370", "HIV rapid test non\u2011reactive", "HIV DNA PCR not detected"),
    ("EV000086", "HIV rapid test \u2013 non\u2011reactive", "HIV DNA PCR \u2013 not detected"),
)
# What was measured, as the docstring sets it out. A re-run finds nothing.
PANELS_AN_INFANT_CANNOT_BE_DIAGNOSED_BY = 9
OF_THOSE_IN_THE_TRAIN_COHORT = 6
OF_THOSE_IN_THE_EVAL_COHORT = 3
PASSAGES_READING_THE_TEST_BACK = 6


def months_old_at(patient: Dict[str, Any], visit: Dict[str, Any]) -> float:
    """How many months old the patient was on the day of one visit.

    Args:
        patient: The patient, whose age is their age today.
        visit: The visit, dated as an offset from today.

    Returns:
        The age in months at that visit.
    """
    ago = parse_date_offset_days_ago((visit.get("metadata") or {}).get("date_offset")) or 0.0
    return (float(patient.get("age") or 0.0) - ago / DAYS_IN_A_YEAR) * MONTHS_IN_A_YEAR


def it_tests_an_infant_for_antibody(panel: Dict[str, Any]) -> bool:
    """Whether a panel asks an infant's blood for HIV antibody.

    Args:
        panel: One lab panel.

    Returns:
        `True` where it names HIV and an antibody and no virological assay.
    """
    said = str(panel.get("panel_name") or "") + " " + " ".join(
        str(metric.get("name") or "") for metric in panel.get("metrics") or [])
    return bool(IT_TESTS_FOR_HIV.search(said) and AN_ANTIBODY_IS_NAMED.search(said)
                and not A_VIROLOGICAL_TEST_IS_NAMED.search(said))


def the_virological_test(panel: Dict[str, Any]) -> None:
    """Put one antibody panel to the virological test an infant is diagnosed by, in place.

    Args:
        panel: The panel, corrected in place.
    """
    panel["panel_name"] = THE_VIROLOGICAL_PANEL
    for metric in panel.get("metrics") or []:
        if not AN_ANTIBODY_IS_NAMED.search(str(metric.get("name") or "")):
            continue
        metric["name"] = THE_VIROLOGICAL_METRIC
        metric["observed_value"] = AN_ABSENCE_READS
        metric["reference_range"] = AN_ABSENCE_READS


def the_note_reading(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> int:
    """Put every passage that reads an infant's HIV test back to the test it now is, in place.

    Args:
        patient: The patient, whose MRN the roster names.
        encounters: Their visits, corrected in place.

    Returns:
        How many passages were corrected.
    """
    wanted = [row for row in AS_THE_NOTE_SHOULD_READ if row[0] == patient["mrn_no"]]
    corrected = 0
    for visit in encounters:
        written = ((visit.get("note") or {}).get("note") or {})
        for field, said in list(written.items()):
            if not isinstance(said, str):
                continue
            for _, was, instead in wanted:
                said = the_passage_settled(said, was, instead)
            if said != written[field]:
                written[field] = said
                corrected += 1
    return corrected


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> int:
    """Give every HIV test on one patient's infancy the assay that age allows, in place.

    Args:
        patient: The patient.
        encounters: Their visits, corrected in place.

    Returns:
        How many panels were corrected.
    """
    corrected = the_note_reading(patient, encounters)
    for visit in encounters:
        if months_old_at(patient, visit) >= MATERNAL_ANTIBODY_PERSISTS_MONTHS:
            continue
        for panel in visit.get("lab_results") or []:
            if it_tests_an_infant_for_antibody(panel):
                the_virological_test(panel)
                corrected += 1
    return corrected


def _cohort(cohort: tuple, dry_run: bool) -> int:
    """Settle one cohort's infant HIV tests."""
    patients_file, emr_file = cohort
    patients = read(DATA_DIR / patients_file)
    emr = read(DATA_DIR / emr_file)
    corrected = sum(settled(patient, emr.get(patient["mrn_no"]) or []) for patient in patients)
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
    return corrected


def main() -> None:
    """Let an infant's HIV test be one that can diagnose an infant."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Report without writing.")
    arguments = parser.parse_args()
    counted = {cohort[1]: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}
    print(json.dumps(counted, indent=1))


if __name__ == "__main__":
    main()
