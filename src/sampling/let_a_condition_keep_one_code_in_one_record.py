"""Let one condition keep one code inside one record.

Sixty-seven named conditions carry two different ICD-10 codes within a single record. Most of those
are not faults. A sickle cell disease coded D57.0 at one visit and D57.1 at the next is coded with
and without a crisis, which is what the two codes are for; a hypertension coded I16.0 and then
I16.1 is an urgency and then an emergency; a chronic kidney disease coded N18.2 and later N18.4 has
progressed, and a stage is meant to move. Another group is a parent and its child -- E10 beside
E10.9, N40 beside N40.0 -- which is a specificity drift rather than a contradiction.

What is left is twenty conditions in fourteen records where the two codes state facts about the
patient that cannot both be true. Sixty-eight coded diagnoses are involved, and each record is
settled by what it says about itself:

* Sixteen hepatitis B diagnoses across seven records are coded B18.0, chronic hepatitis B *with*
  the delta agent, among a majority coded B18.1, without it. Nothing in any of the seven mentions
  a delta agent, hepatitis D, or an anti-HDV test, and two of the sixteen are *named* "without
  delta-agent" while coded with it. All sixteen become B18.1.
* Fourteen chronic pancreatitis diagnoses across three records are coded K86.0, the
  alcohol-induced form. None of the three records supports it. PT000396 is a fifteen-year-old
  secondary school student whose note says in as many words that "he has never consumed alcohol"
  and that he avoids it "(under-age)"; PT000242 is twenty-four and "denies alcohol use for the
  past 6 months (previously occasional social drinking)", which is not a cause of chronic
  pancreatitis; PT000384 is an eighty-two-year-old retired farmer with no alcohol history at all,
  no gallstones, and a pancreas reported as "heterogeneous with multiple coarse calcifications and
  a mildly dilated duct" -- calcific disease of the kind that is coded K86.1. Two of the three are
  coded alcohol-induced in most of their visits, so here the count of codes loses to the count of
  assertions.
* Nine rheumatoid arthritis diagnoses in PT000095 are coded M06.9, seronegative, against three
  coded M05.9. Its own panel reports "Rheumatoid Factor (RF): Positive (45 IU/mL)" and its note
  says "RF remains positive at 45 IU/mL". The serology decides it, so all twelve read M05.9.
* Twenty-nine diagnoses across three records are named "Cardiomyopathy" and coded as rheumatic
  heart disease or left unspecified beside it -- I05.9 and I05.0 for the mitral valve, I06.9 for the aortic, I09.9 for the rest of
  it, and in one instance I30.0, which is acute pericarditis. None of the three records mentions
  rheumatic disease even once. All three name a cardiomyopathy on the problem list, and each says
  which one in its own words: PT000124's echocardiogram reports "a dilated left ventricle with
  global hypokinesis, a left ventricular ejection fraction of 30%" and "no valve leaflet
  abnormality", and its assessment calls it "a non-ischaemic dilated cardiomyopathy with secondary
  functional mitral regurgitation"; PT000288's says "chronic dilated cardiomyopathy with secondary
  functional mitral regurgitation" over an echo reporting "no mitral stenosis"; PT000136's describes
  "functional mitral regurgitation secondary to ventricular dilatation" beside an alcohol use
  disorder and a cirrhosis.

  The code they take is I42.0, dilated cardiomyopathy, and it is not chosen from outside: each of
  the three already carries it, PT000136 at four visits and the other two at two apiece, and five
  of their assessments quote "(I42.0)" in parentheses. What was left was one condition coded two
  ways in the same chart. Two mangled names go with them -- "Cardiomyopathy, unspecified valve
  involvement" and "Cardiomyopathy, unspecified valve lesion", both residue of the valve coding.

Seven passages quote a code in parentheses beside the diagnosis and follow it. The codes live
nowhere else: not in the planned timeline, which carries no codes at all, and not in the session
seeds or the recaps.

The same visit of PT000136 is also the one place in the corpus that gives rheumatic fever secondary
prophylaxis -- "2 million units of intramuscular penicillin G every 4 weeks" -- to a patient with no
rheumatic fever anywhere in her record, at a dose and a drug four-weekly prophylaxis is not given
with. It was the rheumatic coding reaching into the plan, so the bullet becomes the vaccination
heart failure guidance actually asks for. The other thirty-one secondary-prophylaxis passages in the
corpus are single-dose benzathine penicillin for syphilis, a beta-blocker for varices, or
norfloxacin for spontaneous bacterial peritonitis, and every one of them is right.

Usage:
    python src/sampling/let_a_condition_keep_one_code_in_one_record.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_epilepsy_record_be_epilepsy_throughout import the_one_span

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, Tuple[str, str]] = {"main": ("patients.json", "emr.json"),
                                            "eval": ("patient_eval.json", "emr_eval.json")}

OF_THOSE_THE_TWO_CODES_CONTRADICT = 20
RECORDS_THOSE_SIT_IN = 14

HEPATITIS_B_WITHOUT_THE_DELTA_AGENT = "B18.1"
CHRONIC_PANCREATITIS_NOT_FROM_ALCOHOL = "K86.1"
SEROPOSITIVE_RHEUMATOID_ARTHRITIS = "M05.9"
A_DILATED_CARDIOMYOPATHY = "I42.0"
A_CARDIOMYOPATHY_UNSPECIFIED = "Cardiomyopathy, unspecified"


class AsTheCodeReads(NamedTuple):
    """One code a record carries that its own evidence denies."""

    cohort: str
    mrn: str
    was: str
    instead: str
    because: str


AS_THE_CODE_READS: Tuple[AsTheCodeReads, ...] = (
    AsTheCodeReads("main", "PT000012", "B18.0", HEPATITIS_B_WITHOUT_THE_DELTA_AGENT,
                   "no delta agent anywhere in the record"),
    AsTheCodeReads("main", "PT000020", "B18.0", HEPATITIS_B_WITHOUT_THE_DELTA_AGENT,
                   "no delta agent anywhere in the record"),
    AsTheCodeReads("main", "PT000269", "B18.0", HEPATITIS_B_WITHOUT_THE_DELTA_AGENT,
                   "one of these is named without the delta agent"),
    AsTheCodeReads("main", "PT000348", "B18.0", HEPATITIS_B_WITHOUT_THE_DELTA_AGENT,
                   "one of these is named without the delta agent"),
    AsTheCodeReads("main", "PT000428", "B18.0", HEPATITIS_B_WITHOUT_THE_DELTA_AGENT,
                   "no delta agent anywhere in the record"),
    AsTheCodeReads("main", "PT000490", "B18.0", HEPATITIS_B_WITHOUT_THE_DELTA_AGENT,
                   "no delta agent anywhere in the record"),
    AsTheCodeReads("main", "PT000496", "B18.0", HEPATITIS_B_WITHOUT_THE_DELTA_AGENT,
                   "no delta agent anywhere in the record"),
    AsTheCodeReads("main", "PT000242", "K86.0", CHRONIC_PANCREATITIS_NOT_FROM_ALCOHOL,
                   "occasional social drinking, stopped six months ago, at twenty-four"),
    AsTheCodeReads("main", "PT000384", "K86.0", CHRONIC_PANCREATITIS_NOT_FROM_ALCOHOL,
                   "no alcohol history, no gallstones, a calcified gland at eighty-two"),
    AsTheCodeReads("main", "PT000396", "K86.0", CHRONIC_PANCREATITIS_NOT_FROM_ALCOHOL,
                   "fifteen years old and has never had a drink"),
    AsTheCodeReads("main", "PT000095", "M06.9", SEROPOSITIVE_RHEUMATOID_ARTHRITIS,
                   "rheumatoid factor positive at 45 IU/mL"),
    AsTheCodeReads("main", "PT000124", "I05.9", A_DILATED_CARDIOMYOPATHY,
                   "an echo reporting no valve leaflet abnormality"),
    AsTheCodeReads("main", "PT000124", "I09.9", A_DILATED_CARDIOMYOPATHY,
                   "its own assessment quotes I42.0 twice"),
    AsTheCodeReads("main", "PT000136", "I05.9", A_DILATED_CARDIOMYOPATHY,
                   "a functional mitral regurgitation from ventricular dilatation"),
    AsTheCodeReads("main", "PT000136", "I06.9", A_DILATED_CARDIOMYOPATHY,
                   "nothing aortic anywhere in the record"),
    AsTheCodeReads("main", "PT000136", "I09.9", A_DILATED_CARDIOMYOPATHY,
                   "no rheumatic disease anywhere in the record"),
    AsTheCodeReads("main", "PT000288", "I05.0", A_DILATED_CARDIOMYOPATHY,
                   "an echo reporting no mitral stenosis"),
    AsTheCodeReads("main", "PT000288", "I05.9", A_DILATED_CARDIOMYOPATHY,
                   "a chronic dilated cardiomyopathy in its own words"),
    AsTheCodeReads("main", "PT000288", "I30.0", A_DILATED_CARDIOMYOPATHY,
                   "a cardiomyopathy coded as an acute pericarditis"),
    # Inside the three records the valve coding is being lifted out of, the unspecified code goes
    # with it. Leaving one visit on I42.9 beside eleven on I42.0 would be the fault being fixed.
    AsTheCodeReads("main", "PT000124", "I42.9", A_DILATED_CARDIOMYOPATHY,
                   "one visit left unspecified beside ten dilated"),
    AsTheCodeReads("main", "PT000136", "I42.9", A_DILATED_CARDIOMYOPATHY,
                   "one visit left unspecified beside eleven dilated"),
    AsTheCodeReads("main", "PT000288", "I42.9", A_DILATED_CARDIOMYOPATHY,
                   "four visits left unspecified beside eight dilated"),
)


class AsTheNameReads(NamedTuple):
    """One diagnosis name left mangled by the coding it was written beside."""

    cohort: str
    mrn: str
    at: int
    was: str
    instead: str


AS_THE_NAME_READS: Tuple[AsTheNameReads, ...] = (
    AsTheNameReads("main", "PT000124", 9, "Cardiomyopathy, unspecified valve lesion",
                   A_CARDIOMYOPATHY_UNSPECIFIED),
    AsTheNameReads("main", "PT000136", 32, "Cardiomyopathy, unspecified valve involvement",
                   A_CARDIOMYOPATHY_UNSPECIFIED),
)


class AsThePassageReads(NamedTuple):
    """One passage quoting a code, or an order the coding reached into."""

    cohort: str
    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_PASSAGE_READS: Tuple[AsThePassageReads, ...] = (
    AsThePassageReads("main", "PT000020", 2, "assessment", "(K74.6, B18.0)", "(K74.6, B18.1)"),
    AsThePassageReads("main", "PT000095", 3, "assessment",
                      "Rheumatoid arthritis, unspecified (M06.9)",
                      "Rheumatoid arthritis, seropositive (M05.9)"),
    AsThePassageReads("main", "PT000124", 1, "assessment",
                      "dilated cardiomyopathy, unspecified (I09.9)",
                      "dilated cardiomyopathy (I42.0)"),
    AsThePassageReads("main", "PT000136", 3, "assessment", "(I05.9, I50.9)", "(I42.0, I50.9)"),
    AsThePassageReads("main", "PT000288", 7, "assessment",
                      "Dilated cardiomyopathy, unspecified (I42.9)",
                      "Dilated cardiomyopathy (I42.0)"),
    AsThePassageReads("main", "PT000348", 12, "assessment",
                      "(ICD‑10 B18.0, K74.6)", "(ICD‑10 B18.1, K74.6)"),
    AsThePassageReads("main", "PT000428", 6, "assessment",
                      "Chronic hepatitis B infection (B18.0)",
                      "Chronic hepatitis B infection (B18.1)"),
    AsThePassageReads(
        "main", "PT000136", 9, "plan",
        "- Preventive care: Administer 2 million units of intramuscular penicillin G every "
        "4 weeks (secondary prophylaxis for rheumatic heart disease risk).",
        "- Preventive care: Offer the annual influenza vaccine and a pneumococcal vaccination, "
        "which heart failure guidance recommends."),
)


def the_codes_settled(encounters: Sequence[Dict[str, Any]], row: AsTheCodeReads) -> int:
    """Bring every diagnosis coded one way in a record to the code its evidence gives.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The code as it reads and as it should.

    Returns:
        How many diagnoses moved.
    """
    settled = 0
    for encounter in encounters:
        for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ():
            if str(diagnosis.get("icd10_code") or "") != row.was:
                continue
            diagnosis["icd10_code"] = row.instead
            settled += 1
    return settled


def the_name_settled(encounters: Sequence[Dict[str, Any]], row: AsTheNameReads) -> int:
    """Rewrite one diagnosis name.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The name as it reads and as it should.

    Returns:
        1 if it moved, 0 if it already reads that way.
    """
    for diagnosis in _the_diagnoses(encounters, row.at):
        if str(diagnosis.get("name") or "") == row.was:
            diagnosis["name"] = row.instead
            return 1
    return 0


def the_passage_settled(encounters: Sequence[Dict[str, Any]], row: AsThePassageReads) -> int:
    """Rewrite one passage that quotes a code or acts on it.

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


def _the_visit(encounters: Sequence[Dict[str, Any]], at: int):
    """The encounter at one event index, or `None`.

    Args:
        encounters: The record's whole chart.
        at: The event index.

    Returns:
        The encounter, or `None` when the record does not hold it.
    """
    return next((one for one in encounters
                 if (one.get("metadata") or {}).get("event_index") == at), None)


def _the_diagnoses(encounters: Sequence[Dict[str, Any]], at: int) -> List[Dict[str, Any]]:
    """The diagnoses coded at one visit.

    Args:
        encounters: The record's whole chart.
        at: The event index.

    Returns:
        The visit's diagnoses, empty when the visit is absent.
    """
    encounter = _the_visit(encounters, at)
    if not encounter:
        return []
    return (encounter.get("metadata") or {}).get("diagnoses") or []


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort.

    Args:
        cohort: "main" or "eval".
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    _, emr_file = COHORT_FILES[cohort]
    emr_path = DATA_DIR / emr_file
    emr = json.loads(emr_path.read_text())
    counted: Dict[str, int] = {}

    def tally(reason: str, how_many: int) -> None:
        counted[reason] = counted.get(reason, 0) + how_many

    for row in AS_THE_CODE_READS:
        if row.cohort == cohort and row.mrn in emr:
            tally("a diagnosis coded against its own record",
                  the_codes_settled(emr[row.mrn], row))
    for row in AS_THE_NAME_READS:
        if row.cohort == cohort and row.mrn in emr:
            tally("a name the coding left mangled", the_name_settled(emr[row.mrn], row))
    for row in AS_THE_PASSAGE_READS:
        if row.cohort == cohort and row.mrn in emr:
            tally("a passage quoting the code it was written beside",
                  the_passage_settled(emr[row.mrn], row))
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let one condition keep one code inside one record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
