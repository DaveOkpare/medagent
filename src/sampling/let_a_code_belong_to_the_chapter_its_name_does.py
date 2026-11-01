"""Let a code belong to the chapter its own diagnosis name does.

Grouping every diagnosis in the corpus by name and asking which names are coded in more than one
ICD-10 chapter returns seven. Two of the seven are not faults. "Acute viral conjunctivitis" is coded
B30.9 once and H10.3 twice, and both are correct paths through the classification -- the index sends
viral conjunctivitis to B30.9 and acute conjunctivitis to H10.3. The HIV pair, B20 against Z21 on
"HIV infection, asymptomatic" and "HIV infection on antiretroviral therapy, stable", turns on
whether that patient has ever had a symptomatic or AIDS-defining illness, which is a staging
judgment the diagnosis name does not settle and which both codes are right for in some records.
They are left.

The other five are coded from a chapter that has nothing to do with what the name says:

* Twenty-three "Acute kidney injury on chronic kidney disease" diagnoses in eight records are coded
  **D57.0** or **D57.1**, which are sickle cell disease with and without a crisis, or **N19**, which
  is unspecified kidney failure rather than acute. Five of the eight records have no sickle cell
  anywhere in them -- they are men of 59, 65, 72, 84 and 94 with chronic kidney disease, diabetes,
  hypertension and ischaemic heart disease -- and every one of those visits is linked to Chronic
  Kidney Disease. All twenty-three take N17.9, acute kidney failure, which eleven of this corpus's
  own AKI-on-CKD diagnoses already use.

  The same template leaked a second field into the same five records: eighteen morphine orders whose
  `duration` reads "as needed during crisis". There is no crisis in any of them, so each becomes "as
  needed for pain". The four orders elsewhere whose duration names a crisis are in records that
  genuinely have sickle cell disease and keep it, and so does every passage that quotes D57.0 in
  prose -- all thirteen are vaso-occlusive crises, acute chest syndromes and steady-state sickle
  cell, correctly coded.

* Five fractures are coded **T79.6**, traumatic ischaemia of muscle, which is the compartment
  syndrome their names mention second rather than the fracture they lead with. Three tibial shafts
  take S82.2 and two closed forearms take S52.2, both of which the corpus uses correctly elsewhere;
  `let_a_second_fracture_know_the_nail_already_there` moved the sixth, PT000942's, for the same
  reason.

* One "Prosthetic-related residual limb pain" is coded **Z96.2**, the presence of an otological
  implant. It takes M79.6, pain in limb, which the only other instance of that diagnosis uses.

* One "Severe community-acquired pneumonia" is coded **B59.0**, pneumocystosis. Its patient is
  virologically suppressed on antiretroviral therapy with a CD4 count of 410, far above the level
  Pneumocystis presents at, and the visit treats him with ceftriaxone and azithromycin and no
  co-trimoxazole at all. The treatment and the count both say bacterial, so it takes J15.9.

Nothing outside the chart recites any of these: no planned summary and no highlight in either cohort
contains one of the five codes.

A later note on the detector. `let_an_injury_be_coded_for_the_injury` has since moved sixty-six trauma
diagnoses off their external-cause codes, and three names now span two chapters where none did before:
"Injuries from a fall" is coded S70.0 for two bruised hips, S50.0 for three bruised elbows and W19 for
the one fall whose note records no injury, and "Severe multiple dog bite injuries requiring rabies
post-exposure prophylaxis" is S81.8 for a leg and T01.8 for a patient bitten on the leg and the face.
Those are not faults, and they mark the limit of this detector: it works on a name specific enough to
determine the diagnosis, and a name that states only a mechanism leaves each record to say what was
injured. Which is why that pass had to read nineteen bite notes and ten fall notes one at a time.

Usage:
    python src/sampling/let_a_code_belong_to_the_chapter_its_name_does.py [--dry-run]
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

ACUTE_KIDNEY_FAILURE = "N17.9"
A_FRACTURE_OF_THE_TIBIAL_SHAFT = "S82.2"
A_FRACTURE_OF_THE_FOREARM_SHAFT = "S52.2"
PAIN_IN_LIMB = "M79.6"
A_BACTERIAL_PNEUMONIA = "J15.9"

NAMES_CODED_IN_TWO_CHAPTERS = 7
# Three of the seven: the viral conjunctivitis and the two HIV names.
OF_THOSE_BOTH_CODES_ARE_RIGHT_FOR = 3
A_CRISIS_THAT_IS_NOT_ONE = "as needed during crisis"
AS_NEEDED_FOR_PAIN = "as needed for pain"


class AsTheCodeReads(NamedTuple):
    """One diagnosis name and a code from a chapter it has nothing to do with."""

    cohort: str
    name: str
    was: str
    instead: str
    because: str


AS_THE_CODE_READS: Tuple[AsTheCodeReads, ...] = (
    AsTheCodeReads("main", "Acute kidney injury on chronic kidney disease", "D57.0",
                   ACUTE_KIDNEY_FAILURE, "a kidney injury coded as a sickle cell crisis"),
    AsTheCodeReads("main", "Acute kidney injury on chronic kidney disease", "D57.1",
                   ACUTE_KIDNEY_FAILURE, "a kidney injury coded as sickle cell disease"),
    AsTheCodeReads("main", "Acute kidney injury on chronic kidney disease", "N19",
                   ACUTE_KIDNEY_FAILURE, "an acute injury coded as unspecified failure"),
    AsTheCodeReads("eval", "Acute kidney injury on chronic kidney disease", "D57.0",
                   ACUTE_KIDNEY_FAILURE, "a kidney injury coded as a sickle cell crisis"),
    AsTheCodeReads("eval", "Acute kidney injury on chronic kidney disease", "D57.1",
                   ACUTE_KIDNEY_FAILURE, "a kidney injury coded as sickle cell disease"),
    AsTheCodeReads("eval", "Acute kidney injury on chronic kidney disease", "N19",
                   ACUTE_KIDNEY_FAILURE, "an acute injury coded as unspecified failure"),
    AsTheCodeReads("main", "Tibial fracture with compartment syndrome", "T79.6",
                   A_FRACTURE_OF_THE_TIBIAL_SHAFT, "a fracture coded as its own complication"),
    AsTheCodeReads("eval", "Closed forearm fracture with compartment syndrome", "T79.6",
                   A_FRACTURE_OF_THE_FOREARM_SHAFT, "a fracture coded as its own complication"),
    AsTheCodeReads("main", "Prosthetic-related residual limb pain", "Z96.2", PAIN_IN_LIMB,
                   "a limb pain coded as the presence of an otological implant"),
    AsTheCodeReads("main", "Severe community-acquired pneumonia", "B59.0", A_BACTERIAL_PNEUMONIA,
                   "a bacterial pneumonia coded as pneumocystosis at a CD4 of 410"),
)


class AsThePassageReads(NamedTuple):
    """One passage quoting a code the chart no longer carries."""

    cohort: str
    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_PASSAGE_READS: Tuple[AsThePassageReads, ...] = (
    AsThePassageReads("eval", "EV000051", 6, "assessment",
                      "Closed forearm fracture with compartment syndrome (ICD‑10 T79.6)",
                      "Closed forearm fracture with compartment syndrome (ICD‑10 S52.2)"),
)


class AsTheDurationReads(NamedTuple):
    """A record whose orders were given a crisis it does not have."""

    cohort: str
    mrn: str


THE_RECORDS_WITH_NO_CRISIS: Tuple[AsTheDurationReads, ...] = (
    AsTheDurationReads("eval", "EV000008"),
    AsTheDurationReads("eval", "EV000011"),
    AsTheDurationReads("eval", "EV000127"),
    AsTheDurationReads("eval", "EV000171"),
    AsTheDurationReads("eval", "EV000212"),
)


def the_codes_settled(encounters: Sequence[Dict[str, Any]], row: AsTheCodeReads) -> int:
    """Bring every diagnosis of one name off a code from the wrong chapter.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The name, the code as it reads and as it should.

    Returns:
        How many diagnoses moved.
    """
    settled = 0
    for encounter in encounters:
        for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ():
            if str(diagnosis.get("name") or "") != row.name:
                continue
            if str(diagnosis.get("icd10_code") or "") != row.was:
                continue
            diagnosis["icd10_code"] = row.instead
            settled += 1
    return settled


def the_durations_settled(encounters: Sequence[Dict[str, Any]]) -> int:
    """Take the crisis out of the orders of a record that has none.

    Args:
        encounters: The record's whole chart, edited in place.

    Returns:
        How many orders moved.
    """
    settled = 0
    for encounter in encounters:
        for order in encounter.get("medications") or ():
            if str(order.get("duration") or "") != A_CRISIS_THAT_IS_NOT_ONE:
                continue
            order["duration"] = AS_NEEDED_FOR_PAIN
            settled += 1
    return settled


def the_passage_settled(encounters: Sequence[Dict[str, Any]], row: AsThePassageReads) -> int:
    """Rewrite one passage quoting a code.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The passage as it reads and as it should.

    Returns:
        1 if it moved, 0 if it already reads that way.
    """
    encounter = next((one for one in encounters
                      if (one.get("metadata") or {}).get("event_index") == row.at), None)
    body = (encounter.get("note") or {}).get("note") or {} if encounter else {}
    written = body.get(row.field)
    if not isinstance(written, str) or row.instead in written:
        return 0
    start, end = the_one_span(written, row.was, f"{row.mrn} visit {row.at}")
    body[row.field] = written[:start] + row.instead + written[end:]
    return 1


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
        if row.cohort != cohort:
            continue
        for encounters in emr.values():
            tally("a code from a chapter its name is not in",
                  the_codes_settled(encounters, row))
    for record in THE_RECORDS_WITH_NO_CRISIS:
        if record.cohort == cohort and record.mrn in emr:
            tally("an order given a crisis the record does not have",
                  the_durations_settled(emr[record.mrn]))
    for row in AS_THE_PASSAGE_READS:
        if row.cohort == cohort and row.mrn in emr:
            tally("a passage quoting the code", the_passage_settled(emr[row.mrn], row))
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let a code belong to the chapter its own diagnosis name does."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
