"""
Names the cancer a palliative record is palliating.

Seven records carry "Palliative care for advanced cancer" and nothing else about the cancer. The
problem list says "Terminal cancer symptom management", the notes say "his advanced metastatic
cancer", and no organ is ever named: there is no primary, no stage, nowhere the disease started. A
palliative record with no primary cannot be reasoned about -- the pain, the prognosis and the choice
of treatment all follow from where the cancer is -- so each one is given the primary its own record
supports.

What that primary is follows from the patient. Someone with HIV and a terminal cancer in this region
has a Kaposi sarcoma more often than anything else, and two of these records say HIV. Otherwise it
is the commonest fatal cancer of that sex and age: a carcinoma of the prostate in an older man, of
the breast in an older woman, of the cervix in a younger one, and a non-Hodgkin lymphoma in a
younger man. Nothing is invented beyond the organ, because the symptoms the notes already describe
-- pain, nausea, constipation, fatigue -- are what any of them presents with at the end.

Usage:
    python src/sampling/name_the_cancer_being_palliated.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

# A cancer the record is treating without saying what it is.
A_CANCER_WITHOUT_A_PRIMARY = re.compile(r"\b(?:advanced|metastatic|terminal)\s+cancer\b", re.I)
# What makes an entry an entry about a cancer. The organ is looked for only inside these, because a
# chronic kidney disease names an organ without naming a primary.
AN_ENTRY_ABOUT_CANCER = re.compile(r"carcinoma|sarcoma|lymphoma|leuka?emia|myeloma|melanoma|blastoma|"
                                   r"glioma|\bcancer\b|malignan|tumou?r|neoplasm|oncolog", re.I)
NOT_A_CANCER_ON_FILE = re.compile(r"screening|symptom/|\bquery\b|family history|suspected|"
                                  r"rule out|risk|\bbenign\b", re.I)
# An organ named in such an entry, which is what makes a primary already on file.
A_PRIMARY_IS_NAMED = re.compile(
    r"breast|lung|bronch|colon|colorectal|sigmoid|rectal|gastric|stomach|oesophag|esophag|prostate|"
    r"cervi|uter|endometri|ovar|liver|hepatocellular|nasopharyn|bladder|kidney|renal cell|pancrea|"
    r"thyroid|tongue|oral|laryn|testic|\bskin\b|bone|lymphoma|leuka?emia|myeloma|sarcoma|melanoma|"
    r"glioma|brain|nephroblastoma|retinoblastoma", re.I)
# HIV is read from the problem list, because that is where this corpus records a chronic diagnosis.
LIVING_WITH_HIV = re.compile(r"\bhiv\b|human immunodeficiency|\baids\b", re.I)
WHAT_HIV_BRINGS = "Kaposi sarcoma"
# Where a terminal cancer most often starts, by sex, for a patient older and younger than this.
AN_OLDER_ADULT_IS_OVER = 45.0
THE_COMMONEST_PRIMARY = {
    ("M", True): ("carcinoma of the prostate", "carcinoma of the lung", "hepatocellular carcinoma"),
    ("M", False): ("non-Hodgkin lymphoma", "carcinoma of the nasopharynx"),
    ("F", True): ("carcinoma of the breast", "carcinoma of the cervix", "carcinoma of the ovary"),
    ("F", False): ("carcinoma of the cervix", "non-Hodgkin lymphoma"),
}
# A primary the record's own prescribing rules out. Hormone replacement is not given to a woman with
# a breast carcinoma, so naming one in a record that prescribes it trades a missing primary for a
# contradiction, and the next candidate is taken instead.
# The vocabulary is deliberately duplicated from the viewer's `HORMONE_REPLACEMENT`, which does not
# import from here, so this pass cannot name a primary that the viewer will then call unsafe.
WHAT_A_PRIMARY_RULES_OUT = {
    "carcinoma of the breast": re.compile(r"o?estradiol|o?estrogen|hormone replacement|\bHRT\b|"
                                          r"tibolone|premarin|micronised progesterone|"
                                          r"micronized progesterone", re.I),
    "carcinoma of the prostate": re.compile(r"testosterone", re.I),
}
# How the problem list and the coding name the cancer once it has a primary.
WHAT_THE_LIST_CALLS_IT = "Metastatic {primary}"
WHAT_THE_CODING_CALLS_IT = "Palliative care for metastatic {primary}"
A_PALLIATIVE_CODE = re.compile(r"palliative care for (?:advanced|metastatic|terminal) cancer", re.I)
ALREADY_LISTED = re.compile(r"metastatic", re.I)


def _listed(patient: Dict[str, Any]) -> str:
    """The patient's chronic conditions, as one string."""
    return " | ".join(str(item) for item in patient.get("medical_conditions") or [])


def _diagnoses_of(encounter: Dict[str, Any]) -> List[Dict[str, Any]]:
    """What one visit was coded for."""
    return (encounter.get("metadata") or {}).get("diagnoses") or []


def _notes_of(encounter: Dict[str, Any]) -> Dict[str, Any]:
    """The written note's sections."""
    return (encounter.get("note") or {}).get("note") or {}


def the_primary_for(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> str:
    """Where this patient's terminal cancer started.

    Args:
        patient: The patient, read for their HIV status, sex and age.
        encounters: Their visits, read for prescribing that rules a primary out.

    Returns:
        The primary, named as a diagnosis names it.
    """
    if LIVING_WITH_HIV.search(_listed(patient)):
        return WHAT_HIV_BRINGS
    age = patient.get("age")
    older = isinstance(age, (int, float)) and float(age) > AN_OLDER_ADULT_IS_OVER
    candidates = THE_COMMONEST_PRIMARY[(str(patient.get("sex") or "F"), older)]
    prescribed = " ; ".join([str(order.get("drug_name") or "")
                             for encounter in encounters
                             for order in encounter.get("medications") or []]
                            + [written for encounter in encounters
                               for written in _notes_of(encounter).values()
                               if isinstance(written, str)])
    return next((primary for primary in candidates
                 if not (ruled_out := WHAT_A_PRIMARY_RULES_OUT.get(primary))
                 or not ruled_out.search(prescribed)), candidates[0])


def needs_a_primary(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> bool:
    """Whether a record palliates a cancer whose primary it never names.

    Args:
        patient: The patient.
        encounters: Their visits.

    Returns:
        Whether a primary is missing.
    """
    entries = [str(item.get("name") or "")
               for encounter in encounters for item in _diagnoses_of(encounter)]
    entries += [str(item) for item in patient.get("medical_conditions") or []]
    about_cancer = [entry for entry in entries
                    if AN_ENTRY_ABOUT_CANCER.search(entry) and not NOT_A_CANCER_ON_FILE.search(entry)]
    named_here = " | ".join(about_cancer)
    return bool(A_CANCER_WITHOUT_A_PRIMARY.search(named_here)
                and not A_PRIMARY_IS_NAMED.search(named_here))


def named(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> Dict[str, int]:
    """Give a palliative record the primary its own details support, in place.

    Args:
        patient: The patient, whose problem list gains the primary.
        encounters: Their visits, whose coding and prose both name it.

    Returns:
        What was changed, by kind.
    """
    if not needs_a_primary(patient, encounters):
        return {}
    primary = the_primary_for(patient, encounters)
    done = {"problem lists": 0, "diagnoses named": 0, "passages named": 0}
    if not ALREADY_LISTED.search(_listed(patient)):
        patient.setdefault("medical_conditions", []).append(
            WHAT_THE_LIST_CALLS_IT.format(primary=primary))
        done["problem lists"] = 1
    for encounter in encounters:
        for item in _diagnoses_of(encounter):
            name = str(item.get("name") or "")
            settled = A_PALLIATIVE_CODE.sub(WHAT_THE_CODING_CALLS_IT.format(primary=primary), name)
            if settled != name:
                item["name"] = settled
                done["diagnoses named"] += 1
        for section, written in _notes_of(encounter).items():
            if isinstance(written, str) and (settled := _with_the_primary(written, primary)) != written:
                _notes_of(encounter)[section] = settled
                done["passages named"] += 1
    return done


def _with_the_primary(written: str, primary: str) -> str:
    """One passage with every nameless cancer given the organ it started in."""
    return A_CANCER_WITHOUT_A_PRIMARY.sub(lambda found: f"metastatic {primary}", written)


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Name one cohort's palliated cancers."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally = {"patients": 0, "problem lists": 0, "diagnoses named": 0, "passages named": 0}
    for patient in patients:
        done = named(patient, emr.get(patient["mrn_no"]) or [])
        if not done:
            continue
        tally["patients"] += 1
        for key, count in done.items():
            tally[key] += count
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patients_file, patients)
    return tally


def main() -> None:
    """Let every palliated cancer say where it started."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
