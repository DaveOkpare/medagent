"""Let a diagnosis label say what the code beside it says.

Three classes were left standing by `let_a_condition_keep_one_code_in_one_record` and
`let_a_diagnosis_name_what_the_visit_found` on the grounds that both codes were right or that the
name was the corpus's own label. Reading them properly settles all three, because in each the
contradiction is inside one row rather than between two visits.

**The HIV label against its own code.** Twenty-three diagnoses across twelve records are named for
an asymptomatic HIV infection -- "HIV infection, asymptomatic", "Asymptomatic HIV infection",
"Human Immunodeficiency Virus Disease, Asymptomatic", in eight spellings -- while the code beside
them says HIV disease. "Asymptomatic HIV infection status" is the rubric of Z21 and of nothing else,
so a row carrying that phrase and B20 contradicts itself.

Every one of the twenty-three is in a record that documents an HIV-related illness at or before that
visit: PT000013 has Pneumocystis pneumonia and WHO stage 3 at visit 1 with a CD4 nadir of 12,
PT000223 and PT000173 a cryptococcosis, and the rest oral candidiasis or unexplained weight loss,
both of which are WHO staging events. ICD-10's rule is that Z21 is for a patient who has never been
symptomatic, and that once a patient has had an HIV-related illness the disease code stays. So the
code is right in all twenty-three and the asymptomatic clause is what goes. The clause only is
removed, leaving each row's own spelling of the disease.

Three further rows are coded **Z21** at or after the visit where their own record documents that
illness -- PT000013's visit 3, PT000732's visit 1 and EV000151's visit 2, the last two at the very
visit that records the oral thrush. Those take the disease code their records otherwise use.

Seven passages describe the patient as asymptomatic in prose, and they are left exactly as they are.
A patient suppressed on treatment with a CD4 of 620 *is* asymptomatic today; that is a true statement
about this morning, while the diagnosis label is a classification term that has to agree with the
code it sits beside.

**A viral conjunctivitis outside its own chapter.** Three diagnoses are named "Acute viral
conjunctivitis"; one is coded B30.9, viral conjunctivitis, and two H10.3, acute conjunctivitis
unspecified. These are not two correct paths, as an earlier reading of them had it: WHO ICD-10 puts
an explicit exclusion on H10 for viral conjunctivitis, directing it to B30.-. The two follow the one.

**A care approach inside a diagnosis name.** Four diagnoses carry ", symptom-focused care" in the
name. The reason for leaving them was that the phrase sits identically in the diagnosis, the linked
condition and the highlight, so renaming one would make the record disagree with itself. But the
corpus already has the shape for this, and `let_a_diagnosis_name_what_the_visit_found` used it for
fourteen forearm fractures: the linked condition holds the category a visit was drawn from, and the
diagnosis and its highlight name what was diagnosed. So the diagnosis and the highlight drop the
care approach and the linked condition keeps it. No prose quotes the phrase.

What is still left, and why. B20, B20.9 and B24 are all codable rubrics in the WHO classification
this corpus uses, and six rows sit on B24 and three on B20.9 where their record otherwise reads B20.
Choosing between them is a coding policy rather than a reading of a record, and
`let_the_code_belong_to_the_classification_in_use` is where that policy lives, so they are left to
it. The two HIV rows named "on antiretroviral therapy, stable" without an asymptomatic claim are
left for the same reason.

Usage:
    python src/sampling/let_a_diagnosis_label_agree_with_its_code.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, Tuple[str, str]] = {"main": ("patients.json", "emr.json"),
                                            "eval": ("patient_eval.json", "emr_eval.json")}

HIV_DISEASE = "B20"
ASYMPTOMATIC_HIV_STATUS = "Z21"
VIRAL_CONJUNCTIVITIS = "B30.9"
IT_IS_AN_HIV_DIAGNOSIS = re.compile(r"\bHIV\b|immunodeficiency virus", re.IGNORECASE)
# The two shapes the asymptomatic clause takes, as a trailing qualifier and as a leading adjective.
AS_A_TRAILING_CLAUSE = re.compile(r",\s*asymptomatic\b", re.IGNORECASE)
AS_A_LEADING_ADJECTIVE = re.compile(r"^asymptomatic\s+", re.IGNORECASE)
A_CARE_APPROACH = ", symptom-focused care"

LABELS_CONTRADICTING_THEIR_CODE = 23
RECORDS_THOSE_SIT_IN = 12


class AsTheCodeReads(NamedTuple):
    """One code its own row, or its own classification, denies."""

    cohort: str
    mrn: str
    at: int
    name: str
    was: str
    instead: str
    because: str


AS_THE_CODE_READS: Tuple[AsTheCodeReads, ...] = (
    AsTheCodeReads("main", "PT000013", 3, "HIV infection, asymptomatic",
                   ASYMPTOMATIC_HIV_STATUS, HIV_DISEASE,
                   "Pneumocystis pneumonia and WHO stage 3 at visit 1"),
    AsTheCodeReads("main", "PT000732", 1, "Asymptomatic HIV infection",
                   ASYMPTOMATIC_HIV_STATUS, HIV_DISEASE,
                   "oral candidiasis recorded at this same visit"),
    AsTheCodeReads("eval", "EV000151", 2, "HIV infection on antiretroviral therapy, stable",
                   ASYMPTOMATIC_HIV_STATUS, HIV_DISEASE,
                   "oral thrush recorded at this same visit"),
    AsTheCodeReads("main", "PT000086", 25, "Acute viral conjunctivitis",
                   "H10.3", VIRAL_CONJUNCTIVITIS,
                   "WHO ICD-10 excludes a viral conjunctivitis from H10"),
    AsTheCodeReads("main", "PT000111", 23, "Acute viral conjunctivitis",
                   "H10.3", VIRAL_CONJUNCTIVITIS,
                   "WHO ICD-10 excludes a viral conjunctivitis from H10"),
)


class AsTheNameReads(NamedTuple):
    """One diagnosis name carrying the visit's care approach, with the highlight that recites it."""

    cohort: str
    mrn: str
    at: int
    was: str
    instead: str


AS_THE_NAME_READS: Tuple[AsTheNameReads, ...] = (
    AsTheNameReads("main", "PT000054", 14,
                   f"Decompensating liver cirrhosis with chronic kidney disease{A_CARE_APPROACH}",
                   "Decompensating liver cirrhosis with chronic kidney disease"),
    AsTheNameReads("main", "PT000054", 19,
                   f"Decompensating liver cirrhosis with chronic kidney disease{A_CARE_APPROACH}",
                   "Decompensating liver cirrhosis with chronic kidney disease"),
    AsTheNameReads("main", "PT000298", 6,
                   f"Decompensating liver cirrhosis from chronic hepatitis B and C{A_CARE_APPROACH}",
                   "Decompensating liver cirrhosis from chronic hepatitis B and C"),
    AsTheNameReads("main", "PT000718", 3,
                   f"Uraemic symptom burden in chronic kidney disease, stage 5{A_CARE_APPROACH}",
                   "Uraemic symptom burden in chronic kidney disease, stage 5"),
)


def the_label_without_the_asymptomatic_clause(name: str) -> str:
    """One HIV diagnosis name with the asymptomatic clause taken out.

    Args:
        name: The diagnosis name.

    Returns:
        The name without the clause, keeping its own spelling of the disease.
    """
    settled = AS_A_TRAILING_CLAUSE.sub("", name)
    settled = AS_A_LEADING_ADJECTIVE.sub("", settled)
    return settled[:1].upper() + settled[1:] if settled else name


def it_claims_an_asymptomatic_hiv(diagnosis: Dict[str, Any]) -> bool:
    """Whether this row names an asymptomatic HIV while coded as HIV disease.

    Args:
        diagnosis: One entry of a visit's `diagnoses`.

    Returns:
        `True` for the twenty-three rows that contradict themselves.
    """
    name = str(diagnosis.get("name") or "")
    if not IT_IS_AN_HIV_DIAGNOSIS.search(name):
        return False
    if str(diagnosis.get("icd10_code") or "") == ASYMPTOMATIC_HIV_STATUS:
        return False
    return bool(AS_A_TRAILING_CLAUSE.search(name) or AS_A_LEADING_ADJECTIVE.search(name))


def the_code_settled(encounters: Sequence[Dict[str, Any]], row: AsTheCodeReads) -> int:
    """Move one code its own row or classification denies.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The diagnosis, its code as it reads and as it should.

    Returns:
        1 if it moved, 0 if it already reads that way.
    """
    for diagnosis in _the_diagnoses(encounters, row.at):
        if str(diagnosis.get("name") or "") != row.name:
            continue
        if str(diagnosis.get("icd10_code") or "") != row.was:
            return 0
        diagnosis["icd10_code"] = row.instead
        return 1
    return 0


def the_labels_settled(encounters: Sequence[Dict[str, Any]]) -> int:
    """Take the asymptomatic clause out of every HIV label coded as HIV disease.

    Args:
        encounters: The record's whole chart, edited in place.

    Returns:
        How many labels moved.
    """
    settled = 0
    for encounter in encounters:
        for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or ():
            if not it_claims_an_asymptomatic_hiv(diagnosis):
                continue
            diagnosis["name"] = the_label_without_the_asymptomatic_clause(
                str(diagnosis.get("name") or ""))
            settled += 1
    return settled


def the_name_settled(encounters: Sequence[Dict[str, Any]], row: AsTheNameReads) -> int:
    """Take the care approach out of one diagnosis name.

    Args:
        encounters: The record's whole chart, edited in place.
        row: The name as it reads and as it should.

    Returns:
        1 if it moved, 0 if it already reads that way.
    """
    for diagnosis in _the_diagnoses(encounters, row.at):
        if str(diagnosis.get("name") or "") != row.was:
            continue
        diagnosis["name"] = row.instead
        return 1
    return 0


def the_highlight_settled(patient: Dict[str, Any], row: AsTheNameReads) -> int:
    """Let the diagnosis highlight name what was diagnosed, not how it is being managed.

    Args:
        patient: The patient, edited in place.
        row: The name as it reads and as it should.

    Returns:
        1 if it moved, 0 if it already reads that way.
    """
    planned = next((one for one in patient.get("expected_event_timeline") or ()
                    if one.get("event_index") == row.at), None)
    highlights = (planned.get("key_highlights") or {}).get("diagnosis_highlights") if planned \
        else None
    if not isinstance(highlights, list) or row.was not in highlights:
        return 0
    highlights[highlights.index(row.was)] = row.instead
    return 1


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


def _the_diagnoses(encounters: Sequence[Dict[str, Any]], at: int):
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

    The codes move before the labels, because two of the rows a code moves are also rows whose
    label then has an asymptomatic clause to lose.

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

    for row in AS_THE_CODE_READS:
        if row.cohort == cohort and row.mrn in emr:
            tally("a code its own row or classification denies",
                  the_code_settled(emr[row.mrn], row))
    for encounters in emr.values():
        tally("a label contradicting the code beside it", the_labels_settled(encounters))
    for row in AS_THE_NAME_READS:
        if row.cohort != cohort or row.mrn not in emr:
            continue
        tally("a diagnosis named for how it is managed", the_name_settled(emr[row.mrn], row))
        if row.mrn in held:
            tally("a highlight named for how it is managed",
                  the_highlight_settled(held[row.mrn], row))
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(patients_path, patients)
        write(emr_path, emr)
    return counted


def main() -> None:
    """Let a diagnosis label say what the code beside it says."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
