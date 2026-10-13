"""
Recomputes the complexity tier of every conversation whose acuity or burden moved out from under it.

A conversation's complexity is not an independent judgement. `schema.base.derive_complexity_tier`
computes it from two things -- how acute the conversation is, and how much background chronic
disease the patient carries -- and every cohort builder in the corpus assigns it by calling that
function. Acute on chronic is Tier 3; a standing review of multimorbidity is Tier 4.

Six thousand and eighty-seven conversations across the two cohorts hold a complexity that function
does not return. They drifted because pass after pass corrected an acuity -- putting a convalescent
chat to a routine follow-up, putting a stable review to the visit it describes -- and left the tier
computed from it behind. Nothing here is a new decision: each one is put back to what the function
says, and the briefs that quote the patient's background illness follow in
`let_the_brief_say_what_the_segment_holds`.

The burden is read, never written. The corpus grades it by how many independent body systems a
problem list reaches into rather than by how many names are on it -- six cardio-renal-metabolic
diagnoses in one patient are one burden, not six -- and `let_the_problem_list_say_what_they_have`
owns that reading, so it is imported rather than restated.

Usage:
    python src/sampling/let_the_complexity_follow_the_burden_and_the_acuity.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_problem_list_say_what_they_have import the_burden_of, the_tier_for
from schema.base import AcuityLevel, ComorbidityBurden, derive_complexity_tier

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json")}
THE_FOUR_ACUITIES = frozenset(level.value for level in AcuityLevel)


def the_complexity_of(acuity: str, burden: str) -> str:
    """How complex one conversation is, given when it happens and what the patient carries.

    Args:
        acuity: The conversation's acuity.
        burden: The patient's comorbidity burden.

    Returns:
        The complexity tier, by the schema's own derivation.
    """
    return derive_complexity_tier(AcuityLevel(acuity), ComorbidityBurden(burden)).value


def settled(patient: Dict[str, Any], record: Dict[str, Any]) -> Dict[str, int]:
    """Put one patient's derived labels back to what derives them, in place.

    Args:
        patient: The patient, whose burden and tier are corrected in place.
        record: Their conversations, whose complexity is corrected in place.

    Returns:
        How many corrections were made, by correction.
    """
    counted: Dict[str, int] = {}

    def took(correction: str) -> None:
        counted[correction] = counted.get(correction, 0) + 1

    burden = the_burden_of(patient.get("medical_conditions") or [])
    if patient.get("baseline_comorbidity_burden") != burden:
        patient["baseline_comorbidity_burden"] = burden
        took("burden summarising the systems the list reaches")
    if patient.get("tier") != the_tier_for(burden):
        patient["tier"] = the_tier_for(burden)
        took("tier following the burden")
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            acuity = str(segment.get("acuity") or "")
            if acuity not in THE_FOUR_ACUITIES:
                continue
            if segment.get("complexity") != the_complexity_of(acuity, burden):
                segment["complexity"] = the_complexity_of(acuity, burden)
                took("complexity following the burden and the acuity")
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Put one cohort's derived labels back to what derives them."""
    patients_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        for correction, how_many in settled(patient, seeds.get(patient["mrn_no"]) or {}).items():
            counted[correction] = counted.get(correction, 0) + how_many
    if not dry_run:
        write(DATA_DIR / patients_file, patients)
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Let every complexity follow the burden and the acuity it is computed from."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
