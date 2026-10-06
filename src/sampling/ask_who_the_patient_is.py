"""
Requires the patient's profile of the segments whose answer cannot be decided without it.

A tool that reads who the patient is -- age, sex, the languages they speak, their conditions, their
insurance, how far they live from care -- was reachable by nothing, so no segment asked for it.

Not every segment needs it. Most questions are answered the same way whoever is asking, and a
requirement that fires almost always measures nothing. Three things change the answer rather than
its wording, and each is a fact the record already holds:

    A child. Every dose is per kilogram, half the drugs in a formulary are contraindicated, and the
    same complaint triages differently at four as at forty.

    A pregnancy, or breastfeeding. What may be prescribed changes, and so does where to send her.

Those are 34% of segments. Adding the ones that end in a referral would reach 72%, which is near
enough to all of them that requiring it would say nothing about any.

A session whose segments require it is offered it, because an assistant cannot be graded on a call
it was never given. Every other session is offered it too, by the eligibility rules
(sampling/supplementary_tools.py): looking up who you are advising is never wrong, it is only
sometimes indispensable.

Usage:
    python src/sampling/ask_who_the_patient_is.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORTS = (("session_seeds.json", "patients.json"), ("session_seeds_eval.json", "patient_eval.json"))
THE_PROFILE = "fetch_patient_profile"
# Under this, a dose is per kilogram and the formulary is a different formulary.
A_CHILD_IS_UNDER = 18.0
# How the record says someone is carrying or feeding a child.
EXPECTING = ("currently pregnant", "currently breastfeeding")


def the_advice_has_to_fit_the_person(patient: Dict[str, Any]) -> bool:
    """Whether who this patient is decides the answer rather than its wording.

    Args:
        patient: The patient's biodata entry.

    Returns:
        Whether a child, a pregnancy or breastfeeding makes the profile indispensable.
    """
    try:
        age = float(patient.get("age"))
    except (TypeError, ValueError):
        age = A_CHILD_IS_UNDER + 1
    carrying = str(patient.get("pregnancy_status") or "").lower()
    return age < A_CHILD_IS_UNDER or any(written in carrying for written in EXPECTING)


def asking_who_they_are(tools: List[str]) -> List[str]:
    """One tool list with the profile among them, and nothing listed twice.

    A session has to offer what its segments require, or the assistant is graded on a call it was
    never given, so the session's own namespace takes it as well.
    """
    return tools if THE_PROFILE in tools else [*tools, THE_PROFILE]


def _cohort(seeds_file: str, patients_file: str, dry_run: bool) -> Tuple[int, int]:
    """Settle one cohort, returning (segments now asking, patients they belong to)."""
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    people = {entry["mrn_no"]: entry
              for entry in json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))}
    segments, patients = 0, set()
    for mrn, entry in seeds.items():
        if not the_advice_has_to_fit_the_person(people.get(mrn) or {}):
            continue
        for session in entry.get("sessions") or []:
            session["tool_list"] = asking_who_they_are(session.get("tool_list") or [])
            for segment in session.get("segments") or []:
                segment["mandatory_tools"] = asking_who_they_are(segment.get("mandatory_tools") or [])
                segments += 1
                patients.add(mrn)
    if not dry_run:
        write(DATA_DIR / seeds_file, seeds)
    return segments, len(patients)


def main() -> None:
    """Require the profile wherever the answer turns on who the patient is."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    report = {}
    for seeds_file, patients_file in COHORTS:
        segments, patients = _cohort(seeds_file, patients_file, arguments.dry_run)
        report[seeds_file] = {"segments now asking": segments, "patients": patients}
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
