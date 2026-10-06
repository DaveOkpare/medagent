"""
Corrects the three findings a clinical review of the corpus confirmed.

A stroke that changes sides. PT000058's record codes a left hemispheric infarct and reasons from it
correctly at the latest visit: a left hemisphere lesion weakens the right side, and the expressive
dysphasia recorded beside it is a left hemisphere sign. An earlier visit and two conversations say
the weakness is on the left, which is the one side it cannot be on. The hemisphere is what the
imaging saw, so the weakness follows it.

A burns admission nothing afterwards mentions. PT000099 is admitted with burns over thirty per cent
of her body, and a week later attends three routine reviews -- hypertension, diabetes, lipids --
that do not mention it. A week after burns like that nobody is at a routine lipid review, so the
reviews are moved to before the admission, where a stable patient's routine reviews belong.

An occupation from the wrong country. One Rwandan patient rides an okada, which is what a commercial
motorcycle is called in Nigeria. In Rwanda it is a moto.

Usage:
    python src/sampling/correct_what_the_review_found.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
PATIENT_FILE = DATA_DIR / "patients.json"
EMR_FILE = DATA_DIR / "emr.json"
SEED_FILE = DATA_DIR / "session_seeds.json"

# The patient whose weakness is recorded on the side their own imaging rules out, and the visits and
# conversations that say so. The latest visit already reasons correctly and is left alone.
A_STROKE_ON_THE_WRONG_SIDE = "PT000058"
THE_WEAK_SIDE_MISWRITTEN = re.compile(r"\bleft(?=\s+(?:hemiparesis|hemiplegia|sided weakness))", re.I)
THE_SIDE_IT_IS_ON = "Right"

# The patient admitted with major burns, the routine reviews that follow the admission without
# mentioning it, and where they belong instead: before it, with the conversation that discussed one.
A_BURNS_ADMISSION_IGNORED = "PT000099"
THE_REVIEWS_THAT_FOLLOWED = (3, 4, 5)
WHERE_A_ROUTINE_REVIEW_BELONGS = "-35 days"
THE_CONVERSATION_ABOUT_A_REVIEW = ("S-011", "-30 days")

# An occupation named in another country's words, and the word for it where the patient lives.
AN_OCCUPATION_FROM_ELSEWHERE = {
    "PT000024": ("Commercial motorcycle rider (Okada)", "Commercial motorcycle taxi rider (moto)"),
}


def _side_corrected(text: str) -> str:
    """One passage with the weakness put on the side the lesion puts it."""
    def _as_written(match: re.Match) -> str:
        return THE_SIDE_IT_IS_ON if match.group(0)[0].isupper() else THE_SIDE_IT_IS_ON.lower()

    return THE_WEAK_SIDE_MISWRITTEN.sub(_as_written, text)


def _notes_of(encounter: Dict[str, Any]) -> Dict[str, Any]:
    """The written note's sections, which is where a side is described in prose."""
    return (encounter.get("note") or {}).get("note") or {}


def sides_corrected(encounters: List[Dict[str, Any]], seed: Dict[str, Any]) -> int:
    """Put the weakness on the side the lesion puts it, in place.

    Args:
        encounters: The patient's visits.
        seed: The patient's conversations.

    Returns:
        How many passages were corrected.
    """
    corrected = 0
    for encounter in encounters:
        for section, written in _notes_of(encounter).items():
            if isinstance(written, str) and (settled := _side_corrected(written)) != written:
                _notes_of(encounter)[section] = settled
                corrected += 1
    for segment in _segments_of(seed):
        written = str(segment.get("details") or "")
        if (settled := _side_corrected(written)) != written:
            segment["details"] = settled
            corrected += 1
    return corrected


def _segments_of(seed: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    """Every conversation in one patient's seed."""
    for session in seed.get("sessions") or []:
        yield from session.get("segments") or []


def reviews_moved_before_the_admission(encounters: List[Dict[str, Any]], seed: Dict[str, Any]) -> int:
    """Put the routine reviews that followed a burns admission before it instead, in place.

    Args:
        encounters: The patient's visits.
        seed: The patient's conversations.

    Returns:
        How many visits were moved.
    """
    moved = 0
    for encounter in encounters:
        if encounter["metadata"].get("event_index") in THE_REVIEWS_THAT_FOLLOWED:
            encounter["metadata"]["date_offset"] = WHERE_A_ROUTINE_REVIEW_BELONGS
            moved += 1
    wanted, when = THE_CONVERSATION_ABOUT_A_REVIEW
    for session in seed.get("sessions") or []:
        if session.get("session_id") == wanted:
            session["date_offset"] = when
    return moved


def occupations_put_in_their_country(patients: List[Dict[str, Any]]) -> int:
    """Give an occupation the word for it in the country the patient lives in, in place.

    Args:
        patients: Every patient.

    Returns:
        How many occupations were renamed.
    """
    renamed = 0
    for patient in patients:
        elsewhere = AN_OCCUPATION_FROM_ELSEWHERE.get(patient.get("mrn_no"))
        if elsewhere and patient.get("occupation") == elsewhere[0]:
            patient["occupation"] = elsewhere[1]
            renamed += 1
    return renamed


def _corpus() -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    """The patients, their visits and their conversations."""
    return (json.loads(PATIENT_FILE.read_text(encoding="utf-8")),
            json.loads(EMR_FILE.read_text(encoding="utf-8")),
            json.loads(SEED_FILE.read_text(encoding="utf-8")))


def main() -> None:
    """Correct every finding the review confirmed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    patients, emr, seeds = _corpus()
    report = {
        "stroke passages corrected": sides_corrected(
            emr.get(A_STROKE_ON_THE_WRONG_SIDE) or [], seeds.get(A_STROKE_ON_THE_WRONG_SIDE) or {}),
        "reviews moved before the admission": reviews_moved_before_the_admission(
            emr.get(A_BURNS_ADMISSION_IGNORED) or [], seeds.get(A_BURNS_ADMISSION_IGNORED) or {}),
        "occupations renamed": occupations_put_in_their_country(patients),
    }
    if not arguments.dry_run:
        write(PATIENT_FILE, patients)
        write(EMR_FILE, emr)
        write(SEED_FILE, seeds)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
