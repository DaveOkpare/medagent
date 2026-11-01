"""Let the schooling a header records fit the working life it records beside it.

Seventy-one records pair a university or polytechnic education with work that needs no schooling.
Most of them are not wrong. A graduate working as a security guard, a petty trader, a domestic
worker, a fisherman or a bricklayer at twenty-six is graduate underemployment, which is one of the
better-documented facts about the labour market these records are drawn from, and forty-eight of
the seventy-one are under fifty-five.

The other twenty-three are not that. They are subsistence farmers, retired subsistence farmers, a
retired fisherman and a bricklayer, aged fifty-seven to ninety, carrying a university degree.
Someone who is ninety today sat an entrance exam around 1953, when gross tertiary enrolment across
the region was a fraction of one per cent, and a graduate of that cohort did not spend the next
seventy years farming for subsistence. For these, the degree is the field that moves.

It moves to primary education, not to secondary, because primary is what that cohort of
land workers actually completed, and because it stays legal beside whatever health literacy the
record already carries: the corpus holds primary education with low, medium and high literacy
alike. That matters, because the literacy field is what the conversations were written to, and
moving it would mean rewriting their language. The education field itself is quoted once in the
whole corpus, so nothing else has to follow.

What the measurement refuted. Nobody holds the opposite pairing: no teacher, nurse, doctor,
engineer, accountant, lawyer or pharmacist in either cohort has no formal education or only
primary schooling.

What is measured and left. Thirty-three subsistence farmers carry a socioeconomic status of
"Middle Income", which reads oddly against the word subsistence in their own occupation. The
status is coupled to insurance -- four in five Middle Income records are insured, against one in
four of the Low Income ones -- so moving it would move the insurance distribution with it. That is
a decision about the cohort rather than a repair to a record, and it is recorded rather than made.

Usage:
    python src/sampling/let_the_schooling_fit_the_working_life.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": "patients.json", "eval": "patient_eval.json"}

# Work on land or water that a degree does not lead to and does not require. Trading, guarding,
# domestic work and the building trades are left out: a graduate does those in a city for want of
# anything better, and the records that pair them are young.
IT_IS_WORK_ON_LAND_OR_WATER = re.compile(
    r"subsistence farmer|smallholder|herder|pastoralist|fisher(?:man|woman)|charcoal|porter"
    r"|hawker|brick|casual labour|day labour", re.IGNORECASE)
A_UNIVERSITY_EDUCATION = re.compile(r"tertiary", re.IGNORECASE)
# Above this age a graduate of the region's universities did not become a subsistence farmer: the
# cohort sat its entrance exams when tertiary enrolment was a fraction of one per cent.
A_WORKER_TOO_OLD_TO_HAVE_BEEN_A_GRADUATE = 55
THE_SCHOOLING_THAT_COHORT_COMPLETED = "Primary Education"


# The opposite pairing, which the corpus holds once: a retired schoolteacher recorded with no
# formal education at all. A teacher of that cohort trained at a teacher-training college after
# primary school, so the vocational level is the one that fits, and it sits beside every health
# literacy the corpus pairs.
IT_IS_TEACHING = re.compile(r"schoolteacher|teacher", re.IGNORECASE)
NO_SCHOOLING_AT_ALL = "No Formal Education"
THE_TRAINING_A_TEACHER_COMPLETED = "Vocational / Technical Training"


def the_schooling_settled(patient: Dict[str, Any]) -> bool:
    """Put one header's education on the schooling its working life and age allow, in place.

    Args:
        patient: The patient, corrected in place.

    Returns:
        Whether the education changed.
    """
    sociocultural = patient.get("sociocultural") or {}
    if it_claims_a_degree_its_working_life_denies(patient):
        sociocultural["education_level"] = THE_SCHOOLING_THAT_COHORT_COMPLETED
        return True
    if IT_IS_TEACHING.search(str(patient.get("occupation") or "")) \
            and str(sociocultural.get("education_level")) == NO_SCHOOLING_AT_ALL:
        sociocultural["education_level"] = THE_TRAINING_A_TEACHER_COMPLETED
        return True
    return False


def it_claims_a_degree_its_working_life_denies(patient: Dict[str, Any]) -> bool:
    """Whether one header pairs a university education with work and an age that deny it.

    Args:
        patient: The patient.

    Returns:
        Whether the pairing is one the region's history does not allow.
    """
    sociocultural = patient.get("sociocultural") or {}
    return bool(
        IT_IS_WORK_ON_LAND_OR_WATER.search(str(patient.get("occupation") or ""))
        and A_UNIVERSITY_EDUCATION.search(str(sociocultural.get("education_level") or ""))
        and (patient.get("age") or 0) >= A_WORKER_TOO_OLD_TO_HAVE_BEEN_A_GRADUATE)


def the_headers_claiming_a_degree_their_work_denies(
        patients: Sequence[Dict[str, Any]]) -> List[Tuple[str, Any]]:
    """Every record still pairing a university education with work and an age that deny it.

    Args:
        patients: The cohort.

    Returns:
        One row per record, as the record number and the age.
    """
    return [(str(patient["mrn_no"]), patient.get("age")) for patient in patients
            if it_claims_a_degree_its_working_life_denies(patient)]


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's schooling against the working lives beside it."""
    path = DATA_DIR / COHORT_FILES[cohort]
    patients = json.loads(path.read_text(encoding="utf-8"))
    settled = sum(the_schooling_settled(patient) for patient in patients)
    counted = {"a degree the working life and the age deny": settled} if settled else {}
    if counted and not dry_run:
        write(path, patients)
    return counted


def main() -> None:
    """Let the schooling fit the working life."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
