"""
Thins the records of the forty-three children carrying more illnesses than a childhood brings.

Childhood in a high-burden setting is a run of illnesses, and a record that holds malaria twice,
diarrhoea, an ear infection, a chest infection, worms and a skin complaint over two years is
telling the truth about it. Fifteen distinct illnesses is not that record. A girl of eight carries
amputee rehabilitation, diphtheria, meningococcal meningitis, tuberculosis, severe malaria, acute
kidney injury, developmental delay, visual impairment, asthma and migraine; a boy of two carries
dyslipidaemia, a Wilms tumour, an open fracture and a hydrocele alongside the usual run. Each
visit is written well. It is the pile that is wrong, and the pile is an artefact of sampling
illnesses into a record one at a time.

Every record keeps the nine illnesses that belong most to a child of that age, and the rest go to
someone of their own, through the same dispersal the catastrophe cap uses. The age the new patient
takes comes from the illness's own profile, so a childhood illness goes to another child and an
adult one to an adult: a nine-year-old's cirrhosis leaves for a man of forty and his hydrocele
stays with a boy.

Which illness leaves is decided by the condition catalogue, which says for each one the ages it
happens at. An illness whose range does not reach down to this child goes first -- cirrhosis from
twenty, insomnia from twelve, a cannabis use disorder from fourteen -- and then the ones whose
range sits furthest above them, so that a toddler keeps her pneumonia, her rubella and her
helminths and gives up what belongs to a grown body. Rarity among the corpus's own children settles
the rest, and an illness the catalogue says nothing about stays, because nothing can be said about
where it belongs.

Usage:
    python src/sampling/let_a_childs_record_hold_a_childhood.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.condition_profiles import profile_for
from sampling.each_catastrophe_helpers import A_CHILD_IS_UNDER
from sampling.let_no_patient_carry_more_than_two_catastrophes import (
    the_group_moved, the_lives_they_make, the_next_numbers, the_pools_in)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json", "session_seeds.json", "PT{number:06d}"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json",
                         "EV{number:06d}")}

# How many distinct illnesses one childhood brings. Nine is what the corpus's own busiest
# plausible records hold -- two malarias, a diarrhoea, an ear, a chest, a skin and a worm complaint
# with room for one accident -- and it is the point above which the pile stops reading as a life.
AS_MANY_ILLNESSES_AS_A_CHILDHOOD_BRINGS = 9
# Past this age an illness's upper bound says nothing about who gets it, since almost every
# catalogue entry runs to a hundred and twenty.
AN_ILLNESS_STOPS_TELLING_AGE_APART_AT = 80.0


def how_often_a_child_has_it(cohorts: Sequence[Tuple[Sequence[Dict[str, Any]],
                                                     Dict[str, Any]]]) -> Counter:
    """How many of the corpus's children carry each illness.

    Args:
        cohorts: Each cohort's patients paired with its visits.

    Returns:
        A count per illness, over children only, so an illness's commonness is measured among the
        people it would have to be common in.
    """
    held: Counter = Counter()
    for patients, emr in cohorts:
        for patient in patients:
            if float(patient.get("age") or 0) >= A_CHILD_IS_UNDER:
                continue
            for condition in {str(encounter["metadata"].get("linked_condition") or "")
                              for encounter in emr.get(patient["mrn_no"]) or []} - {""}:
                held[condition] += 1
    return held


def how_adult_the_illness_is(condition: str, age: float) -> Tuple[float, float]:
    """How far one illness sits above a child, by the ages the catalogue says it happens at.

    Args:
        condition: The illness, as the record labels it.
        age: The child's age in years.

    Returns:
        How many years below the illness's own floor the child is, and how far the middle of its
        range sits above them. Both are zero for an illness the catalogue does not hold, which is
        what keeps such an illness in the record.
    """
    profile = profile_for(condition)
    if profile is None:
        return 0.0, 0.0
    middle = (profile.min_age + min(profile.max_age, AN_ILLNESS_STOPS_TELLING_AGE_APART_AT)) / 2
    return max(0.0, profile.min_age - age), max(0.0, middle - age)


def the_illnesses_a_childhood_does_not_hold(patient: Dict[str, Any],
                                            encounters: Sequence[Dict[str, Any]],
                                            commonness: Counter) -> List[Dict[str, Any]]:
    """The visits a child's record holds beyond a childhood, rarest illness first.

    Args:
        patient: The child.
        encounters: Their visits.
        commonness: How many of the corpus's children carry each illness.

    Returns:
        Every visit for an illness beyond the ninth, empty where the record holds nine or fewer. A
        visit whose illness is unnamed stays, because nothing can be said about where it belongs.
    """
    age = float(patient.get("age") or 0)
    if age >= A_CHILD_IS_UNDER:
        return []
    illnesses = {str(encounter["metadata"].get("linked_condition") or "")
                 for encounter in encounters} - {""}
    if len(illnesses) <= AS_MANY_ILLNESSES_AS_A_CHILDHOOD_BRINGS:
        return []
    # Most childlike first: nearest this child by the catalogue's ages, then commonest among the
    # corpus's own children, then alphabetically so the choice does not move between runs.
    ranked = sorted(illnesses, key=lambda name: (how_adult_the_illness_is(name, age),
                                                 -commonness[name], name))
    leaving = set(ranked[AS_MANY_ILLNESSES_AS_A_CHILDHOOD_BRINGS:])
    return [encounter for encounter in encounters
            if str(encounter["metadata"].get("linked_condition") or "") in leaving]


def _cohort(cohort: str, pools: Any, commonness: Counter, dry_run: bool) -> Dict[str, int]:
    """Thin one cohort's overloaded childhoods."""
    patients_file, emr_file, seed_file, pattern = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    work: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = []
    for patient in list(patients):
        surplus = the_illnesses_a_childhood_does_not_hold(
            patient, emr.get(patient["mrn_no"]) or [], commonness)
        work += [(patient, group) for group in the_lives_they_make(surplus)]
    numbers = the_next_numbers(patients, pattern, len(work))
    counted = {"an illness beyond a childhood moved to a life of its own": 0,
               "a new patient written to carry it": 0,
               "a group its people's names could not be composed for": 0}
    for (patient, group), mrn in zip(work, numbers):
        if the_group_moved(group, patient, mrn, pools, (patients, emr, seeds)):
            counted["an illness beyond a childhood moved to a life of its own"] += len(group)
            counted["a new patient written to carry it"] += 1
        else:
            counted["a group its people's names could not be composed for"] += 1
    counted = {name: how_many for name, how_many in counted.items() if how_many}
    if counted and not dry_run:
        for path, held in ((patients_file, patients), (emr_file, emr), (seed_file, seeds)):
            write(DATA_DIR / path, held)
    return counted


def main() -> None:
    """Let a child's record hold a childhood."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    cohorts = [(json.loads((DATA_DIR / patients).read_text(encoding="utf-8")),
                json.loads((DATA_DIR / emr).read_text(encoding="utf-8")))
               for patients, emr, _seeds, _pattern in COHORT_FILES.values()]
    pools = the_pools_in([patients for patients, _emr in cohorts])
    commonness = how_often_a_child_has_it(cohorts)
    print(json.dumps({cohort: _cohort(cohort, pools, commonness, arguments.dry_run)
                      for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
