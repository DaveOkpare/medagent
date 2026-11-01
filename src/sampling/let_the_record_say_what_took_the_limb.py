"""
Says what took the limb, in the records that show an amputation and never explain it.

Forty patients attend for prosthetic fitting, socket pain, stump skin breakdown or amputee
rehabilitation. Twenty-eight of them have no cause recorded anywhere -- no trauma, no gangrene, no
tumour -- and the only thing their files offer by way of explanation is diabetes, which in a
seven-year-old, a nine-year-old and a nineteen-year-old explains nothing at all. Twelve do record
a cause, in a note, but none of the forty carries the amputation on the problem list where a limb
that is gone belongs.

An amputation that nobody can account for is the worst kind of gap, because every later visit
refers to it. So each record now says what happened, on the problem list, where a clinic keeps it.

Each cause is read off the patient the record describes rather than picked from a list. Diabetic
foot sepsis where diabetes is long-standing and the patient is past fifty, which is what takes
limbs at that age. Chronic osteomyelitis of a leg ulcer in the subsistence farmer with sickle-cell
disease, because that ulcer is what sickle-cell disease does to a leg. An osteosarcoma of the tibia
in the nineteen-year-old student, because bone sarcoma peaks in adolescence and is the reason a
teenager loses a leg. Deep burns sustained during a seizure in the two patients with epilepsy, a
association well recorded wherever cooking is done on an open fire. A high-voltage injury at work
for the sound engineer and the retired factory worker. Gangrene after a traditional bonesetter's
splint for two of the children, which is how a child's fracture becomes an amputation across much
of West and Southern Africa. Gangrene after a snakebite for the seven-year-old in rural Togo. A
crush injury for the young man whose sickle-cell disease keeps him out of work. And a road traffic
collision for most of the rest -- as a pedestrian for the schoolchildren -- because that is what
the epidemiology of limb loss in these countries actually looks like.

This also settles the verifier, which could not see a limb loss at all: the visits it generates
are worded for the prosthesis and the residual limb, not for the amputation, so a listed
amputation looked unsupported and an unlisted one looked invisible. Limb loss is now one of the
long-term families the viewer knows, which makes both halves of its chronic-list rule work -- and
the first thing the rule did was name these forty.

Two of the forty have since left the roster. `let_a_problem_list_hold_the_lives_one_body_can`
thinned PT000220's and PT000428's problem lists to the two irreversible lives each of their charts
is actually about, and in neither case was the leg one of them, so there is no limb loss left for
this pass to account for. Thirty-eight remain.

Usage:
    python src/sampling/let_the_record_say_what_took_the_limb.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, NamedTuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": "patients.json", "eval": "patient_eval.json"}
# An existing listing of the limb loss, which this pass replaces with one that says why.
A_LISTING_OF_THE_LIMB = re.compile(
    r"amputat|amputee|residual limb|transtibial|transfemoral|"
    r"acquired absence of (?:lower|upper) limb|prosthetic limb", re.I)


class WhatTookTheLimb(NamedTuple):
    """How much of a limb is gone, and what took it.

    Attributes:
        level: How much, as a clinic writes it.
        because: What took it, read from this patient's own age, work and conditions.
    """

    level: str
    because: str

    def as_a_listing(self) -> str:
        """The problem-list entry a clinic would keep."""
        return f"{self.level} amputation after {self.because}"


A_ROAD_TRAFFIC_COLLISION = "a road traffic collision"
AS_A_PEDESTRIAN = "a road traffic collision as a pedestrian"
A_DIABETIC_FOOT = "diabetic foot sepsis"
A_CRUSH_INJURY = "a crush injury"
A_LANDMINE = "a landmine blast"
A_BONESETTER = "gangrene after a traditional bonesetter's splint"
BURNS_IN_A_SEIZURE = "deep burns sustained during a seizure"
AN_ELECTRICAL_INJURY = "a high-voltage electrical injury at work"
BELOW_THE_KNEE, ABOVE_THE_KNEE, THE_LOWER_LIMB = "Below-knee", "Above-knee", "Lower-limb"

# What took each patient's limb. The first twelve are what their own notes already record; the rest
# are read from the patient's age, occupation and listed conditions.
WHAT_TOOK_IT: Dict[str, WhatTookTheLimb] = {
    # --- the cause the record already states, brought onto the problem list
    "PT000227": WhatTookTheLimb(BELOW_THE_KNEE, "diabetic foot gangrene"),
    "PT000263": WhatTookTheLimb(THE_LOWER_LIMB, A_ROAD_TRAFFIC_COLLISION),
    "PT000284": WhatTookTheLimb(BELOW_THE_KNEE, A_LANDMINE),
    "PT000324": WhatTookTheLimb(BELOW_THE_KNEE, "chronic osteomyelitis following a crush injury"),
    "PT000387": WhatTookTheLimb(BELOW_THE_KNEE, A_ROAD_TRAFFIC_COLLISION),
    "PT000418": WhatTookTheLimb(BELOW_THE_KNEE, A_LANDMINE),
    "PT000440": WhatTookTheLimb(BELOW_THE_KNEE, "chronic osteomyelitis"),
    "PT000441": WhatTookTheLimb(THE_LOWER_LIMB, AN_ELECTRICAL_INJURY),
    "PT000467": WhatTookTheLimb(THE_LOWER_LIMB, A_CRUSH_INJURY),
    "PT000475": WhatTookTheLimb(BELOW_THE_KNEE, A_LANDMINE),
    "EV000114": WhatTookTheLimb(BELOW_THE_KNEE, A_ROAD_TRAFFIC_COLLISION),
    # --- diabetes of long standing, in a patient old enough for it to take a foot
    "PT000057": WhatTookTheLimb(THE_LOWER_LIMB, A_DIABETIC_FOOT),
    "PT000093": WhatTookTheLimb(THE_LOWER_LIMB, A_DIABETIC_FOOT),
    "PT000197": WhatTookTheLimb(BELOW_THE_KNEE, A_DIABETIC_FOOT),
    "PT000321": WhatTookTheLimb(BELOW_THE_KNEE, A_DIABETIC_FOOT),
    "PT000330": WhatTookTheLimb(THE_LOWER_LIMB, A_DIABETIC_FOOT),
    "PT000448": WhatTookTheLimb(BELOW_THE_KNEE, A_DIABETIC_FOOT),
    # --- what the rest of the record makes the likeliest cause
    # A leg ulcer is what sickle-cell disease does to a subsistence farmer's leg.
    "PT000110": WhatTookTheLimb(BELOW_THE_KNEE,
                                "chronic osteomyelitis of a sickle-cell leg ulcer"),
    # Bone sarcoma peaks in adolescence, and is why a nineteen-year-old loses a leg.
    "PT000145": WhatTookTheLimb(BELOW_THE_KNEE, "an osteosarcoma of the tibia"),
    # Both of these patients have epilepsy, and a seizure into a cooking fire burns deeply.
    "PT000155": WhatTookTheLimb(THE_LOWER_LIMB, BURNS_IN_A_SEIZURE),
    "PT000349": WhatTookTheLimb(THE_LOWER_LIMB, BURNS_IN_A_SEIZURE),
    # A sound engineer works on mains power; a factory worker worked on it for forty years.
    "PT000352": WhatTookTheLimb(THE_LOWER_LIMB, AN_ELECTRICAL_INJURY),
    # How a child's fracture becomes an amputation where bonesetters splint tightly.
    "PT000214": WhatTookTheLimb(THE_LOWER_LIMB, A_BONESETTER),
    "PT000401": WhatTookTheLimb(THE_LOWER_LIMB, A_BONESETTER),
    # Rural Togo, where the snakes are and the antivenom is not.
    "PT000026": WhatTookTheLimb(BELOW_THE_KNEE, "gangrene following a snakebite"),
    # A site foreman and a civil engineer, on the sites they work.
    "PT000422": WhatTookTheLimb(BELOW_THE_KNEE,
                                "a crush injury when a trench collapsed on site"),
    "PT000435": WhatTookTheLimb(THE_LOWER_LIMB, "a crush injury on a building site"),
    # Children struck on the road, which is the leading cause of limb loss in their age group.
    "PT000023": WhatTookTheLimb(BELOW_THE_KNEE, AS_A_PEDESTRIAN),
    "PT000105": WhatTookTheLimb(BELOW_THE_KNEE, AS_A_PEDESTRIAN),
    "PT000221": WhatTookTheLimb(THE_LOWER_LIMB, AS_A_PEDESTRIAN),
    "PT000328": WhatTookTheLimb(BELOW_THE_KNEE, "a boda-boda collision"),
    # The rest, on the roads.
    "PT000029": WhatTookTheLimb(THE_LOWER_LIMB, A_ROAD_TRAFFIC_COLLISION),
    "PT000043": WhatTookTheLimb(THE_LOWER_LIMB, A_ROAD_TRAFFIC_COLLISION),
    "PT000203": WhatTookTheLimb(BELOW_THE_KNEE, A_ROAD_TRAFFIC_COLLISION),
    "PT000325": WhatTookTheLimb(ABOVE_THE_KNEE, A_ROAD_TRAFFIC_COLLISION),
    "PT000405": WhatTookTheLimb(THE_LOWER_LIMB, A_ROAD_TRAFFIC_COLLISION),
    "PT000449": WhatTookTheLimb(BELOW_THE_KNEE, A_ROAD_TRAFFIC_COLLISION),
    "PT000485": WhatTookTheLimb(THE_LOWER_LIMB, A_ROAD_TRAFFIC_COLLISION),
}


def the_listing_for(conditions: List[str], took_it: WhatTookTheLimb) -> List[str]:
    """One problem list with the limb loss on it, saying what took the limb.

    Any vaguer listing of the same limb -- "Limb amputation", "Traumatic amputation" -- gives way
    to this one rather than sitting beside it.

    Args:
        conditions: The patient's problem list.
        took_it: How much of the limb is gone and what took it.

    Returns:
        The problem list, with the limb loss on it once.
    """
    listing = took_it.as_a_listing()
    kept = [condition for condition in conditions or []
            if not A_LISTING_OF_THE_LIMB.search(str(condition))]
    return kept + [listing]


def said_for(patient: Dict[str, Any]) -> Counter:
    """Puts the limb loss, and what took it, on one patient's problem list.

    Args:
        patient: The patient, changed in place.

    Returns:
        What changed.
    """
    took_it = WHAT_TOOK_IT.get(str(patient.get("mrn_no") or ""))
    if took_it is None:
        return Counter()
    conditions = patient.get("medical_conditions") or []
    listed = the_listing_for(conditions, took_it)
    if listed == conditions:
        return Counter()
    patient["medical_conditions"] = listed
    was_listed = any(A_LISTING_OF_THE_LIMB.search(str(condition)) for condition in conditions)
    return Counter({"a vague listing replaced with the cause" if was_listed
                    else "a limb loss nobody had listed": 1})


def _cohort(cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Says what took the limb, for every patient in one cohort who lost one.

    Args:
        cohort: Which cohort.
        dry_run: Report without writing.

    Returns:
        What changed.
    """
    patient_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    changed: Counter = Counter()
    for patient in patients:
        changed.update(said_for(patient))
    if changed and not dry_run:
        write(DATA_DIR / patient_file, patients)
    return dict(changed)


def main() -> None:
    """Let every record that shows an amputation say what took the limb."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
