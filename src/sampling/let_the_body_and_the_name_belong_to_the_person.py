"""
Puts five bodies back on the growth curve, and six identities back together.

**Bodies.** Five records describe a child who could not exist. A girl of fifteen is 183.2 cm,
which is above the ninety-ninth centile for an adult woman, at 55.3 kg, which puts her body mass
index at 16.5. A girl of thirteen is 181.0 cm. A boy of eight is 143.2 cm, a head taller than the
median. A boy of sixteen weighs 38.0 kg at 157.6 cm, a body mass index of 15.3, which is
starvation and is nowhere mentioned in his record. And a four-month-old is 7.5 kg at 55.5 cm, a
length two standard deviations short of a weight one above -- a body-mass index of 24 in an infant.

Each is scaled onto the curve: the heights of the three tall children come down to their median,
the sixteen-year-old's weight comes up to a body mass index of nineteen, and the infant's length
comes up to the fifty-centile for four months. The figures move everywhere they are written --
header, every visit's vitals and the prose of the notes -- and by the same factor, so the growth
a record describes across its visits is unchanged in shape.

**Identities.** Seven patients have "Informal / Quranic / Religious Education Only" and a
Christian denomination: an eighteen-year-old Catholic bricklayer, a Catholic truck driver, and a
Catholic university student reading microbiology whose education is recorded as none. Each takes
the schooling their own life implies. A Fulani girl from Guinea is recorded Roman Catholic, where
the Fulani are almost entirely Muslim. A man called Nabatanzi carries a Luganda woman's name -- the
Na- prefix is feminine. A Munyankole woman is called Aciro, which is Acholi. And two Rwandan
children live "in a rural Mossi farming household", the Mossi being Burkinabe.

Usage:
    python src/sampling/let_the_body_and_the_name_belong_to_the_person.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_the_name_and_the_faith_belong_to_the_people import renamed_throughout
from sampling.let_the_record_name_the_patient_it_belongs_to import every_string_about_the_patient

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

# What each of the five should measure, read off the growth curve for their age and sex. Every
# weight and height in the record is scaled by the ratio these imply, so the shape of the growth
# the record already describes is kept.
# Two of them have one visit each, taken in infancy, whose figures are right for the age the child
# was at the time: only the header is wrong, and scaling the visit with it would put a
# two-year-old's twelve kilograms on a one-month-old.
ONLY_THE_HEADER_IS_WRONG = frozenset({"PT000521", "PT000553"})
AS_THE_CURVE_ALLOWS: Dict[str, Tuple[Optional[float], Optional[float]]] = {
    # (metres of height, kilograms) the header should hold; `None` leaves that one alone.
    "PT000097": (164.0, 53.5),
    "PT000551": (158.5, 48.0),
    "PT000572": (129.5, 26.5),
    "PT000513": (None, 48.0),
    "EV000096": (63.5, 7.0),
    # A two-year-old at 99.9 cm and 11.4 kg is a body mass index of 11.4, which is a famine.
    "PT000189": (88.0, 12.0),
    # Twelve more whose weight-for-height is below the third centile with nothing in the record
    # that says why, two of them two-year-olds carrying a newborn's length. The one child the
    # corpus does record as malnourished, PT000292, keeps her figures: hers are the point.
    "PT000521": (87.0, 12.0),
    "PT000553": (88.0, 12.3),
    "PT000577": (102.0, 15.8),
    "EV000082": (115.0, 20.0),
    "EV000087": (54.0, 4.6),
    "EV000100": (103.5, 16.3),
    "EV000111": (95.0, 14.0),
    "EV000197": (138.0, 31.5),
    "EV000214": (74.5, 9.2),
    "EV000221": (59.0, 5.6),
    "EV000227": (51.0, 3.6),
    "EV000371": (134.0, 28.0),
}


def the_body_scaled(patient: Dict[str, Any], encounters: List[Dict[str, Any]],
                    record: Dict[str, Any]) -> int:
    """Scale one record's heights and weights onto the curve, in place.

    Args:
        patient: The patient, whose header is corrected in place.
        encounters: Their visits, whose vitals and prose are corrected in place.
        record: Their conversations, which quote the figures.

    Returns:
        How many figures moved.
    """
    wanted = AS_THE_CURVE_ALLOWS.get(patient["mrn_no"])
    if not wanted:
        return 0
    height, weight = wanted
    factors = {}
    for field, target in (("height_cm", height), ("weight_kg", weight)):
        held = patient.get(field)
        if target is not None and held:
            factors[field] = target / float(held)
    if not factors:
        return 0
    moved = 0
    said: List[Tuple[str, str]] = []
    holders = [patient] if patient["mrn_no"] in ONLY_THE_HEADER_IS_WRONG else (
        [patient] + [encounter.get("vitals") or {} for encounter in encounters])
    for holder in holders:
        for field, factor in factors.items():
            held = holder.get(field)
            if not isinstance(held, (int, float)) or not held:
                continue
            instead = round(float(held) * factor, 1)
            if instead == held:
                continue
            said.append((f"{held:g}", f"{instead:g}"))
            holder[field] = instead
            moved += 1
    if patient["mrn_no"] in ONLY_THE_HEADER_IS_WRONG:
        return moved
    # Longest first, so 55.5 is not found inside 155.5 after 5.5 has been rewritten.
    said.sort(key=lambda pair: -len(pair[0]))
    # The notes, the results and the briefs, and nothing else. A date offset of "-12.6 months" and
    # a dispatch determinant code of "26-D-12" both hold a number that looks like a weight, and
    # rewriting either corrupts something that is not a measurement at all.
    for held in ([(encounter.get("note") or {}) for encounter in encounters]
                 + [(encounter.get("lab_results") or []) for encounter in encounters]
                 + [(encounter.get("imaging_results") or []) for encounter in encounters]):
        for container, key, written in list(every_string_about_the_patient(held)):
            corrected = written
            for was, instead in said:
                corrected = re.sub(rf"(?<![\d.]){re.escape(was)}(?![\d.])", instead, corrected)
            if corrected != written:
                container[key] = corrected
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            written = segment.get("details")
            if not isinstance(written, str):
                continue
            corrected = written
            for was, instead in said:
                corrected = re.sub(rf"(?<![\d.]){re.escape(was)}(?![\d.])", instead, corrected)
            if corrected != written:
                segment["details"] = corrected
    return moved


# The schooling each of the seven lives implies, in place of a religious education that belongs to
# another faith.
AS_THEIR_LIFE_IMPLIES = {
    "PT000006": "No Formal Education",
    "PT000031": "Primary Education",
    "PT000724": "No Formal Education",
    "EV000023": "Primary Education",
    "EV000120": "Primary Education",
    "EV000375": "Primary Education",
    "EV000380": "Tertiary Education (University / Polytechnic)",
}
# The faith an ethnicity carries, where the record gave it another one.
THE_FAITH_THE_PEOPLE_HOLD = {"EV000285": "Sunni Islam"}
# A name that belongs to the other sex, or to another people.
AS_THE_NAME_SHOULD_READ = {"PT000715": ("Nabatanzi", "Ssemakula"),
                           "EV000320": ("Aciro", "Atuhaire")}
# A household described as another people's.
SOMEBODY_ELSE_S_PEOPLE = ((re.compile(r"\brural Mossi farming household\b"),
                           "rural Banyarwanda farming household"),)


def the_identity_settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]],
                         record: Dict[str, Any]) -> Dict[str, int]:
    """Put one patient's schooling, faith, name and household onto their own, in place.

    Args:
        patient: The patient, corrected in place.
        encounters: Their visits, which quote the name.
        record: Their conversations, which quote the name.

    Returns:
        A tally of what changed.
    """
    mrn = patient["mrn_no"]
    culture = patient.setdefault("sociocultural", {})
    counted: Dict[str, int] = {}

    def tally(what: str, how_many: int) -> None:
        if how_many:
            counted[what] = counted.get(what, 0) + how_many

    schooling = AS_THEIR_LIFE_IMPLIES.get(mrn)
    if schooling and culture.get("education_level") != schooling:
        culture["education_level"] = schooling
        tally("a religious education belonging to another faith", 1)
    faith = THE_FAITH_THE_PEOPLE_HOLD.get(mrn)
    if faith and culture.get("religion") != faith:
        culture["religion"] = faith
        tally("a faith the patient's people do not hold", 1)
    household = str(culture.get("household_structure") or "")
    for pattern, instead in SOMEBODY_ELSE_S_PEOPLE:
        settled = pattern.sub(instead, household)
        if settled != household:
            culture["household_structure"] = settled
            tally("a household described as another people's", 1)
            household = settled
    naming = AS_THE_NAME_SHOULD_READ.get(mrn)
    if naming and naming[0] in str(patient.get("name") or ""):
        was, instead = naming
        patient["name"] = str(patient["name"]).replace(was, instead)
        tally("a name belonging to the other sex or another people",
              1 + sum(renamed_throughout(held, was, instead) for held in (encounters, record)))
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Put one cohort's bodies on the curve and its identities back together."""
    patients_file, emr_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        encounters = emr.get(patient["mrn_no"]) or []
        record = seeds.get(patient["mrn_no"]) or {}
        moved = the_body_scaled(patient, encounters, record)
        if moved:
            counted["a height or a weight put back on the curve"] = counted.get(
                "a height or a weight put back on the curve", 0) + moved
        for name, how_many in the_identity_settled(patient, encounters, record).items():
            counted[name] = counted.get(name, 0) + how_many
    if counted and not dry_run:
        for path, held in ((patients_file, patients), (emr_file, emr), (seed_file, seeds)):
            write(DATA_DIR / path, held)
    return counted


def main() -> None:
    """Let the body and the name belong to the person."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
