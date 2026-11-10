"""Give back the topical anti-inflammatory a substitution took along with the oral one.

`let_the_prescription_suit_the_body_it_is_for` takes an NSAID out of every record staging a
failing kidney, which is right: a prostaglandin-dependent kidney at a filtration of twenty loses
what is left of it to one oral course. Its pattern is the drug's name and nothing else, so it also
took **diclofenac gel 1 %, topical** -- the one anti-inflammatory that kidney can have, and the
formulation every osteoarthritis guideline puts first for exactly that reason, because almost none
of a gel reaches either organ. Its own docstring scoped it to "ibuprofen or diclofenac for a back
or a joint", and the latanoprost row in the same table reasons correctly that a topical drug
escapes a systemic bar. The guard was never written.

`let_the_drug_be_one_the_patient_can_take` states the house rule outright -- "Topical diclofenac
gel stays, because almost none of a gel reaches either organ" -- and holds the `SYSTEMIC` route
pattern that decides it. So two passes in this repo disagreed by construction, and this one keeps
the rule the repo already wrote down.

**Thirty-two visits describe a gel they no longer hold.** The prose kept the gel's strength, its
route, its regimen, its gastric caution and its monitoring, with only the drug's name swapped:

    "paracetamol gel 1 % topically three times daily for 4 weeks"
    "Apply paracetamol 1 % gel 5 g to the right knee 3-4 times daily PRN, with food to reduce
     gastrointestinal risk"
    "applying paracetamol 1 % gel to the affected knees three times daily, monitoring for any
     skin irritation"

Paracetamol has no topical formulation anywhere. EV000181 e2 keeps the argument itself --
"paracetamol gel is acceptable as topical formulation" -- a sentence that only means anything
about the drug whose name was taken out of it. Six visits still hold the real thing and prove the
house vocabulary: `('diclofenac gel', 1.0, '%', 'three times daily', '4 weeks', 'topical')` stands
thirty-one times in the corpus, and the gram-dosed shape four more, so every order this pass
restores is a row the corpus already writes.

The record also keeps its own distinction between the two routes, in its own words: "avoid
long-term **oral** NSAIDs", "avoiding **oral** NSAIDs because of his renal disease", "no
contraindication to **topical** NSAID", "therefore **systemic** NSAIDs are avoided". The sentence
the substitution left behind is the only one that does not, so it is narrowed to the oral route it
means and the topical agent is named beside it.

Three of the thirty-two argue the point against themselves, which is why a detector that skips any
record mentioning a topical NSAID misses them. PT000316 e15 stages a kidney at four, writes "no
contraindication to topical NSAID" and "avoid oral NSAIDs long-term", and then calls the gel
paracetamol. PT000483 e11 schedules a review "to assess tolerance of the topical NSAID".
EV000181 e6 records a tendinopathy "persisting despite prior topical NSAID therapy" and continues
the gel under the other drug's name.

What is left alone. Nine visits name a real diclofenac gel or a generic "topical NSAID" with no
paracetamol gel beside it, and are already correct. EV000066 e3 prescribes an ibuprofen 5 % gel,
which is a strength that exists.
The oral residue of the same substitution -- a paracetamol written at 400 mg, or capped at
ibuprofen's 1.2 g a day -- is a different repair and belongs to the pass named for it.

Usage:
    python src/sampling/let_a_topical_anti_inflammatory_keep_its_route.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}

# The corpus writes a narrow no-break space between a figure and its unit, and a non-breaking
# hyphen inside a range, so an anchor on either has to allow both.
A_GAP = r"[\s  ‑‐]*"
THE_DRUG_WITH_NO_GEL = r"[Pp]aracetamol|[Aa]cetaminophen"
THE_TOPICAL_ANTI_INFLAMMATORY = "diclofenac"

# "paracetamol gel", "paracetamol 1 % gel", "paracetamol 2 g topical gel". The amount and the word
# "topical" may sit between the name and the formulation, and only the name is replaced.
A_GEL_NAMED_FIRST = re.compile(
    r"(?P<name>" + THE_DRUG_WITH_NO_GEL + r")"
    r"(?P<tail>" + A_GAP + r"(?:\d+(?:\.\d+)?" + A_GAP + r"[%g]" + A_GAP + r")?"
    r"(?:topical" + A_GAP + r")?(?:gel|cream|ointment))")
# "topical paracetamol", where no formulation word follows to catch it above.
A_GEL_NAMED_SECOND = re.compile(
    r"(?P<head>topical" + A_GAP + r")(?P<name>" + THE_DRUG_WITH_NO_GEL + r")")

# The sentence the substitution added. It is true of an oral course and not of a gel, so it is
# narrowed rather than removed: the kidney still rules out the tablet.
THE_BAR_AS_IT_WAS = (
    "No anti-inflammatory is given: at this level of kidney function one course can take away "
    "what filtration is left, so the analgesia is paracetamol, and the family is told which "
    "over-the-counter medicines to avoid.")
THE_BAR_AS_IT_READS = (
    "No oral anti-inflammatory is given: at this level of kidney function one course can take "
    "away what filtration is left, so the systemic analgesia is paracetamol, with a topical "
    "anti-inflammatory for the joint itself, and the family is told which over-the-counter "
    "medicines to avoid.")

# Every name this pass reports a rewrite under. A cohort is written out only when one of these
# counted, so a repair added outside this tuple would be made and then thrown away.
AS_A_REWRITE_IS_REPORTED = ("a gel named for the drug that has one",
                            "a topical order the record describes",
                            "a bar narrowed to the route it means")

# Each visit whose prose describes a gel it no longer holds, with the regimen that prose states.
# The dose is read in grams where the clause gives an amount and as the 1 % strength otherwise,
# which are the corpus's own two shapes for this order.
AS_THE_GEL_IS_RESTORED: Tuple[Tuple[str, int, float, str, str, str], ...] = (
    ("PT000112", 5, 1.0, "%", "three times daily", "4 weeks"),
    ("PT000134", 2, 1.0, "%", "three times daily", "4 weeks"),
    ("PT000146", 5, 5.0, "g", "three times daily", "as needed"),
    ("PT000146", 17, 2.0, "g", "twice daily", "as needed"),
    ("PT000146", 24, 2.0, "g", "twice daily", "as needed"),
    ("PT000146", 26, 2.0, "g", "twice daily", "as needed"),
    ("PT000227", 6, 1.0, "%", "twice daily", "as needed"),
    ("PT000227", 9, 1.0, "g", "twice daily", "as needed"),
    ("PT000227", 21, 1.0, "%", "three times daily", "4 weeks"),
    ("PT000227", 28, 1.0, "%", "three times daily", "4 weeks"),
    ("PT000260", 16, 1.0, "%", "three times daily", "4 weeks"),
    ("PT000260", 18, 1.0, "%", "three times daily", "4 weeks"),
    ("PT000314", 6, 1.0, "g", "twice daily", "as needed"),
    ("PT000314", 20, 1.0, "g", "twice daily", "as needed"),
    ("PT000314", 23, 1.0, "%", "twice daily", "2 weeks"),
    ("PT000316", 15, 1.0, "%", "three times daily", "4 weeks"),
    ("PT000399", 5, 1.0, "g", "twice daily", "as needed"),
    ("PT000399", 6, 2.0, "g", "twice daily", "as needed"),
    ("PT000399", 17, 1.0, "g", "twice daily", "as needed"),
    ("PT000399", 19, 2.0, "g", "three times daily", "as needed"),
    ("PT000417", 20, 1.0, "%", "three times daily", "4 weeks"),
    ("PT000441", 10, 1.0, "%", "three times daily", "4 weeks"),
    ("PT000483", 7, 1.0, "%", "three times daily", "4 weeks"),
    ("PT000483", 11, 1.0, "%", "three times daily", "4 weeks"),
    ("EV000008", 5, 1.0, "%", "three times daily", "4 weeks"),
    ("EV000011", 4, 1.0, "%", "three times daily", "4 weeks"),
    ("EV000099", 15, 1.0, "%", "three times daily", "4 weeks"),
    ("EV000148", 24, 1.0, "%", "three times daily", "4 weeks"),
    ("EV000181", 2, 1.0, "%", "three times daily", "4 weeks"),
    ("EV000181", 6, 1.0, "%", "three times daily", "4 weeks"),
    ("EV000181", 8, 1.0, "%", "three times daily", "4 weeks"),
    ("EV000215", 2, 1.0, "%", "three times daily", "4 weeks"),
)


def every_passage_of(encounter: Dict[str, Any]) -> List[Tuple[Any, Any]]:
    """Every string in a visit's note, as the container and key that hold it.

    Args:
        encounter: The visit.

    Returns:
        One pair per string, so a caller can write a correction back in place.
    """
    found: List[Tuple[Any, Any]] = []

    def walk(held: Any) -> None:
        if isinstance(held, dict):
            for key, value in held.items():
                if isinstance(value, str):
                    found.append((held, key))
                else:
                    walk(value)
        elif isinstance(held, list):
            for position, value in enumerate(held):
                if isinstance(value, str):
                    found.append((held, position))
                else:
                    walk(value)

    walk((encounter.get("note") or {}).get("note") or {})
    return found


def as_the_case_was(name: str) -> str:
    """The topical drug's name, capitalized the way the name it replaces was.

    Args:
        name: The name as the passage wrote it.

    Returns:
        `Diclofenac` where the old name opened a sentence, `diclofenac` otherwise.
    """
    if name[:1].isupper():
        return THE_TOPICAL_ANTI_INFLAMMATORY.capitalize()
    return THE_TOPICAL_ANTI_INFLAMMATORY


def the_gel_named(encounter: Dict[str, Any]) -> int:
    """Put every gel in a visit's prose onto the drug that is made as one, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many passages changed.
    """
    changed = 0
    for container, key in every_passage_of(encounter):
        written = container[key]
        corrected = A_GEL_NAMED_FIRST.sub(
            lambda found: as_the_case_was(found.group("name")) + found.group("tail"), written)
        corrected = A_GEL_NAMED_SECOND.sub(
            lambda found: found.group("head") + as_the_case_was(found.group("name")), corrected)
        if corrected != written:
            container[key] = corrected
            changed += 1
    return changed


def as_a_topical_order_reads(dose: float, unit: str, frequency: str, duration: str
                             ) -> Dict[str, Any]:
    """The order a visit's own gel clause describes, in the shape the corpus writes it.

    Args:
        dose: The amount, in grams, or the strength as a percentage.
        unit: `g` or `%`.
        frequency: How often the clause says to apply it.
        duration: For how long.

    Returns:
        The order.
    """
    return {"drug_name": "diclofenac gel", "dosage": dose, "dosage_unit": unit,
            "frequency": frequency, "duration": duration, "route": "topical",
            "adherence_status_verified": True}


def the_topical_order_restored(encounter: Dict[str, Any], dose: float, unit: str,
                               frequency: str, duration: str) -> int:
    """Put back the topical order a visit describes but no longer holds, in place.

    Args:
        encounter: The visit, corrected in place.
        dose: The amount or strength.
        unit: `g` or `%`.
        frequency: How often.
        duration: For how long.

    Returns:
        1 if the order was added, 0 if one was already standing.
    """
    orders = encounter.setdefault("medications", [])
    if any("diclofenac" in str(order.get("drug_name") or "").lower()
           for order in orders if isinstance(order, dict)):
        return 0
    orders.append(as_a_topical_order_reads(dose, unit, frequency, duration))
    return 1


def the_bar_narrowed(encounter: Dict[str, Any]) -> int:
    """Narrow the substitution's sentence to the oral route it is true of, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        How many passages changed.
    """
    changed = 0
    for container, key in every_passage_of(encounter):
        written = container[key]
        if THE_BAR_AS_IT_WAS not in written:
            continue
        container[key] = written.replace(THE_BAR_AS_IT_WAS, THE_BAR_AS_IT_READS)
        changed += 1
    return changed


def the_rows_of(rows: Tuple[Tuple[Any, ...], ...], mrn: str,
                encounter: Dict[str, Any]) -> Tuple[Tuple[Any, ...], ...]:
    """Every hand row written for one visit of one record.

    Args:
        rows: The roster.
        mrn: Whose record.
        encounter: The visit.

    Returns:
        Those rows, with the record and the visit index dropped from each.
    """
    index = encounter["metadata"].get("event_index")
    return tuple(row[2:] for row in rows if row[0] == mrn and row[1] == index)


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> Dict[str, int]:
    """Give one record back the topical anti-inflammatory its prose describes, in place.

    Args:
        patient: The patient.
        encounters: Their visits, corrected in place.

    Returns:
        How many of each repair was made.
    """
    counted: Dict[str, int] = {}

    def count(name: str, by: int) -> None:
        if by:
            counted[name] = counted.get(name, 0) + by

    mrn = str(patient.get("mrn_no"))
    for encounter in encounters:
        for dose, unit, frequency, duration in the_rows_of(AS_THE_GEL_IS_RESTORED, mrn,
                                                           encounter):
            count(AS_A_REWRITE_IS_REPORTED[0], the_gel_named(encounter))
            count(AS_A_REWRITE_IS_REPORTED[1],
                  the_topical_order_restored(encounter, dose, unit, frequency, duration))
            count(AS_A_REWRITE_IS_REPORTED[2], the_bar_narrowed(encounter))
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Give one cohort back the gels a substitution took."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        for name, how_many in settled(patient, emr.get(patient["mrn_no"]) or []).items():
            counted[name] = counted.get(name, 0) + how_many
    if any(counted.get(name) for name in AS_A_REWRITE_IS_REPORTED) and not dry_run:
        write(DATA_DIR / emr_file, emr)
    return counted


def main() -> None:
    """Let every topical anti-inflammatory keep the route that made it safe."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
