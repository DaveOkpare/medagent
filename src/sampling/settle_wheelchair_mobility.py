"""
Stops the patients with complete paraplegia walking.

Ten patients have a record that establishes complete paraplegia at T10 -- no motor function in the
lower limbs, a wheelchair, clean intermittent self-catheterisation, a spasticity regimen -- and then
describes them walking. A forty-six-year-old with complete T10 paraplegia "walks 30-45 minutes most
days, including during travel layovers". An eight-year-old with a sacral pressure ulcer is discharged
"ambulatory without assistance". A fifteen-year-old's neurological examination reads "gait steady". An
eighty-two-year-old wheelchair user acquires Parkinson's disease and a shuffling gait with it.

Each of these records is internally certain about the paralysis and careless about the mobility, so
the mobility is what moves. A ward round records a transfer rather than a walk, an exercise plan
records wheelchair propulsion, a neurological examination records the baseline deficit rather than a
normal gait, and the Parkinson's is diagnosed on the signs a seated patient shows -- rigidity,
bradykinesia, postural instability -- rather than on the walk. The paralysis, its level, the bladder
regimen and what each visit was for are all left exactly as they are.

Usage:
    python src/sampling/settle_wheelchair_mobility.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.corpus_files import write

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

# A record that says one of these has settled the question: the legs do not work, and the chair is how
# the patient moves. Anything else in it that describes walking is the careless half of the record.
CANNOT_WALK = re.compile(r"complete\s+(?:[\w‐-―-]+\s+){0,2}(?:parapleg|quadripleg|tetrapleg)"
                         r"|(?:parapleg|quadripleg|tetrapleg)\w*\s+\(complete"
                         r"|legs remain paralysed|no motor function in the lower limbs"
                         r"|lower[‐-―-]?limb paralysis", re.I)
# The corpus writes hyphens typographically, so every pattern that spans one has to accept them.
HYPHEN = r"[\s‐-―-]"

# What the record says, and what a wheelchair user's record says instead. Ordered: the longer phrasing
# has to be read before the shorter one it contains.
SEATED_INSTEAD = (
    # A ward round, a discharge summary and a rehabilitation plan.
    (r"ambulating to the bedside chair with assistance", "transferring to the bedside chair with assistance"),
    (r"able to ambulate short distances with a walker while transferring independently to a wheelchair",
     "able to mobilise short distances in the wheelchair and transfer independently into it"),
    (r"able to ambulate short distances with a walker and transfer independently to wheelchair",
     "able to mobilise short distances in the wheelchair and transfer independently into it"),
    (r"ambulat(?:e|es|ed|ing) short distances? with (?:a |her |his )?walker",
     "mobilising short distances in the wheelchair"),
    (r"ambulating short distances with assistance", "mobilising short distances with assistance"),
    (r"sit upright and ambulate independently", "sit upright and transfer independently"),
    (r"sit upright for meals, ambulate independently", "sit upright for meals, transfer independently"),
    (r"while attempting to ambulate", "while attempting transfers"),
    (r"ambulated normally", "transferred independently"),
    (r"ambulating independently(?!\s+in\s+(?:her|his|their|the|a)\s+wheelchair)", "transferring independently"),
    (r"ambulatory without assistance", "independent in transfers"),
    (r"ambulat(?:ory|ing) with assistance", "mobilising with assistance"),
    # A neurological examination. A normal gait in a complete paraplegia is the template, not the exam,
    # and an exam called normal in a paralysed patient is the same template one line further on.
    (r"Neurological exam normal \u2013 cranial nerves intact, no focal deficits, gait steady",
     "Neurological exam unchanged from baseline \u2013 cranial nerves intact, no new deficit above the "
     "level of injury"),
    (r"no focal motor deficits; gait normal", "no new motor deficit above the level of injury"),
    (r"gait and balance training", "transfer and seated-balance training"),
    (r"gait training", "transfer and wheelchair-skills training"),
    (r"Gait is limited to short steps with assistance",
     "Transfers are slower than usual but unchanged from the wheelchair baseline"),
    (r"when climbing stairs or walking longer distances", "on exertion or over longer distances"),
    (r"gait limited by baseline deficit", "no ambulation at baseline"),
    (r"gait (?:is )?(?:normal|steady)", "no new deficit above the level of injury"),
    (r", numbness, or gait disturbance", " or new numbness"),
    (r"preserved sensation in lower limbs", "sensory loss below the level of injury"),
    # An exercise plan and a travel history for a wheelchair user who works away from home.
    (rf"walks 30{HYPHEN}45 ?minutes most days", "completes 30‑45 minutes of wheelchair propulsion most days"),
    (r"makes an effort to walk during layovers", "makes an effort to keep moving during layovers"),
    (r"incorporate stair climbing, brisk walks during layovers",
     "incorporate upper-body resistance work and brisk wheelchair pushes during layovers"),
    (r"feels weak but can walk", "feels weak but can still manage transfers unaided"),
    # Getting to a place is not walking to it, and breathlessness is on exertion rather than on stairs.
    (r"\bwalk to the (clinic|mosque|church|market|school)", r"get to the \1"),
    (r"\bwalking to (church|the mosque|the clinic|the market)", r"getting to \1"),
    (r"able to walk short distances around the home", "able to get around the home in the wheelchair"),
    (r"able to walk around the home and garden without stopping",
     "able to get around the home and garden without stopping"),
    (r"Shortness of breath after a short walk", "Shortness of breath after a short push in the wheelchair"),
    (rf"when climbing a few stairs", "on mild exertion"),
    (rf"when climbing a few steps", "on mild exertion"),
    (rf"when climbing stairs", "on exertion"),
    (r"manage the stairs at home", "manage the ramp at their door"),
    # Parkinson's disease in a seated patient is diagnosed on the arm and the trunk, not on the walk.
    (r"rigidity and shuffling gait", "rigidity and marked bradykinesia"),
    (r"shuffling gait", "marked bradykinesia"),
    (r"stiffness, slowness and a shuffling walk", "stiffness, slowness and difficulty with transfers"),
    (r"a shuffling walk worsening", "slowness of movement worsening"),
    (r"Marked freezing of gait with falls", "Marked bradykinesia with falls during transfers"),
    (r"freezing of gait", "severe bradykinesia"),
    (r"fewer freezing episodes", "less rigidity"),
    # Sensation below the level of injury is absent, so an injury below it is not felt and its
    # examination cannot record normal sensation or a pain-free range of movement.
    (r"The child complained of pain but is otherwise well",
     "The child did not feel the injury and is otherwise well"),
    (rf"Range of motion: Full, pain{HYPHEN}free", "Range of motion: passively full"),
    (r"Distal neurovascular status: Intact \(normal sensation, capillary refill, dorsalis pedis pulse\)",
     "Distal neurovascular status: capillary refill and dorsalis pedis pulse normal, sensation absent "
     "below the level of injury as at baseline"),
)
SEATED_RULES: Tuple[Tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(written, re.I), instead) for written, instead in SEATED_INSTEAD)


def seated(text: str) -> str:
    """One piece of written record with its walking rewritten as a wheelchair user's mobility.

    Args:
        text: The note field or brief as written.

    Returns:
        The same text with every phrasing that has the patient on their feet replaced.
    """
    for pattern, instead in SEATED_RULES:
        text = pattern.sub(instead, text)
    return text


def cannot_walk(events: Any) -> bool:
    """Whether a patient's encounters settle that the legs do not work."""
    return bool(CANNOT_WALK.search(json.dumps(events, ensure_ascii=False)))


def settle_notes(events: Any) -> int:
    """Rewrite the walking in one patient's encounters, in place.

    Args:
        events: The patient's encounters.

    Returns:
        How many note fields changed.
    """
    settled = 0
    for event in events:
        note = (event.get("note") or {}).get("note") or {}
        for field, written in note.items():
            if not isinstance(written, str):
                continue
            instead = seated(written)
            if instead != written:
                note[field] = instead
                settled += 1
    return settled


def settle_briefs(seed: Dict[str, Any]) -> int:
    """Rewrite the walking in one patient's conversation briefs, in place.

    Args:
        seed: The patient's session seed.

    Returns:
        How many briefs changed.
    """
    settled = 0
    for session in seed.get("sessions") or []:
        for segment in session.get("segments") or []:
            for field, written in segment.items():
                if not isinstance(written, str):
                    continue
                instead = seated(written)
                if instead != written:
                    segment[field] = instead
                    settled += 1
    return settled


def settle_cohort(cohort: str, dry_run: bool) -> Counter:
    """Rewrite the walking in every record of one cohort that rules it out.

    Args:
        cohort: `train` or `eval`.
        dry_run: When set, report without writing.

    Returns:
        Counts of notes and briefs settled, by patient.
    """
    patients_file, emr_file, seeds_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    by_mrn = {seed["mrn_no"]: seed for seed in seeds} if isinstance(seeds, list) else seeds
    tally: Counter = Counter()
    for patient in patients:
        mrn = patient["mrn_no"]
        events = emr.get(mrn) or []
        if not cannot_walk(events):
            continue
        settled = settle_notes(events) + settle_briefs(by_mrn.get(mrn) or {})
        if settled:
            tally[mrn] = settled
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / seeds_file, seeds)
    return tally


def main() -> None:
    """Stops the patients with complete paraplegia walking."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = settle_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} fields settled across {len(tally)} patients")
        for mrn, settled in sorted(tally.items()):
            print(f"  {mrn}  {settled}")


if __name__ == "__main__":
    main()
