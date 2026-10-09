"""
Holds a weight to the rate a body can actually change it at.

Twenty-nine pairs of neighbouring visits record a weight moving more than ten kilograms. Most of them
are real medicine: a patient admitted in decompensated heart failure with gross oedema, diuresed hard
over a fortnight, genuinely leaves fifteen kilograms lighter, and the note says so. Fluid moves fast.
What a body cannot do is shed twenty kilograms in five days, as one record has it, or put eleven on
in four, and no mechanism makes tissue come or go at half a kilogram a day.

So the question is not how big the change is but how fast, and by what mechanism. A visit that records
fluid -- oedema, ascites, a paracentesis, diuretics, dialysis, decompensation -- is allowed the rate
fluid moves at. A visit that records none is held to the rate tissue moves at, which even in cancer
cachexia or refeeding is a few kilograms a week rather than a day. Where the record outruns its own
mechanism the later weight is pulled back to what the interval allows, and the weights after it are
re-examined against the one just settled, so the whole run stays consistent rather than only the pair
that was measured.

Where the weight is written into the note in words, the words move with it.

Usage:
    python src/sampling/hold_the_weight_to_its_rate.py [--dry-run]
"""

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.paediatric_reference import median_weight_kg
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from sampling.what_the_record_denies import reports_it
from sampling.redraw_the_shared_panel import (
    Restated,
    _restate_the_timeline,
    _restate_throughout,
    restate_the_pilot_extract,
)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

# What the record has to say for a weight to be allowed to move at the rate fluid moves at. A
# decompensation on its own is not one of them: an epilepsy decompensating shifts no water, and
# decompensated heart or liver failure says oedema, ascites or a diuretic alongside it anyway.
A_FLUID_SHIFT = re.compile(r"ascites|paracentesis|\b(?:o?edema|o?edematous)\b|anasarca|diures"
                           r"|furosemide|frusemide|dialysis|ultrafiltrat|fluid overload"
                           r"|(?:pleural|pericardial|peritoneal|ascitic)\s+effusion"
                           r"|fluid (?:removal|balance)|dry weight", re.I)
# Swelling that is not the body's water. Papilloedema is an optic disc under pressure and cerebral
# oedema is a brain, neither weighing anything on a ward scale; a knee effusion is millilitres,
# which is why only a pleural, pericardial or peritoneal one counts above. Read as mechanisms --
# alongside the denials `what_the_record_denies` now screens out -- these licensed every weight
# swing in the corpus: twenty-three pairs moving ten kilograms or more, every one of them permitted
# by a note saying the patient had no oedema, or by a swelling somewhere that does not weigh.
NOT_THE_BODYS_WATER = re.compile(r"papill|cerebral|cerebri|macular|corneal|disc|retinal", re.I)
THE_WORD_BEFORE_IT = 12
# Aggressive diuresis in decompensated failure, or a dialysis session, shifts a kilogram or two a day.
FLUID_SHIFTS_AT_MOST_PER_DAY = 1.5
# However long the gap, fluid stops when the excess is off. Gross anasarca is twenty or thirty
# litres at the very worst and a body holds no more, so the rate alone -- unbounded, it allowed
# ninety kilograms across two months -- cannot be the whole of the allowance.
FLUID_SHIFTS_AT_MOST_KG = 20.0
# Tissue does not. Cancer cachexia and refeeding both run at about a kilogram a week at the extreme,
# and a tenth of a kilogram a day is already that extreme sustained. Three tenths, which this allowed
# before, is nine kilograms a month, so a ten-kilogram swing inside two months passed unremarked.
TISSUE_CHANGES_AT_MOST_PER_DAY = 0.12
# Two visits on the same day still permit this much. A clinic scale and a ward scale disagree, a
# patient is weighed dressed and then in a gown, and the day's own fluid comes and goes; none of that
# is the patient's weight changing.
BETWEEN_TWO_SCALES_KG = 4.0
# A child is held to their growth curve rather than to kilograms. Four kilograms is a tenth of a
# small adult and a fifth of a seven-year-old; half a kilogram in a month is ordinary growth for an
# infant and a lot for a ten-year-old. What stays roughly constant through childhood is the weight
# against the median weight for the age, so that ratio is what is held, and these are how far it may
# move across a gap of so many days.
A_CHILD_IS_UNDER = 18.0
THE_RATIO_MOVES_BY_AT_MOST = ((120.0, 0.15), (365.0, 0.25), (math.inf, 0.40))
DAYS_PER_YEAR = 365.25
# The allowance is the allowance. An earlier draft kept a margin past it so as not to trim a figure
# by a few hundred grams, which left the viewer flagging pairs this sweep had decided to leave.
WORTH_CORRECTING_KG = 0.0
# How a note refers to a weight, for restating a figure written in words.
AS_A_NOTE_WRITES_IT = ("weight", "wt", "weighs", "weighing")
# A note that works something out from the weight it records corroborates that weight: a body mass
# index that follows from it and the height, or a claim about how far it sits from the patient's
# usual weight. Where one of two disagreeing weights is corroborated and the other is not, it is the
# other one that is wrong.
A_BODY_MASS_INDEX = re.compile(r"\bBMI\b[^.\n\d]{0,20}?(\d{2}(?:\.\d)?)", re.I)
A_CLAIM_ABOUT_THE_BASELINE = re.compile(
    r"(?:\u2248|~|approximately|about|roughly)?\s*(\d+(?:\.\d+)?)\s*kg\s+(above|below)"
    r"[^.\n]{0,24}?baseline", re.I)
# How far a worked-out figure may sit from the recorded weight and still be read as following from it.
CORROBORATED_WITHIN = 1.0
# How many weights may be settled in one run before giving up on it. A run only needs as many
# corrections as it has weights, so reaching this means the record cannot be settled by moving
# weights at all.
MOST_CORRECTIONS = 64
# How far a weight must sit outside its neighbours' reach to count as out of reach at all.
OUT_OF_REACH_BY_KG = 0.05


@dataclass
class Weighing:
    """One weight the record holds, and the visit that holds it.

    Attributes:
        days_ago: How long before today the visit happened.
        weight: The weight in kilograms.
        event: The encounter, whose vitals are corrected in place.
    """

    days_ago: float
    weight: float
    event: Dict[str, Any]


def _weighings_of(events: List[Dict[str, Any]]) -> List[Weighing]:
    """Every weight the record holds, oldest visit first."""
    found = []
    for event in events:
        weight = (event.get("vitals") or {}).get("weight_kg")
        if not isinstance(weight, (int, float)):
            continue
        found.append(Weighing(days_ago(str(event["metadata"].get("date_offset") or "")) or 0.0,
                              float(weight), event))
    return sorted(found, key=lambda weighing: -weighing.days_ago)


def records_a_fluid_shift(event: Dict[str, Any]) -> bool:
    """Whether this visit records the kind of fluid movement that shifts weight quickly.

    Args:
        event: The visit.

    Returns:
        Whether fluid moved, a mechanism the note denies or one that does not weigh not counting.
    """
    written = json.dumps({key: value for key, value in event.items() if key != "lab_results"},
                         ensure_ascii=False)
    return any(_is_fluid_the_body_holds(written, found.start())
               for found in A_FLUID_SHIFT.finditer(written))


def _is_fluid_the_body_holds(written: str, at: int) -> bool:
    """Whether a mechanism the record names is water the body is actually carrying."""
    return (reports_it(written, at)
            and not NOT_THE_BODYS_WATER.search(written[max(0, at - THE_WORD_BEFORE_IT):at]))


def allowance_for_a_child(gap_days: float, weight: float, age_then: float) -> float:
    """How far a child's weight may move across a gap, read against their growth curve.

    What a growing child keeps is their place on the curve, not their weight. The expected weight at
    the far end of the gap is what the curve gives, and the allowance is the distance to it plus the
    room the curve itself leaves: a gain no bigger than the curve predicts is not a swing, however
    many kilograms it is, and one that leaves the centile is a swing however few.

    Args:
        gap_days: How long between the two weighings.
        weight: What the child weighed at the first of them.
        age_then: How old they were at the first of them, in years.

    Returns:
        The allowance in kilograms.
    """
    now = median_weight_kg(max(0.0, age_then))
    later = median_weight_kg(max(0.0, age_then + max(gap_days, 0.0) / DAYS_PER_YEAR))
    expected = weight * later / now if now > 0 else weight
    room = next(share for window, share in THE_RATIO_MOVES_BY_AT_MOST if gap_days <= window)
    return abs(expected - weight) + expected * room


def allowance_between(gap_days: float, event: Dict[str, Any], age_then: float = 0.0,
                      weight: float = 0.0) -> float:
    """How far a weight may move across one interval, by the mechanism the later visit records.

    Args:
        gap_days: How many days separate the two visits.
        event: The later visit, read for the mechanism it records.
        age_then: How old the patient was at the earlier of the two visits, because a child is
            held to their growth curve rather than to a number of kilograms.
        weight: What they weighed at that visit, which the curve is followed from.

    Returns:
        The largest believable change, in kilograms.
    """
    # Fluid is a mechanism on top of whatever time already explains, not instead of it. Capped as
    # an alternative, the ceiling below called a child's five years of growing from 27.7 kg to
    # 47.7 kg a swing, because a diuretic mentioned once took the growth curve out of the reckoning.
    if 0.0 < age_then < A_CHILD_IS_UNDER and weight > 0.0:
        over_time = allowance_for_a_child(gap_days, weight, age_then)
    else:
        over_time = TISSUE_CHANGES_AT_MOST_PER_DAY * max(gap_days, 0.0)
    fluid = (min(FLUID_SHIFTS_AT_MOST_PER_DAY * max(gap_days, 0.0), FLUID_SHIFTS_AT_MOST_KG)
             if records_a_fluid_shift(event) else 0.0)
    return max(over_time, fluid, BETWEEN_TWO_SCALES_KG)


def _settled(weighing: Weighing, settled: float) -> List[Restated]:
    """Write one weight as the interval allows it, in place."""
    vitals = weighing.event.get("vitals") or {}
    was = _as_the_record_writes_it(weighing.weight)
    now = _as_the_record_writes_it(settled)
    vitals["weight_kg"] = settled
    weighing.weight = settled
    return [Restated(AS_A_NOTE_WRITES_IT, "kg", was, now)] if now != was else []


def _as_the_record_writes_it(weight: float) -> str:
    """One weight written as the record writes it, which is to one decimal place at most."""
    return f"{weight:g}" if weight == int(weight) else f"{weight:.1f}"


def corroborates_its_weight(event: Dict[str, Any], patient: Dict[str, Any]) -> bool:
    """Whether the note works something out from the weight it records.

    A note stating a body mass index that follows from the weight and the height, or saying how far
    the weight sits from the patient's usual one, has done arithmetic on that weight. The figure is
    evidence that the weight is the real one and its neighbour is the stray.

    Args:
        event: One encounter.
        patient: The patient, read for the height and the usual weight.

    Returns:
        Whether the note corroborates the recorded weight.
    """
    weight = (event.get("vitals") or {}).get("weight_kg")
    if not isinstance(weight, (int, float)):
        return False
    written = json.dumps((event.get("note") or {}), ensure_ascii=False)
    height = patient.get("height_cm")
    index = A_BODY_MASS_INDEX.search(written)
    if index and height:
        if abs(float(index.group(1)) - weight / (float(height) / 100.0) ** 2) <= CORROBORATED_WITHIN:
            return True
    usual = patient.get("weight_kg")
    claim = A_CLAIM_ABOUT_THE_BASELINE.search(written)
    if claim and isinstance(usual, (int, float)):
        apart = float(claim.group(1)) * (1 if claim.group(2).lower() == "above" else -1)
        return abs((weight - float(usual)) - apart) <= CORROBORATED_WITHIN
    return False


def held_to_its_rate(patient: Dict[str, Any],
                     events: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], List[Restated]]]:
    """Pull every weight that outruns its own mechanism back to what the interval allows, in place.

    A weight the note has done arithmetic on is pinned, because moving it would make the note untrue;
    the rest are brought into reach of their neighbours. Where a weight is squeezed between two
    neighbours that disagree with each other, moving it settles nothing -- the disagreement is
    between the neighbours -- so the weight furthest outside its neighbours' reach is settled first
    and the rest are judged again after it, which lets a single stray move instead of its neighbours
    being dragged out to meet it.

    Args:
        patient: The patient, read for the height and usual weight a note may work from.
        events: The patient's encounters, corrected in place.

    Returns:
        The encounter and the figures that changed in it, one entry per weight settled.
    """
    weighings = _weighings_of(events)
    if len(weighings) < 2:
        return []
    age = float(patient.get("age") or 0.0)
    pinned = [corroborates_its_weight(weighing.event, patient) for weighing in weighings]
    was = [weighing.weight for weighing in weighings]
    _settle_the_worst_first(weighings, pinned, age)
    return _written_back(weighings, was)


def _settle_the_worst_first(weighings: List[Weighing], pinned: List[bool],
                            age: float = 0.0) -> None:
    """Bring each weight out of reach of its neighbours back inside it, worst offender first.

    Order matters. A single stray weight puts both the intervals either side of it out of reach, and
    walking the run in date order would drag its innocent neighbour down to meet it before reaching
    the stray itself. Taking the weight that sits furthest outside its neighbours' reach first
    settles the stray, after which the neighbours need nothing.

    Args:
        weighings: The run, oldest first, adjusted in place.
        pinned: Whether each weight is one a note has worked from.
    """
    for _ in range(MOST_CORRECTIONS):
        worst, wanted = _furthest_out_of_reach(weighings, pinned, age)
        if worst is None:
            return
        weighings[worst].weight = wanted


def _furthest_out_of_reach(weighings: List[Weighing], pinned: List[bool],
                           age: float = 0.0) -> Tuple[Optional[int], float]:
    """The stray weight to settle next, and where it belongs.

    Bringing two neighbours into reach of each other can be done by moving either of them, and the
    arithmetic cannot tell them apart: pulling a weight of 68 down to 55 and pushing its neighbour of
    48 up to 59 both close the same gap. What tells them apart is the company they keep. The weight
    that sits furthest from the middle of its own neighbours is the stray, which is how a single bad
    figure between two agreeing ones is the figure that moves.

    Args:
        weighings: The run, oldest first.
        pinned: Whether each weight is one a note has worked from.

    Returns:
        The position to settle and the weight to settle it at, or `None` when none is out of reach.
    """
    stray, wanted, best = None, 0.0, (-math.inf, -math.inf, -1)
    for position, weighing in enumerate(weighings):
        if pinned[position]:
            continue
        settled = _within_reach_of_neighbours(weighings, position, age)
        if abs(settled - weighing.weight) <= OUT_OF_REACH_BY_KG:
            continue
        # Last of the three is the position itself: where there is no evidence either way, as
        # between the only two weights a record holds, the later one moves.
        standing = (_how_far_the_neighbours_agree(weighings, position),
                    abs(weighing.weight - _around(weighings, position)), position)
        if standing > best:
            stray, wanted, best = position, settled, standing
    return stray, wanted


def _how_far_the_neighbours_agree(weighings: List[Weighing], position: int) -> float:
    """How closely the weights either side of one visit agree with each other.

    This is the evidence that the weight between them is the stray. A first or last visit has only
    one neighbour and so no such evidence at all, which is why it is judged last: its neighbour
    disagreeing with it says nothing about which of the two is wrong.

    Args:
        weighings: The run, oldest first.
        position: Which weight to weigh the evidence for.

    Returns:
        Zero when the neighbours agree exactly, less the further apart they are, and negative
        infinity where there is only one neighbour.
    """
    if not 0 < position < len(weighings) - 1:
        return -math.inf
    return -abs(weighings[position - 1].weight - weighings[position + 1].weight)


def _around(weighings: List[Weighing], position: int) -> float:
    """The middle of the weights either side of one visit, which is the company it keeps."""
    neighbours = [weighings[beside].weight for beside in (position - 1, position + 1)
                  if 0 <= beside < len(weighings)]
    return sum(neighbours) / len(neighbours) if neighbours else weighings[position].weight


def _within_reach_of_neighbours(weighings: List[Weighing], position: int,
                                age: float = 0.0) -> float:
    """One weight brought inside the range both its neighbours leave it, as far as they agree.

    Args:
        weighings: The run, oldest first.
        position: Which weight to place.

    Returns:
        The weight, moved only as far as its neighbours require. Where the two neighbours leave no
        range in common they disagree with each other, and this weight is not the one to move.
    """
    lowest, highest = -math.inf, math.inf
    for neighbour in (position - 1, position + 1):
        if not 0 <= neighbour < len(weighings):
            continue
        later = weighings[max(position, neighbour)]
        earlier = weighings[min(position, neighbour)]
        gap = abs(weighings[position].days_ago - weighings[neighbour].days_ago)
        allowed = allowance_between(gap, later.event, age - earlier.days_ago / DAYS_PER_YEAR,
                                    earlier.weight)
        lowest = max(lowest, weighings[neighbour].weight - allowed)
        highest = min(highest, weighings[neighbour].weight + allowed)
    if lowest > highest:
        return weighings[position].weight
    return round(min(max(weighings[position].weight, lowest), highest), 1)


def _written_back(weighings: List[Weighing],
                  was: List[float]) -> List[Tuple[Dict[str, Any], List[Restated]]]:
    """Write every weight the walk moved into the record it came from, in place."""
    changed = []
    for weighing, before in zip(weighings, was):
        if abs(weighing.weight - before) <= 0.05:
            continue
        settled = weighing.weight
        weighing.weight = before
        restatements = _settled(weighing, settled)
        if restatements:
            changed.append((weighing.event, restatements))
    return changed


def hold_cohort(cohort: str, dry_run: bool) -> Dict[Tuple[str, int], List[Restated]]:
    """Hold every weight in one cohort to the rate its mechanism allows.

    Args:
        cohort: `train` or `eval`.
        dry_run: When set, report without writing.

    Returns:
        Visit to the figures that changed in it.
    """
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    changed: Dict[Tuple[str, int], List[Restated]] = {}
    for patient in patients:
        for event, restatements in held_to_its_rate(patient, emr.get(patient["mrn_no"]) or []):
            changed[(patient["mrn_no"], event["metadata"].get("event_index"))] = restatements
            _restate_throughout(event, restatements)
            _restate_the_timeline(patient, event, restatements)
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patients_file, patients)
    return changed


def main() -> None:
    """Holds a weight to the rate a body can actually change it at."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        changed = hold_cohort(cohort, arguments.dry_run)
        patients = {mrn for mrn, _ in changed}
        print(f"{cohort}: {len(changed)} weights settled across {len(patients)} patients")
        for (mrn, index), restatements in sorted(changed.items()):
            for restated in restatements:
                print(f"  {mrn} ev{index}  {restated.was} -> {restated.now} kg")
        if cohort == "eval":
            print(f"  pilot extract: {restate_the_pilot_extract(changed, arguments.dry_run)} restated")


if __name__ == "__main__":
    main()
