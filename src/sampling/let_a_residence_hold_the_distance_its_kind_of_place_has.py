"""Let a residence hold the distance to a facility its kind of place has.

`sociocultural.distance_to_nearest_facility_km` was drawn per residence in the train cohort: an urban slum
is 3 to 6 km from a facility, a camp 0.5 to 8, a peri-urban settlement 6 to 12, and the four of its 71
patients above 10 km are all peri-urban. The evaluation cohort drew the distance independently of the
residence: 136 of its 179 slum, peri-urban and camp patients live more than 10 km from a facility, up to
35 km, so a patient in a high-density slum is further from care than a villager. The residences are not
the problem (an eval camp is a camp); the distance is.

The pass redraws the distance of every evaluation patient in those three residences whose distance is above
the greatest the train cohort holds for that residence (6 km for a slum, 8 for a camp, 12 for a peri-urban
settlement), from the train cohort's own distances for it, keyed by the record number so the draw is stable
and a second run changes nothing. A distance already inside what train holds stands, as do urban and rural
patients, whose distances are the cohorts' own. The pilot extract's copies follow by the same rule.

Five charts quote the old distance in a note (EV000029's "20 km distance to the clinic", EV000042's "17.2 km
journey", EV000090's "19.3 km" twice, EV000106's "walk the 6.2 km", EV000111's "15 km away"), and the notes
are about what that journey costs them. Each is restated to the new figure by hand, and the two camp residents
whose chart is about a long, costly journey take the longest distance train's camps hold below the old one
(6 km) rather than a draw that would write "the 1.5 km journey costs about 10 GH".

Three things read the distance, and the redraw moves each of them where a patient crosses a line:
the brief's reason for coming today ("the next outreach visit to their area is weeks away") is open only to
a patient 10 km or more from a facility, so `let_a_motive_be_one_the_patient_could_have_had` takes it out of
the briefs of those who now live nearer; a booking's constraints add the journey at 20 km, so
`let_each_booking_belong_to_its_own_conversation` rebuilds those; and the diversity note is drawn on the
distance among its keys (`let_the_diversity_note_match_its_conversation` counts what no longer reproduces).

Usage:
    python src/sampling/let_a_residence_hold_the_distance_its_kind_of_place_has.py [--dry-run]
"""

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Mapping

from data.corpus_files import read
from sampling.correct_each_record import HandRow, correct_each_record, rewritten_by_hand, tallied

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TRAIN_PATIENTS = "patients.json"
# The residences whose distance the evaluation cohort drew independently of the place.
RESIDENCES_REDRAWN = ("IDP / Refugee Camp Settlement", "Peri-Urban / Informal Settlement",
                      "Urban Slum / High-Density Settlement")
# Where the chart's own notes describe a long, costly journey, the distance is not drawn but is the
# longest one train's camps hold below the figure the notes quote.
A_JOURNEY_THE_CHART_DESCRIBES_KM: Mapping[str, float] = {"EV000042": 6.0, "EV000090": 6.0}
# One sentence to restate, by record and visit: what the note says, what it says once the distance is new.
THE_FIGURES_A_CHART_QUOTES: tuple = (
    ("EV000029", 16, "the 20 km distance to the clinic", "the 10 km distance to the clinic"),
    ("EV000042", 3, "the 17.2 km journey to the clinic", "the 6 km journey to the clinic"),
    ("EV000090", 8, "travelling 19.3 km to the clinic", "travelling 6 km to the clinic"),
    ("EV000090", 8, "the 19.3 km travel cost", "the 6 km travel cost"),
    ("EV000106", 19, "walk the 6.2 km to the clinic", "walk the 5 km to the clinic"),
    ("EV000111", 5, "transport to the hospital is 15 km away", "transport to the hospital is 6 km away"),
)


def distances_of_train() -> Dict[str, List[float]]:
    """The distances to a facility the train cohort holds, by residence.

    Returns:
        The distances in ascending order, one per patient, for each residence that gets redrawn.
    """
    held: Dict[str, List[float]] = {residence: [] for residence in RESIDENCES_REDRAWN}
    for patient in read(DATA_DIR / TRAIN_PATIENTS):
        social = patient["sociocultural"]
        if social["residence_type"] in held:
            held[social["residence_type"]].append(social["distance_to_nearest_facility_km"])
    return {residence: sorted(distances) for residence, distances in held.items()}


def distance_settled(patient: Dict[str, Any], train: Dict[str, List[float]]) -> int:
    """Redraw one patient's distance where it is further than their residence is anywhere in train, in place.

    Args:
        patient: The patient, whose `sociocultural` is corrected in place.
        train: Train's distances by residence, from `distances_of_train`.

    Returns:
        1 where the distance changed, else 0.
    """
    social = patient["sociocultural"]
    journey = A_JOURNEY_THE_CHART_DESCRIBES_KM.get(patient["mrn_no"])
    if journey is not None:
        was, social["distance_to_nearest_facility_km"] = social["distance_to_nearest_facility_km"], journey
        return int(was != journey)
    held = train.get(social["residence_type"])
    if not held or social["distance_to_nearest_facility_km"] <= held[-1]:
        return 0
    social["distance_to_nearest_facility_km"] = random.Random(f"distance of {patient['mrn_no']}").choice(held)
    return 1


def the_corrections(train: Dict[str, List[float]]):
    """The correction `correct_each_record` applies: the distance, then the notes that quote it.

    Args:
        train: Train's distances by residence.

    Returns:
        A function of a patient and their visits, correcting both in place and returning what it changed.
    """
    rows: tuple = THE_FIGURES_A_CHART_QUOTES

    def correct(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> Dict[str, int]:
        moved = distance_settled(patient, train)
        restated = sum(rewritten_by_hand(patient, visit, rows, include_timeline=True) for visit in visits)
        return {"distances redrawn": moved, "notes restating the new distance": restated}

    return correct


def main() -> None:
    """Let every evaluation patient live as far from a facility as their kind of place allows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps(correct_each_record(the_corrections(distances_of_train()), arguments.dry_run), indent=1))


if __name__ == "__main__":
    main()
