"""A residence holds the distance to a facility its kind of place has.

Covers `let_a_residence_hold_the_distance_its_kind_of_place_has`: a distance above what train holds for
the residence is redrawn from train's own distances, stably; a distance inside it, an urban patient and a
rural one are left; the chart notes that quoted the old figure say the new one; and no evaluation patient in
a camp, a peri-urban settlement or a slum lives further from a facility than train's do.
"""

from functools import lru_cache
from pathlib import Path

import pytest

from data.corpus_files import read
from data.presentation_axes import prompts_open_to
from sampling.let_a_residence_hold_the_distance_its_kind_of_place_has import (
    A_JOURNEY_THE_CHART_DESCRIBES_KM,
    RESIDENCES_REDRAWN,
    THE_FIGURES_A_CHART_QUOTES,
    distance_settled,
    distances_of_train,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
SLUM, PERI_URBAN, CAMP = (RESIDENCES_REDRAWN[2], RESIDENCES_REDRAWN[1], RESIDENCES_REDRAWN[0])
OUTREACH_MOTIVE = "what brought them here today is that the next outreach visit to their area is weeks away"


def _patient(residence, distance, mrn="EV9"):
    return {"mrn_no": mrn, "sociocultural": {"residence_type": residence, "distance_to_nearest_facility_km": distance}}


@lru_cache(maxsize=None)
def _train():
    return distances_of_train()


def test_train_holds_a_few_kilometres_for_a_slum_and_a_dozen_at_most_for_a_peri_urban_settlement():
    assert max(_train()[SLUM]) <= 6.0 and max(_train()[PERI_URBAN]) <= 12.0 and max(_train()[CAMP]) <= 8.0


def test_a_slum_patient_thirty_kilometres_away_is_redrawn_from_the_slums_own_distances():
    patient = _patient(SLUM, 30.0)
    assert distance_settled(patient, _train()) == 1
    assert patient["sociocultural"]["distance_to_nearest_facility_km"] in _train()[SLUM]


def test_the_redraw_is_stable_and_settles_on_a_second_run():
    first, second = _patient(PERI_URBAN, 25.0), _patient(PERI_URBAN, 25.0)
    distance_settled(first, _train()), distance_settled(second, _train())
    assert first == second
    assert distance_settled(first, _train()) == 0


def test_a_distance_inside_what_train_holds_stands():
    patient = _patient(CAMP, 7.5)
    assert distance_settled(patient, _train()) == 0 and patient["sociocultural"]["distance_to_nearest_facility_km"] == 7.5


@pytest.mark.parametrize("residence", ["Urban", "Rural"])
def test_an_urban_or_a_rural_patient_is_never_redrawn(residence):
    patient = _patient(residence, 35.0)
    assert distance_settled(patient, _train()) == 0


def test_a_journey_the_chart_describes_is_the_one_the_patient_takes():
    patient = _patient(CAMP, 1.5, mrn="EV000042")
    assert distance_settled(patient, _train()) == 1
    assert patient["sociocultural"]["distance_to_nearest_facility_km"] == A_JOURNEY_THE_CHART_DESCRIBES_KM["EV000042"]
    assert A_JOURNEY_THE_CHART_DESCRIBES_KM["EV000042"] in _train()[CAMP]


@lru_cache(maxsize=None)
def _eval_patients():
    return {one["mrn_no"]: one for one in read(DATA_DIR / "patient_eval.json")}


@lru_cache(maxsize=None)
def _eval_charts():
    return read(DATA_DIR / "emr_eval.json")


def test_no_evaluation_patient_lives_further_from_a_facility_than_their_residence_does_in_train():
    train = _train()
    too_far = [mrn for mrn, patient in _eval_patients().items()
               if patient["sociocultural"]["residence_type"] in train
               and patient["sociocultural"]["distance_to_nearest_facility_km"] > max(train[patient["sociocultural"]["residence_type"]])]
    assert too_far == []


def test_the_outreach_motive_is_only_in_a_brief_whose_patient_lives_ten_kilometres_away():
    seeds = read(DATA_DIR / "session_seeds_eval.json")
    near = [mrn for mrn, record in seeds.items()
            if OUTREACH_MOTIVE not in prompts_open_to(_eval_patients()[mrn])
            and any(OUTREACH_MOTIVE in segment["details"] for session in record["sessions"] for segment in session["segments"])]
    assert near == []


def test_every_figure_a_chart_quoted_has_been_restated():
    for mrn, index, was, now in THE_FIGURES_A_CHART_QUOTES:
        visit = next(one for one in _eval_charts()[mrn] if one["metadata"]["event_index"] == index)
        text = repr(visit).replace(" ", " ").replace(" ", " ")
        assert was not in text and now in text, (mrn, was)
