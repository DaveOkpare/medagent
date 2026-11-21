"""An assistant's market is one its patient's nationality fits, and its mission says so.

Covers `let_the_assistant_market_fit_the_patient_nationality`: the draw is stable and stays inside the fit
table, a redrawn identity keeps everything but its market and the sentence that names it, a fitting identity
is left alone, and no stored pair in either cohort or the pilot extract is a mismatch.
"""

from collections import Counter
from functools import lru_cache
from pathlib import Path

import pytest

from data.corpus_files import read
from data.nationality_market_fit import acceptable_markets_for, market_fits_nationality
from sampling.let_the_assistant_market_fit_the_patient_nationality import (
    COHORT_FILES,
    PILOT_EXTRACT,
    identities_by_market,
    identity_in_market,
    record_settled,
    the_market_drawn_for,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
THE_IDENTITY = {"identity_id": "AID-1", "assistant_name": "Alheri Assist", "company_name": "Sante Digital Health",
                "tagline": "A tagline.", "tone": "Warm", "focus_area": "Women's health",
                "founding_type": "Private", "primary_market": "South Africa",
                "mission_description": "Sante is private. Its mission centers on women's health, serving "
                                      "communities throughout South Africa."}


def _patient(mrn="EV1", nationality="Rwandan"):
    return {"mrn_no": mrn, "nationality": nationality}


def test_a_drawn_market_is_one_the_nationality_fits():
    pool = identities_by_market()
    for number in range(40):
        assert the_market_drawn_for(_patient(f"EV{number}"), pool) in acceptable_markets_for("Rwandan")


def test_the_draw_is_the_same_each_time_for_one_record():
    pool = identities_by_market()
    assert the_market_drawn_for(_patient("EV7"), pool) == the_market_drawn_for(_patient("EV7"), pool)


def test_a_nationality_the_table_does_not_name_is_still_given_a_pan_regional_market():
    assert the_market_drawn_for(_patient(nationality="Mauritian"), identities_by_market()) in (
        "Pan-African", "Global South, Africa-first")


def test_a_redrawn_identity_keeps_everything_but_its_market_and_the_sentence_naming_it():
    settled = identity_in_market(THE_IDENTITY, "East African Community (Kenya, Uganda, Tanzania, Rwanda)")
    assert settled["mission_description"].endswith("throughout East African Community (Kenya, Uganda, Tanzania, Rwanda).")
    assert {key: value for key, value in settled.items() if key not in ("primary_market", "mission_description")} == {
        key: value for key, value in THE_IDENTITY.items() if key not in ("primary_market", "mission_description")}


def test_a_mission_that_does_not_name_its_market_once_is_refused():
    with pytest.raises(ValueError, match="not once"):
        identity_in_market({**THE_IDENTITY, "mission_description": "No market here."}, "Kenya")


def test_a_fitting_identity_is_left_alone_and_a_mismatch_is_settled_once():
    pool = identities_by_market()
    fitting = {"assistant_identity": {**THE_IDENTITY, "primary_market": "South Africa"}}
    assert record_settled(fitting, _patient(nationality="South African"), pool) == 0
    record = {"assistant_identity": dict(THE_IDENTITY)}
    assert record_settled(record, _patient(), pool) == 1
    assert market_fits_nationality(record["assistant_identity"]["primary_market"], "Rwandan")
    assert record_settled(record, _patient(), pool) == 0


@lru_cache(maxsize=None)
def _cohort(name):
    seeds_file, patients_file = COHORT_FILES[name]
    return read(DATA_DIR / seeds_file), {one["mrn_no"]: one for one in read(DATA_DIR / patients_file)}


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_no_assistant_serves_a_market_its_patients_nationality_does_not_fit(cohort):
    seeds, people = _cohort(cohort)
    assert [mrn for mrn, record in seeds.items()
            if not market_fits_nationality(record["assistant_identity"]["primary_market"],
                                           people[mrn]["nationality"])] == []


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_every_mission_names_the_market_its_identity_serves(cohort):
    seeds, _ = _cohort(cohort)
    assert [mrn for mrn, record in seeds.items() if record["assistant_identity"]["mission_description"].count(
        record["assistant_identity"]["primary_market"]) != 1] == []


def test_the_eval_cohort_no_longer_gives_a_lusophone_market_to_anyone():
    seeds, _ = _cohort("eval")
    assert Counter(record["assistant_identity"]["primary_market"] for record in seeds.values())["Lusophone Africa"] == 0


def test_the_pilot_extracts_copies_fit_their_patients():
    extract = read(DATA_DIR / PILOT_EXTRACT)
    assert [one["mrn_no"] for one in extract if not market_fits_nationality(
        one["assistant_identity"]["primary_market"], one["patient"]["nationality"])] == []
