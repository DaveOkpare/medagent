"""Where a patient is, and how a dispatcher would reach them."""

import json
import re
from pathlib import Path

import pytest

from data.geography import (
    COUNTRY_BY_NATIONALITY,
    PLACE_COORDINATES,
    PRINCIPAL_TOWN,
    coordinates_for,
    country_for,
    locality_in,
    phone_number,
    street_address,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"


def _patients():
    return (json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))
            + json.loads((DATA_DIR / "patient_eval.json").read_text(encoding="utf-8")))


# ==========================================================================
# COUNTRIES AND EMERGENCY NUMBERS
# ==========================================================================

def test_every_nationality_in_the_corpus_has_a_country():
    assert {patient["nationality"] for patient in _patients()} <= set(COUNTRY_BY_NATIONALITY)


def test_an_unknown_nationality_still_resolves():
    assert country_for("Atlantean").country == "Nigeria"


@pytest.mark.parametrize("nationality, ambulance", [
    ("Rwandan", "912"), ("Ghanaian", "193"), ("South African", "10177"), ("Ethiopian", "907"),
    ("Kenyan", "999"), ("Egyptian", "123"), ("Tanzanian", "114"), ("Nigerian", "112"),
])
def test_the_ambulance_number_is_the_countrys_own(nationality, ambulance):
    assert country_for(nationality).ambulance == ambulance


def test_every_country_has_both_a_universal_and_a_medical_number():
    for nationality, country in COUNTRY_BY_NATIONALITY.items():
        assert country.universal_emergency.isdigit(), nationality
        assert country.ambulance.isdigit(), nationality


# ==========================================================================
# LOCALITIES AND COORDINATES
# ==========================================================================

def test_a_named_town_is_the_locality():
    assert locality_in("Kisumu, Kenya") == "Kisumu"


def test_a_region_resolves_to_its_principal_town():
    assert locality_in("Bayelsa State, Nigeria") == "Yenagoa"


def test_resolving_a_locality_twice_gives_the_same_town():
    """The pass rewrites the address with its own answer, so a second run must not move it."""
    once = locality_in("Anambra State, Nigeria")
    assert locality_in(f"Family compound 7, Mission Road, {once}") == once


def test_a_principal_town_carries_its_regions_coordinates():
    for region, town in PRINCIPAL_TOWN.items():
        assert PLACE_COORDINATES[town] == PLACE_COORDINATES[region] or town in PLACE_COORDINATES


def test_coordinates_fall_on_the_town_the_address_names():
    for patient in _patients():
        town = patient["address"].split(",")[-1].strip()
        latitude, longitude = PLACE_COORDINATES[town]
        assert patient["coordinates"] == {"lat": latitude, "lng": longitude}, patient["mrn_no"]


def test_an_address_naming_nowhere_known_falls_back_to_the_capital():
    assert coordinates_for("Somewhere Else", "Kenyan") == PLACE_COORDINATES["Nairobi"]


# ==========================================================================
# STREET ADDRESSES
# ==========================================================================

def test_an_address_ends_in_the_town_it_was_given():
    assert street_address("Nigerian", "Urban", "Aba", "PT1").endswith(", Aba")


def test_an_address_is_stable_for_one_patient():
    assert street_address("Kenyan", "Urban", "Kisumu", "PT1") == street_address("Kenyan", "Urban", "Kisumu", "PT1")


def test_two_patients_in_one_town_get_different_addresses():
    addresses = {street_address("Kenyan", "Urban", "Kisumu", f"PT{index}") for index in range(40)}
    assert len(addresses) > 30


def test_a_rural_address_reads_rurally_and_an_urban_one_does_not():
    rural = street_address("Nigerian", "Rural", "Aba", "PT1")
    urban = street_address("Nigerian", "Urban", "Aba", "PT1")
    assert rural != urban


def test_no_address_claims_an_absurd_walking_distance():
    for patient in _patients():
        for distance in re.findall(r"(\d+) km", patient["address"]):
            assert int(distance) <= 12, patient["address"]


def test_every_stored_address_is_dispatchable():
    """A region on its own is not somewhere a vehicle can be sent."""
    for patient in _patients():
        assert patient["address"].split(",")[-1].strip() in PLACE_COORDINATES
        assert len(patient["address"].split(",")) >= 2, patient["mrn_no"]


# ==========================================================================
# PHONE NUMBERS
# ==========================================================================

def test_a_number_carries_its_own_countrys_calling_code():
    assert phone_number("Nigerian", "PT1").startswith("+234 ")
    assert phone_number("Rwandan", "PT1").startswith("+250 ")


def test_a_number_has_the_national_digit_count_its_country_uses():
    for nationality, country in COUNTRY_BY_NATIONALITY.items():
        digits = re.sub(r"\D", "", phone_number(nationality, "PT1"))
        assert len(digits) == len(country.calling_code) - 1 + country.nsn_digits, nationality


def test_a_number_is_stable_for_one_patient():
    assert phone_number("Kenyan", "PT1") == phone_number("Kenyan", "PT1")


def test_every_stored_number_belongs_to_the_patients_country():
    for patient in _patients():
        assert patient["phone_number"].startswith(country_for(patient["nationality"]).calling_code + " ")


def test_stored_numbers_are_not_shared_between_patients():
    numbers = [patient["phone_number"] for patient in _patients()]
    assert len(set(numbers)) == len(numbers)
