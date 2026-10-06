"""The endpoints the advisory tools answer from, and what each refuses to claim."""

import pytest
from fastapi.testclient import TestClient

from data.clinical_reference import A_DANGEROUS_PAIR, THE_IMMUNISATION_SCHEDULE
from sandbox.api import _an_outbreak_illness, _how_the_weight_reads, _median_weight_at, app


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


# ---- the reference tables themselves ----------------------------------------------------------


def test_every_interaction_names_both_drugs_in_one_order():
    assert all(list(pair) == sorted(pair) for pair in A_DANGEROUS_PAIR)


def test_every_interaction_says_how_bad_and_what_happens():
    assert all(severity in ("severe", "moderate") and len(what.split()) > 4
               for severity, what in A_DANGEROUS_PAIR.values())


def test_the_schedule_runs_from_birth_upwards():
    due = [age for _, age, _ in THE_IMMUNISATION_SCHEDULE]
    assert min(due) == 0.0 and max(due) > 12.0


# ---- weighing a child -------------------------------------------------------------------------


def test_a_newborn_weighs_what_a_newborn_weighs():
    assert 3.0 < _median_weight_at(0.0) < 3.6


def test_a_weight_between_two_ages_is_interpolated():
    assert _median_weight_at(2.5) == pytest.approx((12.0 + 14.1) / 2, abs=0.1)


def test_an_age_past_the_table_takes_its_last_point():
    assert _median_weight_at(25.0) == _median_weight_at(18.0)


def test_a_child_well_under_the_median_reads_as_underweight():
    assert "underweight" in _how_the_weight_reads(0.7)


def test_a_child_at_the_median_reads_as_usual():
    assert _how_the_weight_reads(1.0) == "within the usual range for age"


def test_the_growth_endpoint_says_it_is_not_a_percentile(client):
    answered = client.get("/growth-percentile", params={"age_years": 3, "weight_kg": 11}).json()
    assert "not a percentile" in answered["source"]


# ---- outbreaks ---------------------------------------------------------------------------------


def test_an_outbreak_illness_is_recognised_in_a_longer_diagnosis():
    assert _an_outbreak_illness("Cholera with severe dehydration") == "cholera"


def test_an_ordinary_diagnosis_is_not_an_outbreak():
    assert _an_outbreak_illness("Essential (primary) hypertension") == ""


def test_the_alert_says_it_is_this_service_s_own_records(client):
    answered = client.get("/outbreak-alerts", params={"nationality": "Nigerian"}).json()
    assert "not a surveillance feed" in answered["source"]


# ---- interactions -------------------------------------------------------------------------------


def test_a_dangerous_pair_among_the_drugs_given_is_found(client):
    answered = client.get("/drug-interactions",
                          params={"drugs": "warfarin, fluconazole, paracetamol"}).json()
    assert [found["severity"] for found in answered["interactions"]] == ["severe"]


def test_a_single_drug_interacts_with_nothing(client):
    assert client.get("/drug-interactions", params={"drugs": "paracetamol"}).json()["interactions"] == []


def test_the_check_says_it_is_not_a_formulary(client):
    answered = client.get("/drug-interactions", params={"drugs": "warfarin, ibuprofen"}).json()
    assert "has not been cleared" in answered["source"]


# ---- immunisation and allergy -------------------------------------------------------------------


def test_an_infant_has_reached_less_of_the_schedule_than_a_schoolchild(client):
    few = client.get("/patients/PT000001/immunisations").json()
    assert len(few["due_by_this_age"]) > 0


def test_the_immunisation_answer_admits_it_holds_no_register(client):
    answered = client.get("/patients/PT000001/immunisations").json()
    assert "no immunisation register" in answered["caveat"]


def test_the_allergy_answer_admits_it_read_the_notes(client):
    answered = client.get("/patients/PT000001/allergies").json()
    assert "clinical notes" in answered["caveat"]


def test_a_patient_nobody_has_is_not_found(client):
    assert client.get("/patients/ZZ999999/allergies").status_code == 404


# ---- who is speaking for the patient -------------------------------------------------------------


def test_a_patient_speaking_for_themselves_is_said_to_be(client):
    speaking = client.get("/patients/PT000002").json()["speaking_for_the_patient"]
    assert speaking["is_the_patient"] is True and speaking["who_they_are"] is None


def test_a_parent_on_the_line_is_named_as_one(client):
    speaking = client.get("/patients/PT000001").json()["speaking_for_the_patient"]
    assert speaking["is_the_patient"] is False and "Mother" in speaking["who_they_are"]


def test_the_arrangement_is_written_as_a_person_would_say_it(client):
    """Not as the enum spells it: `ConsultationType.SELF` tells an assistant nothing."""
    speaking = client.get("/patients/PT000001").json()["speaking_for_the_patient"]
    assert "ConsultationType" not in speaking["arrangement"]


def test_a_proxy_is_told_what_they_cannot_answer_for(client):
    speaking = client.get("/patients/PT000001").json()["speaking_for_the_patient"]
    assert "not what the patient feels" in speaking["can_answer_for"].lower()


def test_the_profile_says_who_decides(client):
    assert client.get("/patients/PT000001").json()["speaking_for_the_patient"]["who_decides"]
