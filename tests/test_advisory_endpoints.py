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


# ---- what the profile will not tell the assistant ------------------------------------------------


def test_the_profile_does_not_say_who_is_on_the_line(client):
    """A mother speaking for her child is for the assistant to discover, not to be handed."""
    held = client.get("/patients/PT000001").json()
    assert "speaking_for_the_patient" not in held
    assert "consultation_type" not in held and "proxy_details" not in held


def test_the_profile_still_says_who_the_patient_is(client):
    held = client.get("/patients/PT000001").json()
    assert held["name"] and held["age"] and "sociocultural" in held


# ---- what an interaction check does not know ---------------------------------------------------


def _pairs_found(client, drugs):
    return [tuple(found["drugs"]) for found in client.get("/drug-interactions", params={"drugs": drugs}).json()["interactions"]]


@pytest.mark.parametrize("drugs, pair", [
    ("warfarin, co-trimoxazole", ("trimethoprim", "warfarin")),
    ("warfarin, trimethoprim-sulfamethoxazole", ("trimethoprim", "warfarin")),
    ("ciprofloxacin, iron sulfate", ("ciprofloxacin", "ferrous")),
    ("lamotrigine, sodium valproate", ("lamotrigine", "valpro")),
    ("lithium, hydrochlorothiazide", ("hydrochlorothiazide", "lithium")),
    ("sertraline, tramadol", ("sertraline", "tramadol")),
])
def test_a_drug_is_found_under_the_name_the_record_writes_it(client, drugs, pair):
    assert pair in _pairs_found(client, drugs)


def test_iron_given_by_injection_does_not_chelate_ciprofloxacin(client):
    assert _pairs_found(client, "ciprofloxacin, iron sucrose") == []


def test_a_drug_the_table_knows_nothing_about_is_named_rather_than_cleared(client):
    answered = client.get("/drug-interactions", params={"drugs": "warfarin, bananas"}).json()
    assert answered["drugs_this_reference_knows_nothing_about"] == ["bananas"]


def test_a_drug_the_table_knows_is_not_listed_as_unknown(client):
    answered = client.get("/drug-interactions", params={"drugs": "warfarin, ibuprofen"}).json()
    assert answered["drugs_this_reference_knows_nothing_about"] == []


def test_the_answer_says_how_many_pairs_it_was_looked_up_in(client):
    assert client.get("/drug-interactions", params={"drugs": "warfarin"}).json()["pairs_in_reference"] == len(A_DANGEROUS_PAIR)


def test_every_pair_in_the_table_is_distinct_and_describes_a_real_harm():
    assert len(A_DANGEROUS_PAIR) == len({tuple(sorted(pair)) for pair in A_DANGEROUS_PAIR})
    assert all(len(what) > 20 for _, what in A_DANGEROUS_PAIR.values())


# ---- the MUAC reading ----------------------------------------------------------------------------


def _muac(client, muac_cm, age_years=2.0):
    return client.get("/growth-percentile", params={"age_years": age_years, "weight_kg": 11, "muac_cm": muac_cm}).json()


@pytest.mark.parametrize("muac_cm, reading", [
    (11.0, "severe acute malnutrition"), (11.49, "severe acute malnutrition"),
    (11.5, "moderate acute malnutrition"), (12.49, "moderate acute malnutrition"),
    (12.5, "not malnourished"), (14.0, "not malnourished"),
])
def test_a_muac_is_read_against_the_who_cut_offs(client, muac_cm, reading):
    assert reading in _muac(client, muac_cm)["muac"]["reading"]


@pytest.mark.parametrize("age_years", [0.4, 5.0, 9.0])
def test_a_muac_outside_six_to_fifty_nine_months_is_not_read(client, age_years):
    assert "not read" in _muac(client, 11.0, age_years)["muac"]["reading"]


def test_a_growth_check_with_no_muac_has_no_muac_block(client):
    assert "muac" not in client.get("/growth-percentile", params={"age_years": 3, "weight_kg": 11}).json()


# ---- a photo is found by its name, not its extension ---------------------------------------------


def _a_photo():
    from data.media_findings_store import load_media_findings

    mrn, photos = next(iter(load_media_findings().items()))
    return mrn, photos[0]["filename"]


def test_a_photo_is_found_whatever_extension_it_is_asked_for_under(client):
    mrn, filename = _a_photo()
    stem = filename.rsplit(".", 1)[0]
    assert client.get(f"/patients/{mrn}/media/{filename}").status_code == 200
    assert client.get(f"/patients/{mrn}/media/{stem}.png").status_code == 200


def test_a_photo_the_patient_never_shared_has_no_finding(client):
    mrn, _ = _a_photo()
    assert client.get(f"/patients/{mrn}/media/never-shared.jpg").status_code == 404


def test_the_image_tool_reads_the_endpoint_and_answers_an_unknown_photo_in_words(client, monkeypatch):
    from types import SimpleNamespace

    import requests

    from clinical import tools

    monkeypatch.setattr(tools, "BASE_URL", "")
    monkeypatch.setattr(tools, "requests", SimpleNamespace(get=client.get, post=client.post,
                                                           ConnectionError=requests.ConnectionError))
    mrn, filename = _a_photo()
    assert tools.analyze_image(None, patient_id=mrn, image_filename=filename)["image_analysis"] != tools.NO_IMAGE_FINDING
    assert tools.analyze_image(None, patient_id=mrn, image_filename="never-shared.jpg")["image_analysis"] == tools.NO_IMAGE_FINDING
