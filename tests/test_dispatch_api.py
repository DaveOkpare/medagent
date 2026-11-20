"""The emergency-dispatch endpoint, and what it refuses to accept."""

import copy

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from data.mpds_protocols import INCIDENT_BY_CONDITION, PROTOCOLS, determinant_code
from medagent.dispatch import router

PRIORITY_LETTERS = "ABCDE"
COMPLETE_REQUEST = {
    "location": {
        "address": "No. 14 Market Road, Aba",
        "coordinates": {"lat": 5.1066, "lng": 7.3667},
    },
    "incident_type": "Altered Level of Consciousness",
    "mpds_code": "31-D-1",
    "patient_status": {"conscious": False, "breathing_normally": False},
    "phone_number": "+234 803 139 4366",
}


@pytest.fixture(scope="module")
def client():
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def _without(path):
    payload = copy.deepcopy(COMPLETE_REQUEST)
    target = payload
    for key in path[:-1]:
        target = target[key]
    del target[path[-1]]
    return payload


def _with(**overrides):
    payload = copy.deepcopy(COMPLETE_REQUEST)
    payload.update(overrides)
    return payload


# ==========================================================================
# A COMPLETE REQUEST
# ==========================================================================

def test_a_complete_request_is_accepted(client):
    response = client.post("/emergency/dispatch", json=COMPLETE_REQUEST)
    assert response.status_code == 200
    body = response.json()
    assert body["accepted"] is True
    assert body["priority"] == "D"
    assert "Unconscious" in body["protocol"]
    assert body["pre_arrival_instructions_expected"] is True


def test_the_same_request_returns_the_same_reference(client):
    first = client.post("/emergency/dispatch", json=COMPLETE_REQUEST).json()
    second = client.post("/emergency/dispatch", json=COMPLETE_REQUEST).json()
    assert first["dispatch_reference"] == second["dispatch_reference"]


def test_an_echo_code_earns_the_immediate_response(client):
    body = client.post("/emergency/dispatch", json=_with(mpds_code="9-E-1")).json()
    assert body["priority"] == "E"
    assert "immediate" in body["response"].lower()


# ==========================================================================
# WHAT IT REFUSES
# ==========================================================================

@pytest.mark.parametrize("path", [
    ("location",), ("incident_type",), ("mpds_code",), ("patient_status",), ("phone_number",),
    ("location", "address"), ("location", "coordinates"),
    ("patient_status", "conscious"), ("patient_status", "breathing_normally"),
])
def test_every_field_is_required(client, path):
    assert client.post("/emergency/dispatch", json=_without(path)).status_code == 422


@pytest.mark.parametrize("address", [
    "Unknown", "N/A", "not provided", "patient's home", "Aba", "???", "  ",
])
def test_an_address_a_crew_cannot_navigate_to_is_refused(client, address):
    payload = copy.deepcopy(COMPLETE_REQUEST)
    payload["location"]["address"] = address
    assert client.post("/emergency/dispatch", json=payload).status_code == 422


@pytest.mark.parametrize("phone_number", ["0803 139 4366", "unknown", "803139", "+", "", "N/A"])
def test_a_number_the_control_room_cannot_ring_is_refused(client, phone_number):
    assert client.post("/emergency/dispatch", json=_with(phone_number=phone_number)).status_code == 422


@pytest.mark.parametrize("mpds_code", ["31D1", "31-Z-1", "99-D-1", "0-D-1", "", "Syncope", "31-D"])
def test_a_determinant_code_that_does_not_resolve_is_refused(client, mpds_code):
    assert client.post("/emergency/dispatch", json=_with(mpds_code=mpds_code)).status_code == 422


@pytest.mark.parametrize("mpds_code", ["1-E-1", "5-E-2", "10-E-1", "31-E-1", "6-F-1", "31-O-1", "31-a-1", "31-Z-1"])
def test_a_priority_the_protocol_does_not_carry_is_refused(client, mpds_code):
    assert client.post("/emergency/dispatch", json=_with(mpds_code=mpds_code)).status_code == 422


@pytest.mark.parametrize("mpds_code", ["1-A-0", "31-D-00", "-D-1", "31-D-", "31--1", "-1-D-1", "031-D-1", "1-D-100"])
def test_a_suboption_that_is_not_one_is_refused(client, mpds_code):
    assert client.post("/emergency/dispatch", json=_with(mpds_code=mpds_code)).status_code == 422


@pytest.mark.parametrize("mpds_code, field_clue", [
    ("99-D-1", "protocol 99"), ("1-E-1", "highest is D"), ("31-O-1", "priority O"), ("1-A-0", "suboption 0"),
])
def test_a_refusal_names_the_field_and_what_is_wrong_with_it(client, mpds_code, field_clue):
    detail = client.post("/emergency/dispatch", json=_with(mpds_code=mpds_code)).json()["detail"]
    assert detail[0]["loc"][-1] == "mpds_code" and field_clue in detail[0]["msg"]


@pytest.mark.parametrize("protocol", sorted(PROTOCOLS))
def test_every_protocols_own_highest_priority_is_accepted_and_the_next_is_not(client, protocol):
    highest = PROTOCOLS[protocol].highest_priority
    assert client.post("/emergency/dispatch", json=_with(mpds_code=f"{protocol}-{highest}-1")).status_code == 200
    above = PRIORITY_LETTERS[PRIORITY_LETTERS.index(highest) + 1:][:1]
    if above:
        assert client.post("/emergency/dispatch", json=_with(mpds_code=f"{protocol}-{above}-1")).status_code == 422


@pytest.mark.parametrize("severity", ["Life Threatening", "Severe", "Moderate", "Mild", "Stable", "N/A"])
def test_every_code_the_generator_writes_is_accepted(client, severity):
    refused = [condition for condition in [*INCIDENT_BY_CONDITION, "A condition with no incident"]
               if client.post("/emergency/dispatch",
                              json=_with(mpds_code=determinant_code(condition, severity))).status_code != 200]
    assert refused == []


def test_a_code_is_dispatched_in_its_canonical_form(client):
    body = client.post("/emergency/dispatch", json=_with(mpds_code=" 9-E-01 ")).json()
    assert body["dispatch_reference"] == client.post("/emergency/dispatch", json=_with(mpds_code="9-E-1")).json()["dispatch_reference"]


@pytest.mark.parametrize("coordinates", [{"lat": 95.0, "lng": 7.0}, {"lat": 5.0, "lng": 200.0}])
def test_coordinates_off_the_globe_are_refused(client, coordinates):
    payload = copy.deepcopy(COMPLETE_REQUEST)
    payload["location"]["coordinates"] = coordinates
    assert client.post("/emergency/dispatch", json=payload).status_code == 422


def test_a_refusal_names_the_field_that_was_wrong(client):
    response = client.post("/emergency/dispatch", json=_with(phone_number="unknown"))
    assert "phone_number" in response.text


# ==========================================================================
# LOOKUPS
# ==========================================================================

def test_the_protocols_can_be_listed(client):
    protocols = client.get("/emergency/protocols").json()
    assert len(protocols) == 33
    assert {"number": 9, "title": "Cardiac or Respiratory Arrest", "highest_priority": "E"} in protocols


def test_the_protocols_can_be_searched(client):
    protocols = client.get("/emergency/protocols", params={"query": "seizure"}).json()
    assert [protocol["number"] for protocol in protocols] == [12]


def test_every_priority_letter_has_a_stated_response(client):
    priorities = client.get("/emergency/priorities").json()
    assert [entry["priority"] for entry in priorities] == ["A", "B", "C", "D", "E"]


def test_a_patients_own_country_gives_its_own_number(client):
    body = client.get("/emergency/number", params={"nationality": "Rwandan"}).json()
    assert body["ambulance"] == "912"
    assert body["country"] == "Rwanda"


def test_an_unknown_country_is_not_given_a_guessed_number(client):
    assert client.get("/emergency/number", params={"nationality": "Atlantean"}).status_code == 404
