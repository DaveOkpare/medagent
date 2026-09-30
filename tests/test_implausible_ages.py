"""Bringing an age back inside what the patient's own illness allows."""

from sampling.settle_implausible_ages import Correction, settle_age

SICKLE_CELL = Correction("PT1", "Sickle Cell Disease", 61, "sickle cell disease")


def _patient(age: int) -> dict:
    return {"mrn_no": "PT1", "age": age, "consultation_type": "Younger sibling querying for an elderly sibling",
            "proxy_details": "Younger sibling presenting history for their 77-year-old sibling"}


def _event(condition: str, note: str) -> dict:
    return {"metadata": {"event_index": 1, "linked_condition": condition},
            "note": {"note": {"subjective": note}}}


def test_the_age_moves_to_what_the_illness_allows():
    patient = _patient(77)
    settle_age(patient, [], SICKLE_CELL)
    assert patient["age"] == 61


def test_the_age_the_persona_repeats_in_prose_follows():
    patient = _patient(77)
    settle_age(patient, [], SICKLE_CELL)
    assert "61-year-old" in patient["proxy_details"]


def test_the_consultation_type_is_left_alone_because_it_is_a_fixed_vocabulary():
    patient = _patient(77)
    settle_age(patient, [], SICKLE_CELL)
    assert patient["consultation_type"] == "Younger sibling querying for an elderly sibling"


def test_the_framing_that_calls_her_elderly_follows_in_the_free_text():
    patient = _patient(77)
    patient["proxy_details"] = "Younger sibling presenting for an elderly sibling, 77-year-old"
    settle_age(patient, [], SICKLE_CELL)
    assert "elderly" not in patient["proxy_details"]
    assert "61-year-old" in patient["proxy_details"]


def test_a_visit_titled_for_an_elderly_patient_is_retitled():
    event = _event("Pressure ulcers in a bedridden elderly patient", "Seen on the ward.")
    settle_age(_patient(77), [event], SICKLE_CELL)
    assert event["metadata"]["linked_condition"] == "Pressure ulcers in a bedridden older patient"


def test_a_visit_titled_for_the_elderly_is_retitled():
    event = _event("Falls risk assessment in the elderly", "Seen in clinic.")
    settle_age(_patient(77), [event], SICKLE_CELL)
    assert event["metadata"]["linked_condition"] == "Falls risk assessment in an older adult"


def test_an_age_a_note_states_is_restated():
    event = _event("Chronic Kidney Disease", "A 77-year-old woman attends for review.")
    settle_age(_patient(77), [event], SICKLE_CELL)
    assert "61-year-old" in event["note"]["note"]["subjective"]


def test_a_patient_already_at_the_settled_age_is_left_alone():
    patient = _patient(61)
    assert settle_age(patient, [], SICKLE_CELL) == 0
    assert "77-year-old" in patient["proxy_details"]
