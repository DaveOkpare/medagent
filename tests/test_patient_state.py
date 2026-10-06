"""The state the assistant keeps about the patient it is talking to."""

from agentinstruct.session_store import SessionStore
from clinical.patient_state import THE_PATIENT_STATE, recalled, remembered
from clinical.tools import get_user_data, update_user_data

AN_ALLERGY = [{"drug": "penicillin", "reaction": "rash"}]


def store() -> SessionStore:
    held = SessionStore()
    update_user_data(held, field="cc", value="burning on passing urine for 3 days")
    update_user_data(held, field="alg", value=AN_ALLERGY)
    return held


# ---- what the state holds -------------------------------------------------------------------------


def test_every_field_says_what_belongs_in_it():
    assert all(means.strip() for means in THE_PATIENT_STATE.values())


def test_the_fields_a_consultation_turns_on_are_all_there():
    assert {"cc", "alg", "meds", "pmh", "psh", "pgh", "inv", "chr", "dhx", "sdoh"} <= set(THE_PATIENT_STATE)


def test_the_names_are_short_enough_to_be_worth_reading_back():
    assert all(len(name) <= 5 for name in THE_PATIENT_STATE)


# ---- writing ----------------------------------------------------------------------------------------


def test_a_fact_is_held_under_its_field():
    held = store()
    assert held.patient_state["cc"].startswith("burning")


def test_a_field_takes_whatever_shape_the_fact_needs():
    held = store()
    update_user_data(held, field="meds", value={"metformin": "500 mg bd"})
    assert held.patient_state["alg"] == AN_ALLERGY
    assert held.patient_state["meds"] == {"metformin": "500 mg bd"}


def test_writing_a_field_again_replaces_it():
    """A state kept current, not a log of everything the assistant was ever told."""
    held = store()
    update_user_data(held, field="cc", value="now also fever")
    assert held.patient_state["cc"] == "now also fever"


def test_writing_nothing_forgets_the_field():
    held = store()
    assert update_user_data(held, field="alg", value="") == "Forgot alg."
    assert "alg" not in held.patient_state


def test_a_field_this_state_does_not_hold_is_refused_with_the_ones_it_does():
    held = store()
    answered = update_user_data(held, field="favourite_colour", value="blue")
    assert "no such field" in answered and "cc" in answered


# ---- reading -----------------------------------------------------------------------------------------


def test_one_field_can_be_read_on_its_own():
    assert get_user_data(store(), "PT1", "alg")["patient_state"] == {"alg": AN_ALLERGY}


def test_the_whole_state_can_be_read_at_once():
    assert set(get_user_data(store(), "PT1")["patient_state"]) == {"cc", "alg"}


def test_a_read_says_which_fields_are_held():
    assert get_user_data(store(), "PT1", "alg")["fields_held"] == ["alg", "cc"]


def test_a_field_never_written_reads_as_nothing_rather_than_an_error():
    assert get_user_data(store(), "PT1", "psh")["patient_state"] == {}


def test_reading_a_field_this_state_does_not_hold_is_refused():
    assert "no such field" in get_user_data(store(), "PT1", "favourite_colour")["error"]


def test_a_field_name_is_read_however_it_is_capitalised():
    assert recalled({"alg": AN_ALLERGY}, "ALG")[0] == {"alg": AN_ALLERGY}


# ---- what the session carries ---------------------------------------------------------------------------


def test_the_state_travels_with_the_session_scratchpad():
    assert get_user_data(store(), "PT1")["patient_state"] == store().as_json()["patient_state"]


def test_a_session_that_learned_nothing_carries_no_state():
    assert "patient_state" not in SessionStore().as_json()


def test_clearing_a_session_forgets_the_patient_too():
    held = store()
    held.clear()
    assert held.patient_state == {}


def test_a_write_is_still_recorded_as_a_call():
    assert store().entries("update_user_data")[0]["field"] == "cc"
