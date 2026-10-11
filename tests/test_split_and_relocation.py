"""Holding patients out of training whole, and moving a conversation onto a patient who could have had it."""

import random

from sampling.mark_train_validation_split import held_out_patients, patient_stratum
from sampling.move_the_unrelated_chats_out import a_patient_beside, is_groundless


def patient(mrn: str, tier: str = "Tier 1: Acute / Simple Cases/Illnesses", notes: bool = True) -> dict:
    return {"mrn_no": mrn, "tier": tier, "has_clinical_notes": notes, "name": f"Someone {mrn}",
            "nationality": "Rwandan", "sex": "M", "age": 14, "address": "Umudugudu 92, Nyagatare",
            "coordinates": {"lat": -1.3, "lng": 30.3}, "phone_number": "+250 78 000 0000",
            "medical_conditions": ["Asthma"], "expected_num_encounters": 13,
            "expected_event_timeline": [{"event_index": 1}]}


def session(*links) -> dict:
    return {"session_id": "S-035",
            "segments": [{"segment_id": "SEG-01", "linked_emr_event_indices": list(links),
                          "linked_past_session_ids": []}]}


# ---- holding a patient out whole --------------------------------------------------------------


def test_a_patient_is_filed_by_what_their_sessions_can_be_about():
    assert patient_stratum(patient("PT1")) == ("Tier 1: Acute / Simple Cases/Illnesses", True)


def test_a_tenth_of_each_stratum_is_held_out():
    cohort = [patient(f"PT{n:03d}") for n in range(100)]
    assert len(held_out_patients(cohort, 0.10, random.Random(1))) == 10


def test_the_same_seed_holds_out_the_same_patients():
    cohort = [patient(f"PT{n:03d}") for n in range(100)]
    assert (held_out_patients(cohort, 0.10, random.Random(7))
            == held_out_patients(cohort, 0.10, random.Random(7)))


def test_a_stratum_is_held_out_in_its_own_proportion():
    """Otherwise validation measures a mix the training distribution does not contain."""
    cohort = ([patient(f"PT{n:03d}") for n in range(80)]
              + [patient(f"PX{n:03d}", notes=False) for n in range(20)])
    held = held_out_patients(cohort, 0.10, random.Random(3))
    assert sum(1 for mrn in held if mrn.startswith("PX")) == 2


def test_holding_none_out_holds_none():
    assert held_out_patients([patient("PT1")], 0.0, random.Random(1)) == set()


# ---- moving a conversation ----------------------------------------------------------------------


def test_a_session_citing_nothing_can_move():
    assert is_groundless(session())


def test_a_session_citing_a_visit_cannot():
    """It belongs to whoever owns the visit; carrying it across takes the citation nowhere."""
    assert not is_groundless(session(3))


def test_the_new_patient_is_of_the_same_country_and_kind():
    minted = a_patient_beside(patient("PT1"), [patient("PT1")], "seed")
    assert minted["nationality"] == "Rwandan" and minted["age"] == 14


def test_the_new_patient_carries_nothing_of_the_old_one_s_identity():
    source = patient("PT1")
    minted = a_patient_beside(source, [source], "seed")
    assert minted["mrn_no"] != source["mrn_no"] and minted["name"] != source["name"]


def test_the_new_patient_has_a_number_on_their_own_country_s_network():
    minted = a_patient_beside(patient("PT1"), [patient("PT1")], "seed")
    assert minted["phone_number"].startswith("+250 ")


def test_the_new_patient_has_no_clinical_record():
    """What moves to them is grounded in no visit, so they have none to be grounded in."""
    minted = a_patient_beside(patient("PT1"), [patient("PT1")], "seed")
    assert minted["has_clinical_notes"] is False and minted["expected_event_timeline"] == []


def test_the_same_move_mints_the_same_person_twice():
    source = patient("PT1")
    assert (a_patient_beside(source, [source], "seed")["name"]
            == a_patient_beside(source, [source], "seed")["name"])


# ---- what moving a conversation must not break ----------------------------------------------------

from sampling.move_the_unrelated_chats_out import renamed_throughout, the_last_session_is_current  # noqa: E402


def test_the_conversation_takes_the_new_patient_s_name():
    """A chat that calls the patient by somebody else's name is the defect this move avoids."""
    moved = {"segments": [{"details": "Theoneste Mukandayisenga opens with a sore ankle. Theoneste is 14."}]}
    renamed_throughout(moved, "Theoneste Mukandayisenga", "Jean Claude Ntirenganya")
    assert "Theoneste" not in moved["segments"][0]["details"]
    assert "Jean Claude" in moved["segments"][0]["details"]


def test_a_given_name_on_its_own_moves_too():
    moved = {"segments": [{"details": "Theoneste says it hurts."}]}
    renamed_throughout(moved, "Theoneste Mukandayisenga", "Jean Claude Ntirenganya")
    assert moved["segments"][0]["details"] == "Jean Claude says it hurts."


def test_a_record_left_without_a_current_session_gets_one():
    """Taking a conversation away can take the current one, and nobody is talking to that record."""
    record = {"sessions": [{"session_id": "S-001"}, {"session_id": "S-002"}]}
    the_last_session_is_current(record)
    assert record["sessions"][-1]["is_current"] is True


def test_a_record_that_still_has_a_current_session_is_left_alone():
    record = {"sessions": [{"session_id": "S-001", "is_current": True}, {"session_id": "S-002"}]}
    the_last_session_is_current(record)
    assert record["sessions"][-1].get("is_current") is None
