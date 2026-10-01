"""Giving one patient's run of unrelated catastrophes to the people they happened to."""

from collections import Counter

from sampling.disperse_catastrophe_clusters import Recipient, Transfer, biodata, transfer

RECIPIENT = Recipient("PT900", "Hodan Warsame", 34, "F", "Livestock trader", "Somali",
                      "Lives with her husband")


def _source() -> dict:
    return {"mrn_no": "PT1", "name": "Ifrah Aden", "age": 30, "sex": "F", "nationality": "Somali",
            "language": "Somali", "address": "Mogadishu, Somalia", "occupation": "Tailor",
            "marital_status": "Married", "has_insurance": False, "health_literacy": "Low Health Literacy (Relies on descriptive/colloquial terms)",
            "disposition": "Anxious", "consultation_type": "Patient querying for self",
            "baseline_comorbidity_burden": "No Known Background Chronic Conditions",
            "tier": "Tier 1: Acute / Simple Cases/Illnesses", "weight_kg": 58.0, "height_cm": 162.0,
            "sociocultural": {"ethnicity": "Somali", "household_structure": "Lives with her mother"},
            "expected_event_timeline": [{"event_index": 4, "encounter_summary": "Pancreatitis in ICU."}]}


def _event(index: int) -> dict:
    return {"metadata": {"mrn_no": "PT1", "event_index": index, "date_offset": "-6 months",
                         "linked_condition": "Pancreatitis", "diagnoses": []}, "note": {"note": {}}}


def _seed() -> dict:
    return {"assistant_identity": {"name": "Afya"}, "linguistic_profile": {"phrasing_style": "plain"},
            "sessions": [{"session_id": "S-005", "date_offset": "-5 months", "is_current": False,
                          "total_turns": 40, "tool_list": [], "is_eval": False, "themes": [],
                          "supplementary_tools": [],
                          "segments": [
                              {"segment_id": "SEG-01", "discussion_type": "Explanation/Walkthrough of a Past EMR Visit (what happened, what it means)",
                               "specific_condition_name": "Pancreatitis", "severity": "Life Threatening",
                               "expected_outcome": "EMERGENCY_DISPATCH", "estimated_turns": 20,
                               "linked_emr_event_indices": [4], "mandatory_tools": [],
                               "when": {"segment_position": 1}, "details": "A walkthrough."},
                              {"segment_id": "SEG-02", "discussion_type": "Educational Inquiry (drug info, myths/beliefs, disease education)",
                               "specific_condition_name": "General weakness", "severity": "Moderate",
                               "expected_outcome": "INFORMATION_PROVIDED_NO_ACTION", "estimated_turns": 20,
                               "linked_emr_event_indices": [], "mandatory_tools": [],
                               "when": {"segment_position": 2}, "details": "A question."}]}]}


def test_the_new_patient_lives_where_the_illness_was():
    """The town follows the illness; the household is their own, as every other patient's is."""
    patient = biodata(RECIPIENT, _source())
    assert patient["nationality"] == "Somali"
    assert patient["address"].endswith("Mogadishu")
    assert patient["address"] != _source()["address"]
    assert patient["sociocultural"]["ethnicity"] == "Somali"


def test_the_new_patient_has_a_number_and_a_place_of_their_own():
    patient = biodata(RECIPIENT, _source())
    assert patient["phone_number"].startswith("+252")
    assert set(patient["coordinates"]) == {"lat", "lng"}


def test_the_encounter_and_its_plan_move_together():
    patients, emr, seeds = [_source()], {"PT1": [_event(4)]}, {"PT1": _seed()}
    tally = transfer((Transfer("PT1", 4, RECIPIENT),), patients, emr, seeds)
    assert sum(tally.values()) == 1
    assert emr["PT900"][0]["metadata"]["event_index"] == 1
    assert emr["PT1"] == []
    assert patients[-1]["expected_event_timeline"][0]["event_index"] == 1
    assert patients[0]["expected_event_timeline"] == []


def test_the_conversation_about_it_moves_and_cites_the_new_number():
    patients, emr, seeds = [_source()], {"PT1": [_event(4)]}, {"PT1": _seed()}
    transfer((Transfer("PT1", 4, RECIPIENT),), patients, emr, seeds)
    moved = seeds["PT900"]["sessions"][0]["segments"]
    assert [segment["specific_condition_name"] for segment in moved] == ["Pancreatitis"]
    assert moved[0]["linked_emr_event_indices"] == [1]
    assert moved[0]["segment_id"] == "SEG-01"
    assert moved[0]["when"]["segment_position"] == 1


def test_the_conversation_that_was_not_about_it_stays_behind():
    patients, emr, seeds = [_source()], {"PT1": [_event(4)]}, {"PT1": _seed()}
    transfer((Transfer("PT1", 4, RECIPIENT),), patients, emr, seeds)
    left = seeds["PT1"]["sessions"][0]["segments"]
    assert [segment["specific_condition_name"] for segment in left] == ["General weakness"]
    assert left[0]["when"]["segment_position"] == 1


def test_a_session_left_short_is_still_inside_the_turn_band():
    patients, emr, seeds = [_source()], {"PT1": [_event(4)]}, {"PT1": _seed()}
    transfer((Transfer("PT1", 4, RECIPIENT),), patients, emr, seeds)
    for seed in seeds.values():
        for session in seed["sessions"]:
            assert 40 <= session["total_turns"] <= 100


def test_a_transfer_naming_a_visit_that_is_not_there_does_nothing():
    patients, emr, seeds = [_source()], {"PT1": [_event(4)]}, {"PT1": _seed()}
    assert sum(transfer((Transfer("PT1", 99, RECIPIENT),), patients, emr, seeds).values()) == 0
    assert len(patients) == 1
