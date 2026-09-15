"""Patient-level EMR preparation steps of the session-integrity fixer."""

from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.emr_encounter_builder import EncounterBuilder
from sampling.fix_session_integrity import fit_timeline_after_birth, harmonise_encounters_with_background
from sampling.integrity_corrections import PatientState
from sampling.integrity_rules import DAYS_PER_YEAR


def _event(index, condition, date_offset="-6 months"):
    return {"metadata": {"event_index": index, "date_offset": date_offset, "linked_condition": condition},
            "_plan_item": {"linked_condition": condition}}


def _patient(age=35.0, conditions=()):
    return {"mrn_no": "PT1", "age": age, "sex": "F", "medical_conditions": list(conditions)}


def test_encounter_excluded_by_background_is_renamed_and_queued_for_rebuild():
    event = _event(3, "Recurrent Depressive Disorder")
    state = PatientState(patient=_patient(conditions=["Bipolar Disorder"]), events=[event])
    builder = EncounterBuilder()
    harmonise_encounters_with_background(state, builder)
    assert event["metadata"]["linked_condition"] == event["_plan_item"]["linked_condition"] == "Bipolar Disorder"
    assert builder.queued_for_rebuild("PT1") == {3}


def test_compatible_encounter_is_left_alone():
    event = _event(1, "Hypertension")
    state = PatientState(patient=_patient(conditions=["Bipolar Disorder"]), events=[event])
    harmonise_encounters_with_background(state, EncounterBuilder())
    assert event["metadata"]["linked_condition"] == "Hypertension" and state.changes == []


def test_encounters_before_birth_are_removed():
    infant = _patient(age=0.2)
    before_birth, after_birth = _event(1, "Neonatal Fever", "-1 year"), _event(2, "Neonatal Fever", "-1 month")
    state = PatientState(patient=infant, events=[before_birth, after_birth])
    fit_timeline_after_birth(state, {"sessions": []})
    assert state.events == [after_birth]


def test_chats_are_moved_inside_an_infants_lifetime():
    infant = _patient(age=0.2)
    record = {"sessions": [{"date_offset": "-6 months"}, {"date_offset": "-2 days"}]}
    fit_timeline_after_birth(PatientState(patient=infant, events=[]), record)
    oldest_days = parse_date_offset_days_ago(record["sessions"][0]["date_offset"])
    assert oldest_days < infant["age"] * DAYS_PER_YEAR
