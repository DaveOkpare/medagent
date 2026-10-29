"""An outbreak is named only where the illness breaks out, and only where it does not is it moved.

Covers `let_the_illness_belong_where_the_patient_lives`, including the two Chadian conversations it
renamed on its first run although their people live in the belt. The epidemic those two charts
record in nine places is restored, and the list of belt peoples gains the Toubou so it cannot
happen again.
"""

import json
import pathlib

from sampling.let_the_illness_belong_where_the_patient_lives import (
    AS_IT_HAPPENS_ELSEWHERE,
    AS_IT_HAPPENS_IN_THE_BELT,
    AS_THE_BELT_IS_HOME_TO_THEM_AFTER_ALL,
    A_CLAIM_OF_SPREAD,
    ILLNESSES_RESTORED_TO_A_BELT_PEOPLE,
    THE_BELT_IS_HOME_TO,
    as_it_belongs,
    lives_in_the_belt,
    the_epidemic_this_pass_took_away,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": ("patients.json", "session_seeds.json", "emr.json"),
           "eval": ("patient_eval.json", "session_seeds_eval.json", "emr_eval.json")}
THE_RECAPS = "past_session_summaries.json"
A_BELT_PEOPLE = {"sociocultural": {"ethnicity": "Toubou"}, "nationality": "Chadian"}
A_FOREST_PEOPLE = {"sociocultural": {"ethnicity": "Igbo"}, "nationality": "Nigerian"}


def the_segments():
    """Every segment in either cohort, with its patient and the sitting it belongs to."""
    for patient_file, seed_file, _ in COHORTS.values():
        people = {one["mrn_no"]: one
                  for one in json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))}
        seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
        for mrn, record in seeds.items():
            patient = people.get(mrn)
            if patient is None:
                continue
            for session in record.get("sessions") or ():
                for segment in session.get("segments") or ():
                    yield mrn, session, segment, patient


def test_the_belt_is_home_to_the_toubou():
    """Chad is one of the belt's worst-hit countries and every Chadian people here lives in it."""
    assert lives_in_the_belt(A_BELT_PEOPLE)
    assert not lives_in_the_belt(A_FOREST_PEOPLE)


def test_no_conversation_claims_an_outbreak_where_the_illness_does_not_break_out():
    claimed = [(mrn, segment["segment_id"], segment["specific_condition_name"])
               for mrn, _, segment, patient in the_segments()
               if as_it_belongs(str(segment["specific_condition_name"]), patient)]
    assert claimed == []


def test_the_restored_conversations_name_the_epidemic_their_charts_record():
    named = {(mrn, session["session_id"], segment["segment_id"]):
             segment["specific_condition_name"]
             for mrn, session, segment, _ in the_segments()}
    for reading in AS_THE_BELT_IS_HOME_TO_THEM_AFTER_ALL:
        assert named[reading] == AS_IT_HAPPENS_IN_THE_BELT, reading


def test_the_recap_of_a_restored_conversation_names_it_too():
    recaps = json.loads((DATA_DIR / THE_RECAPS).read_text(encoding="utf-8"))
    for mrn, session_id, _ in AS_THE_BELT_IS_HOME_TO_THEM_AFTER_ALL:
        said = next(recap for recap in recaps[mrn] if recap["session_id"] == session_id)
        assert AS_IT_HAPPENS_IN_THE_BELT in said["topics"]
        assert AS_IT_HAPPENS_ELSEWHERE not in said["topics"]


def test_only_those_two_conversations_are_restored():
    assert len(AS_THE_BELT_IS_HOME_TO_THEM_AFTER_ALL) == ILLNESSES_RESTORED_TO_A_BELT_PEOPLE


def test_the_only_epidemic_meningitis_charts_are_the_restored_patients():
    """The charts are what decides this: nobody else's visit names an epidemic meningitis."""
    recorded = set()
    for patient_file, _, emr_file in COHORTS.values():
        del patient_file
        for mrn, events in json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")).items():
            for event in events:
                for found in event["metadata"].get("diagnoses") or ():
                    if "mening" in found["name"].lower() and A_CLAIM_OF_SPREAD.search(
                            found["name"]):
                        recorded.add(mrn)
    assert recorded == {mrn for mrn, _, _ in AS_THE_BELT_IS_HOME_TO_THEM_AFTER_ALL}


def test_a_restore_is_offered_only_to_the_conversations_it_names():
    patient = dict(A_BELT_PEOPLE, mrn_no="EV000281")
    segment = {"segment_id": "SEG-01", "specific_condition_name": AS_IT_HAPPENS_ELSEWHERE}
    assert the_epidemic_this_pass_took_away(
        patient, {"session_id": "S-005"}, segment) == AS_IT_HAPPENS_IN_THE_BELT
    assert the_epidemic_this_pass_took_away(patient, {"session_id": "S-009"}, segment) is None


def test_a_restore_is_refused_where_the_people_do_not_live_in_the_belt():
    patient = dict(A_FOREST_PEOPLE, mrn_no="EV000281")
    segment = {"segment_id": "SEG-01", "specific_condition_name": AS_IT_HAPPENS_ELSEWHERE}
    assert the_epidemic_this_pass_took_away(patient, {"session_id": "S-005"}, segment) is None


def test_a_conversation_about_another_illness_is_not_restored():
    patient = dict(A_BELT_PEOPLE, mrn_no="EV000281")
    segment = {"segment_id": "SEG-01", "specific_condition_name": "Typhoid fever"}
    assert the_epidemic_this_pass_took_away(patient, {"session_id": "S-005"}, segment) is None


def test_the_roster_reads_a_people_whatever_the_record_capitalizes():
    assert THE_BELT_IS_HOME_TO.search("TOUBOU")
    assert THE_BELT_IS_HOME_TO.search("Tuareg")
