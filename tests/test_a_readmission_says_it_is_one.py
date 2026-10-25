"""Letting a second admission for the same illness say that it is a second."""

from typing import Any, Dict, List

from sampling.let_a_readmission_say_it_is_one import (
    it_reaches_back,
    the_readmissions_told,
    the_same_illness,
    the_scene_set_by,
    the_stays_in,
)

PATIENT = {"mrn_no": "PT1", "name": "Claudine Uwase"}


def stay(index: int, offset: str, setting: str = "Inpatient Ward",
         illness: str = "Chronic Heart Failure", diagnosis: str = "Acute decompensated heart "
         "failure", **note: str) -> Dict[str, Any]:
    body = dict(note) or {"subjective": "She is breathless again tonight."}
    return {"metadata": {"event_index": index, "date_offset": offset, "setting": setting,
                         "linked_condition": illness,
                         "diagnoses": [{"name": diagnosis, "icd10_code": "I50.9"}]},
            "note": {"note": body}}


def pair(gap_offsets=("-4 months", "-3 months"), **later: str) -> List[Dict[str, Any]]:
    return [stay(1, gap_offsets[0]), stay(2, gap_offsets[1], **later)]


def test_only_a_stay_counts_as_one() -> None:
    held = the_stays_in([stay(1, "-4 months"), stay(2, "-3 months", "Outpatient Clinic")])
    assert [one["metadata"]["event_index"] for _days, one in held] == [1]


def test_two_stays_for_the_same_illness_are_the_same_illness() -> None:
    assert the_same_illness(stay(1, "-4 months"), stay(2, "-3 months"))
    assert not the_same_illness(stay(1, "-4 months"), stay(2, "-3 months", illness="Malaria"))


def test_each_place_is_spoken_of_as_the_corpus_speaks_of_it() -> None:
    said = the_scene_set_by(stay(1, "-4 months", "Emergency Department"), 35.0, "Claudine")
    assert said.startswith("5 weeks ago Claudine was brought in as an emergency with")
    said = the_scene_set_by(stay(1, "-4 months", "ICU / Intensive Care"), 180.0, "Claudine")
    assert said.startswith("6 months ago Claudine was in intensive care with")
    said = the_scene_set_by(stay(1, "-4 months", "Inpatient Ward"), 21.0, "Claudine")
    assert said.startswith("3 weeks ago Claudine was admitted to the ward with")


def test_the_sentence_names_the_earlier_stays_own_diagnosis() -> None:
    said = the_scene_set_by(stay(1, "-4 months", diagnosis="Pulmonary oedema"), 30.0, "Claudine")
    assert "with Pulmonary oedema, and that admission is the background" in said


def test_a_readmission_is_opened_on_the_stay_before_it() -> None:
    encounters = pair()
    assert the_readmissions_told(PATIENT, encounters) == 1
    assert encounters[1]["note"]["note"]["subjective"].startswith(
        "4 weeks ago Claudine was admitted to the ward with")


def test_one_event_moving_wards_is_not_a_readmission() -> None:
    encounters = [stay(1, "-31 days", "Emergency Department"), stay(2, "-30 days")]
    assert the_readmissions_told(PATIENT, encounters) == 0


def test_a_stay_more_than_a_year_later_is_left_alone() -> None:
    assert the_readmissions_told(PATIENT, pair(("-20 months", "-3 months"))) == 0


def test_a_different_illness_is_left_alone() -> None:
    encounters = [stay(1, "-4 months"), stay(2, "-3 months", illness="Malaria")]
    assert the_readmissions_told(PATIENT, encounters) == 0


def test_a_note_that_says_it_is_a_relapse_is_left_alone() -> None:
    assert the_readmissions_told(PATIENT, pair(
        subjective="This is a relapse of the failure treated in March.")) == 0


def test_a_note_reaching_back_to_this_illness_is_left_alone() -> None:
    assert the_readmissions_told(PATIENT, pair(
        subjective="She has a history of heart failure admissions.")) == 0


def test_a_return_precaution_is_not_a_history() -> None:
    """"Seek care if a recurrent fever develops" reaches forward, not back."""
    encounters = pair(subjective="She is breathless again.",
                      plan="Return at once if recurrent fever or breathlessness develops.")
    assert the_readmissions_told(PATIENT, encounters) == 1


def test_the_duration_of_this_illness_is_not_a_history() -> None:
    """"Over the past three days" dates this episode, not an earlier one."""
    encounters = pair(subjective="Over the past three days she has not kept food down.")
    assert the_readmissions_told(PATIENT, encounters) == 1


def test_a_note_already_setting_the_scene_keeps_the_one_it_has() -> None:
    encounters = pair(subjective="3 weeks ago Claudine was in intensive care with Malaria, and "
                                 "that admission is the background to this consultation. She is "
                                 "breathless again.")
    assert the_readmissions_told(PATIENT, encounters) == 0


def test_a_narrative_takes_the_sentence_where_there_is_no_subjective() -> None:
    encounters = pair(hospital_course_narrative="Day 1: she arrived breathless.")
    assert the_readmissions_told(PATIENT, encounters) == 1
    assert "admitted to the ward with" in encounters[1]["note"]["note"][
        "hospital_course_narrative"]


def test_it_settles() -> None:
    encounters = pair()
    the_readmissions_told(PATIENT, encounters)
    assert the_readmissions_told(PATIENT, encounters) == 0


def test_a_record_of_three_stays_opens_each_on_the_one_before() -> None:
    encounters = [stay(1, "-5 months"), stay(2, "-4 months"), stay(3, "-3 months")]
    told = the_readmissions_told(PATIENT, encounters)
    assert told == 2
    assert all("admitted to the ward with" in one["note"]["note"]["subjective"]
               for one in encounters[1:])
    assert not it_reaches_back(encounters[0])


def test_the_stay_it_opens_on_is_the_last_one_not_the_first() -> None:
    """A third admission is read against the second, which is a month back, not the first."""
    encounters = [stay(1, "-5 months"), stay(2, "-4 months"), stay(3, "-3 months")]
    the_readmissions_told(PATIENT, encounters)
    assert encounters[2]["note"]["note"]["subjective"].startswith("4 weeks ago")
