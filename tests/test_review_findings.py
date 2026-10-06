"""Correcting the three findings a clinical review of the corpus confirmed."""

from sampling.correct_what_the_review_found import (
    AN_OCCUPATION_FROM_ELSEWHERE,
    THE_REVIEWS_THAT_FOLLOWED,
    WHERE_A_ROUTINE_REVIEW_BELONGS,
    _side_corrected,
    occupations_put_in_their_country,
    reviews_moved_before_the_admission,
    sides_corrected,
)


def visit(index: int, offset: str, objective: str = "Reviewed.") -> dict:
    return {"metadata": {"event_index": index, "date_offset": offset, "diagnoses": []},
            "note": {"note": {"objective": objective}}}


def seed(*details: str) -> dict:
    return {"sessions": [{"session_id": "S-011", "date_offset": "-2 weeks",
                          "segments": [{"segment_id": "SEG-01", "details": text} for text in details]}]}


def test_a_hemiparesis_moves_to_the_side_the_lesion_puts_it_on() -> None:
    assert _side_corrected("Left hemiparesis with power 4/5") == "Right hemiparesis with power 4/5"


def test_the_correction_keeps_the_casing_it_found() -> None:
    assert _side_corrected("exam: left hemiparesis") == "exam: right hemiparesis"


def test_the_hemisphere_the_imaging_saw_is_not_moved() -> None:
    """The lesion is on the left and the weakness on the right; only the weakness was ever wrong."""
    written = "late sequelae of left hemispheric ischaemic stroke"
    assert _side_corrected(written) == written


def test_a_weakness_already_on_the_right_is_left_alone() -> None:
    assert _side_corrected("Right hemiparesis") == "Right hemiparesis"


def test_a_left_that_is_not_a_weakness_is_left_alone() -> None:
    assert _side_corrected("pain in the left knee") == "pain in the left knee"


def test_notes_and_conversations_are_both_corrected() -> None:
    encounters = [visit(2, "-14 months", "Neurological exam: left hemiparesis.")]
    record = seed("Left hemiparesis with power 4/5.", "No weakness described.")
    assert sides_corrected(encounters, record) == 2
    assert "right hemiparesis" in encounters[0]["note"]["note"]["objective"]
    assert record["sessions"][0]["segments"][0]["details"].startswith("Right hemiparesis")


def test_a_record_with_nothing_to_correct_reports_nothing() -> None:
    assert sides_corrected([visit(1, "-1 month")], seed("Nothing about sides.")) == 0


def test_the_routine_reviews_are_put_before_the_admission() -> None:
    encounters = [visit(index, "-14 days") for index in THE_REVIEWS_THAT_FOLLOWED]
    encounters.append(visit(2, "-21 days"))
    assert reviews_moved_before_the_admission(encounters, seed()) == len(THE_REVIEWS_THAT_FOLLOWED)
    assert {item["metadata"]["date_offset"] for item in encounters[:-1]} == {WHERE_A_ROUTINE_REVIEW_BELONGS}


def test_the_admission_itself_does_not_move() -> None:
    admission = visit(2, "-21 days")
    reviews_moved_before_the_admission([admission], seed())
    assert admission["metadata"]["date_offset"] == "-21 days"


def test_the_conversation_about_a_review_follows_it() -> None:
    record = seed()
    reviews_moved_before_the_admission([], record)
    assert record["sessions"][0]["date_offset"] == "-30 days"


def test_an_occupation_is_given_the_word_for_it_where_the_patient_lives() -> None:
    mrn, (was, now) = next(iter(AN_OCCUPATION_FROM_ELSEWHERE.items()))
    patients = [{"mrn_no": mrn, "occupation": was}]
    assert occupations_put_in_their_country(patients) == 1
    assert patients[0]["occupation"] == now


def test_an_occupation_already_put_right_is_not_renamed_twice() -> None:
    mrn, (_, now) = next(iter(AN_OCCUPATION_FROM_ELSEWHERE.items()))
    assert occupations_put_in_their_country([{"mrn_no": mrn, "occupation": now}]) == 0


def test_another_patient_keeps_their_occupation() -> None:
    patients = [{"mrn_no": "PT999999", "occupation": "Commercial motorcycle rider (Okada)"}]
    assert occupations_put_in_their_country(patients) == 0
