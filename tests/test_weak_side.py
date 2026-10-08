"""Putting the weakness on the side the patient's own lesion leaves it on."""

from sampling.put_the_weakness_where_the_lesion_puts_it import (
    on_one_side,
    sides_settled,
    the_hemispheres_named,
    the_side_a_lesion_leaves,
)


def visit(objective: str, *diagnoses: str) -> dict:
    return {"metadata": {"date_offset": "-14 months",
                         "diagnoses": [{"name": name} for name in diagnoses]},
            "note": {"note": {"objective": objective}}}


def seed(*details: str) -> dict:
    return {"sessions": [{"session_id": "S-01", "date_offset": "-2 weeks",
                          "segments": [{"details": text} for text in details]}]}


def test_a_hemiparesis_moves_to_the_side_the_lesion_leaves_it_on() -> None:
    assert on_one_side("Left hemiparesis with power 4/5", "right") == "Right hemiparesis with power 4/5"


def test_the_correction_keeps_the_casing_it_found() -> None:
    assert on_one_side("exam: left hemiparesis", "right") == "exam: right hemiparesis"


def test_a_non_breaking_hyphen_is_matched_like_any_other() -> None:
    assert on_one_side("left‑sided hemiparesis", "right") == "right‑sided hemiparesis"


def test_a_hand_a_droop_and_a_neglect_all_follow_the_lesion() -> None:
    assert on_one_side("left-hand weakness", "right") == "right-hand weakness"
    assert on_one_side("left facial droop", "right") == "right facial droop"
    assert on_one_side("left neglect", "right") == "right neglect"


def test_the_hemisphere_the_imaging_saw_is_not_moved() -> None:
    written = "late sequelae of left hemispheric ischaemic stroke"
    assert on_one_side(written, "right") == written


def test_a_weakness_already_on_the_right_side_is_left_alone() -> None:
    assert on_one_side("Right hemiparesis", "right") == "Right hemiparesis"


def test_a_side_that_is_not_a_weakness_is_left_alone() -> None:
    assert on_one_side("pain in the left knee", "right") == "pain in the left knee"


def test_left_as_a_verb_is_not_a_side() -> None:
    written = "the stroke left her with right‑sided weakness"
    assert on_one_side(written, "right") == written


def test_the_hemisphere_is_read_from_the_imaging_the_record_names() -> None:
    encounters = [visit("CT head: left middle cerebral artery territory infarct.")]
    assert the_hemispheres_named(encounters, {}) == {"left"}
    assert the_side_a_lesion_leaves(encounters, {}) == "right"


def test_a_record_naming_a_lesion_in_each_hemisphere_is_left_as_it_stands() -> None:
    encounters = [visit("right MCA infarct three years ago"), visit("left hemispheric infarct since")]
    assert the_side_a_lesion_leaves(encounters, {}) is None
    assert sides_settled(encounters, seed("Left hemiparesis.")) == 0


def test_a_record_naming_no_hemisphere_is_left_as_it_stands() -> None:
    assert sides_settled([visit("Left hemiparesis.")], {}) == 0


def test_diagnoses_notes_and_conversations_are_all_corrected() -> None:
    encounters = [visit("Neurological exam: left hemiparesis.",
                        "Left hemiplegia", "Acute ischaemic stroke, left MCA territory")]
    record = seed("Left hemiparesis with power 4/5.", "No weakness described.")
    assert sides_settled(encounters, record) == 3
    assert encounters[0]["metadata"]["diagnoses"][0]["name"] == "Right hemiplegia"
    assert "right hemiparesis" in encounters[0]["note"]["note"]["objective"]
    assert record["sessions"][0]["segments"][0]["details"].startswith("Right hemiparesis")


def test_a_record_with_nothing_to_correct_reports_nothing() -> None:
    assert sides_settled([visit("left MCA infarct", "Right hemiparesis")], seed("Nothing.")) == 0
