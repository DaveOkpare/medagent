"""Putting a recorded weight back on the line the patient's own record draws."""

from sampling.settle_recorded_weights import _between, _restate_in_note


class _Visit:
    def __init__(self, days: float, weight: float):
        self.days, self.weight_kg = days, weight


def test_the_day_between_two_measurements_falls_on_the_line():
    assert _between(_Visit(-60, 8.0), _Visit(-30, 9.0), -45) == 8.5


def test_two_measurements_on_one_day_draw_no_line():
    assert _between(_Visit(-30, 8.0), _Visit(-30, 9.0), -30) is None


def test_the_observation_line_is_restated():
    event = {"note": {"note": {"objective": "Height 99 cm, weight 11.3 kg, afebrile."}}}
    _restate_in_note(event, 11.3, 7.7)
    assert event["note"]["note"]["objective"] == "Height 99 cm, weight 7.7 kg, afebrile."


def test_a_trailing_zero_is_still_the_same_figure():
    event = {"note": {"note": {"objective": "weight 52.0 kg"}}}
    _restate_in_note(event, 52.0, 45.0)
    assert event["note"]["note"]["objective"] == "weight 45 kg"


def test_a_weight_the_sentence_is_not_about_keeps_its_number():
    event = {"note": {"note": {"objective": "weight 52.0 kg; he has lost 4 kg since March."}}}
    _restate_in_note(event, 52.0, 45.0)
    assert "lost 4 kg" in event["note"]["note"]["objective"]


def test_a_figure_that_is_not_the_weight_being_replaced_is_left_alone():
    event = {"note": {"note": {"objective": "weight 40 kg"}}}
    _restate_in_note(event, 52.0, 45.0)
    assert event["note"]["note"]["objective"] == "weight 40 kg"


def test_an_encounter_with_no_recorded_weight_is_left_alone():
    event = {"note": {"note": {"objective": "weight 40 kg"}}}
    _restate_in_note(event, None, 45.0)
    assert event["note"]["note"]["objective"] == "weight 40 kg"


def _visit(index: int, days: float, weight: float, age: float = 40.0):
    class Visit:
        def __init__(self):
            self.index, self.days, self.weight_kg, self.age = index, days, weight, age
            self.node = f"PT1:X{index}"
    return Visit()


def test_an_adult_weight_off_the_line_by_more_than_a_month_allows_is_settled():
    from sampling.settle_recorded_weights import _allowed_swing
    before, after = _visit(1, -60, 88.0), _visit(3, -30, 95.0)
    allowed = _allowed_swing(_visit(2, -45, 108.0), before, after, ((60, 88.0), (30, 95.0)))
    assert abs(108.0 - 91.5) > allowed


def test_an_adult_weight_a_couple_of_kilos_off_is_left_alone():
    from sampling.settle_recorded_weights import _allowed_swing
    before, after = _visit(1, -60, 88.0), _visit(3, -30, 90.0)
    allowed = _allowed_swing(_visit(2, -45, 91.0), before, after, ((60, 88.0), (30, 90.0)))
    assert abs(91.0 - 89.0) <= allowed


def test_a_child_is_given_the_room_their_growth_needs():
    from sampling.settle_recorded_weights import _allowed_swing
    before, after = _visit(1, -60, 8.0, age=2.0), _visit(3, -30, 9.0, age=2.0)
    allowed = _allowed_swing(_visit(2, -45, 8.6, age=2.0), before, after, ((60, 8.0), (30, 9.0)))
    assert abs(8.6 - 8.5) <= allowed


def test_a_visit_carrying_the_biodata_weight_is_the_one_that_moves():
    from sampling.settle_recorded_weights import _is_the_biodata_weight
    assert _is_the_biodata_weight(_visit(2, -45, 92.0), 92.0)
    assert not _is_the_biodata_weight(_visit(2, -45, 89.0), 92.0)
