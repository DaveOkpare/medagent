"""The ranges a child's blood is judged against."""

from data.paediatric_reference import (as_far_outside, ceiling_for, filtration_rate,
                                       was_chosen_on_the_adult_scale, written_range)


def test_the_ceiling_climbs_with_the_child():
    assert ceiling_for("Creatinine", 0.5) < ceiling_for("Creatinine", 5.0) < ceiling_for("Creatinine", 11.0)


def test_an_adult_is_judged_against_the_adult_ceiling():
    assert ceiling_for("Creatinine", 40.0) == 106.0


def test_a_parameter_with_no_paediatric_range_here_has_none():
    assert ceiling_for("Sodium", 4.0) is None


def test_a_normal_child_result_is_not_from_the_adult_scale():
    assert not was_chosen_on_the_adult_scale(30.0, "Creatinine", 4.0)


def test_a_mildly_raised_child_result_is_not_from_the_adult_scale():
    """Sixty is raised for a toddler and normal for an adult; the child's own range says so."""
    assert not was_chosen_on_the_adult_scale(60.0, "Creatinine", 4.0)


def test_a_result_the_adult_range_calls_abnormal_is_from_the_adult_scale():
    assert was_chosen_on_the_adult_scale(188.0, "Creatinine", 4.0)


def test_scaling_keeps_how_far_outside_the_result_sat():
    scaled = as_far_outside(212.0, "Creatinine", 4.0)
    assert scaled / ceiling_for("Creatinine", 4.0) == 212.0 / 106.0


def test_the_written_range_is_the_childs():
    assert written_range("Creatinine", 4.0) == "18-45 umol/L"
    assert written_range("Creatinine", 2.0) == "16-40 umol/L"


def test_schwartz_estimates_from_the_childs_height():
    assert round(filtration_rate(187.0, 110.0), 1) == 21.5


def test_a_creatinine_of_zero_gives_no_rate():
    assert filtration_rate(0.0, 110.0) is None
