"""Holding a weight to the rate a body can actually change it at."""

from sampling.hold_the_weight_to_its_rate import (
    BETWEEN_TWO_SCALES_KG,
    FLUID_SHIFTS_AT_MOST_KG,
    FLUID_SHIFTS_AT_MOST_PER_DAY,
    TISSUE_CHANGES_AT_MOST_PER_DAY,
    allowance_between,
    corroborates_its_weight,
    held_to_its_rate,
    records_a_fluid_shift,
)

PATIENT = {"mrn_no": "PT1", "age": 54, "sex": "F", "weight_kg": 86.3, "height_cm": 158.0}


def visit(index: int, offset: str, weight: float, note: str = "Reviewed.") -> dict:
    return {"metadata": {"mrn_no": "PT1", "event_index": index, "date_offset": offset,
                         "diagnoses": [{"name": "Chronic heart failure"}]},
            "vitals": {"weight_kg": weight}, "note": {"note": {"objective": note}},
            "lab_results": []}


def weight_of(event: dict) -> float:
    return event["vitals"]["weight_kg"]


# ---- which mechanism the visit records ------------------------------------------------------------


def test_a_visit_recording_fluid_is_allowed_the_rate_fluid_moves_at():
    assert records_a_fluid_shift(visit(1, "-30 days", 90.0, "Gross pedal oedema, for diuresis."))
    assert records_a_fluid_shift(visit(1, "-30 days", 90.0, "Ascites drained by paracentesis."))


def test_a_visit_recording_no_fluid_is_held_to_tissue():
    assert not records_a_fluid_shift(visit(1, "-30 days", 90.0, "Routine review, well."))


def test_the_allowance_follows_the_mechanism():
    fluid = visit(1, "-30 days", 90.0, "Decompensated with gross oedema.")
    tissue = visit(1, "-30 days", 90.0, "Routine review.")
    assert allowance_between(4, fluid) == FLUID_SHIFTS_AT_MOST_PER_DAY * 4
    assert allowance_between(90, tissue) == TISSUE_CHANGES_AT_MOST_PER_DAY * 90


# ---- what a mechanism does not license -----------------------------------------------------------


def test_fluid_stops_when_the_excess_is_off():
    """The rate is right for a fortnight of diuresis and absurd for two months of it: unbounded,
    it allowed a patient to move ninety kilograms and so licensed every swing in the corpus."""
    fluid = visit(1, "-2 months", 90.0, "Decompensated with gross oedema.")
    assert allowance_between(60, fluid) == FLUID_SHIFTS_AT_MOST_KG


def test_fluid_never_takes_away_what_time_already_explains():
    """Fluid is a mechanism on top of tissue, not instead of it. Over two years tissue alone
    explains more than any amount of water could, and a diuretic mentioned once should not make
    the allowance smaller than it would have been without one."""
    fluid = visit(1, "-2 years", 90.0, "Decompensated with gross oedema.")
    tissue = visit(1, "-2 years", 90.0, "Routine review.")
    assert allowance_between(730, fluid) == allowance_between(730, tissue)
    assert allowance_between(730, fluid) > FLUID_SHIFTS_AT_MOST_KG


def test_a_fluid_mechanism_the_record_denies_is_no_mechanism():
    """"No peripheral oedema" is the commonest sentence in a cardiovascular examination."""
    assert not records_a_fluid_shift(visit(1, "-30 days", 90.0, "HEENT: normocephalic, no oedema."))
    assert not records_a_fluid_shift(visit(1, "-30 days", 90.0, "No peripheral oedema."))
    assert not records_a_fluid_shift(visit(1, "-30 days", 90.0,
                                           "No lower\u2011extremity oedema; foot inspection normal."))


def test_swelling_that_is_not_the_body_s_water_is_not_a_mechanism():
    """Papilloedema is an optic disc under pressure and cerebral oedema is a brain. Neither weighs
    anything on a ward scale, and a knee effusion is millilitres."""
    assert not records_a_fluid_shift(visit(1, "-30 days", 90.0, "Fundoscopy: mild papilloedema."))
    assert not records_a_fluid_shift(visit(1, "-30 days", 90.0, "Risk of cerebral oedema."))
    assert not records_a_fluid_shift(visit(1, "-30 days", 90.0, "Bilateral knee effusions."))


def test_a_pleural_effusion_is_the_body_s_water():
    assert records_a_fluid_shift(visit(1, "-30 days", 90.0, "Large pleural effusion drained."))


def test_a_decompensation_of_something_dry_is_not_a_fluid_shift():
    """An epilepsy decompensating shifts no water; a heart decompensating says oedema as well."""
    assert not records_a_fluid_shift(
        visit(1, "-30 days", 90.0, "Life-threatening decompensation of his epilepsy."))


def test_the_scale_to_scale_allowance_is_the_floor_under_a_short_gap():
    """Over ten days tissue alone would allow three kilograms, which is less than two scales differ."""
    tissue = visit(1, "-30 days", 90.0, "Routine review.")
    assert allowance_between(10, tissue) == BETWEEN_TWO_SCALES_KG


def test_two_visits_on_one_day_are_allowed_the_difference_between_two_scales():
    assert allowance_between(0, visit(1, "-30 days", 90.0)) == BETWEEN_TWO_SCALES_KG


def test_a_long_gap_places_little_limit_on_tissue():
    """Over two years a weight can go a long way, and the rule should not pretend otherwise."""
    assert allowance_between(730, visit(1, "-2 years", 90.0)) > 80


# ---- holding the run to its rate ------------------------------------------------------------------


def test_a_weight_that_cannot_have_changed_that_fast_is_pulled_back():
    """Twenty kilograms in five days is no mechanism at all."""
    events = [visit(7, "-215 days", 68.0, "Decompensated with gross oedema, diuresed."),
              visit(8, "-210 days", 47.8, "Decompensated with gross oedema, diuresed.")]
    held_to_its_rate(PATIENT, events)
    assert weight_of(events[1]) == 68.0 - FLUID_SHIFTS_AT_MOST_PER_DAY * 5


def test_a_hard_diuresis_the_record_explains_is_left_alone():
    """Fifteen kilograms over a fortnight of diuresis is what the ward actually achieves."""
    events = [visit(9, "-30 days", 95.0, "Gross oedema."),
              visit(10, "-15 days", 80.0, "Diuresed hard, oedema settling.")]
    assert held_to_its_rate(PATIENT, events) == []
    assert weight_of(events[1]) == 80.0


def test_tissue_cannot_move_at_the_rate_fluid_does():
    """Ninety days of cachexia is a few kilograms; ninety days of diuresis would be a hundred."""
    events = [visit(14, "-660 days", 108.0, "Routine review."),
              visit(15, "-570 days", 90.0, "Routine review.")]
    held_to_its_rate(PATIENT, events)
    assert weight_of(events[1]) == round(108.0 - TISSUE_CHANGES_AT_MOST_PER_DAY * 90, 1)


def test_a_same_day_difference_between_scales_is_left_alone():
    events = [visit(11, "-694 days", 78.0), visit(12, "-694 days", 80.0)]
    assert held_to_its_rate(PATIENT, events) == []


def test_a_same_day_difference_too_big_for_two_scales_is_settled():
    events = [visit(23, "-330 days", 93.9), visit(24, "-330 days", 85.0)]
    held_to_its_rate(PATIENT, events)
    assert weight_of(events[1]) == 93.9 - BETWEEN_TWO_SCALES_KG


# ---- which of two weights the note corroborates ---------------------------------------------------


def test_a_body_mass_index_that_follows_corroborates_the_weight():
    """97.1 kg at 158 cm is a body mass index of 38.9, so the note has worked from that weight."""
    assert corroborates_its_weight(visit(15, "-570 days", 97.1, "weight 97.1 kg, BMI 38.9"), PATIENT)


def test_a_body_mass_index_that_does_not_follow_corroborates_nothing():
    assert not corroborates_its_weight(visit(15, "-570 days", 70.0, "weight 70 kg, BMI 38.9"), PATIENT)


def test_a_claim_about_the_usual_weight_corroborates_it():
    """86.3 kg is the patient's usual weight, so 89 kg is the three kilograms the note claims."""
    assert corroborates_its_weight(
        visit(13, "-690 days", 89.0, "Weight 89 kg (≈3 kg above baseline)"), PATIENT)


def test_a_claim_that_does_not_follow_corroborates_nothing():
    assert not corroborates_its_weight(
        visit(13, "-690 days", 78.0, "Weight 78 kg (≈3 kg above baseline)"), PATIENT)


def test_the_corroborated_weight_stays_and_its_neighbour_moves():
    events = [visit(12, "-694 days", 78.0, "Reviewed, no oedema."),
              visit(13, "-690 days", 89.0, "Gross oedema. Weight 89 kg (≈3 kg above baseline)")]
    held_to_its_rate(PATIENT, events)
    assert weight_of(events[1]) == 89.0
    assert weight_of(events[0]) == 89.0 - FLUID_SHIFTS_AT_MOST_PER_DAY * 4


def test_a_pair_whose_notes_both_work_from_their_weight_is_left_to_prose():
    """Moving either would make a note untrue, and only prose can settle that."""
    events = [visit(12, "-694 days", 70.0, "weight 70 kg, BMI 28.0"),
              visit(13, "-690 days", 97.1, "weight 97.1 kg, BMI 38.9")]
    assert held_to_its_rate(PATIENT, events) == []


# ---- the run settles ------------------------------------------------------------------------------


def test_moving_one_weight_is_judged_again_against_its_other_neighbour():
    events = [visit(1, "-20 days", 60.0, "Routine."), visit(2, "-15 days", 90.0, "Routine."),
              visit(3, "-10 days", 61.0, "Routine.")]
    held_to_its_rate(PATIENT, events)
    weights = [weight_of(event) for event in events]
    allowed = allowance_between(5, events[1])
    for earlier, later in zip(weights, weights[1:]):
        assert abs(later - earlier) <= allowed + 0.5


def test_a_record_with_one_weight_has_nothing_to_compare():
    assert held_to_its_rate(PATIENT, [visit(1, "-20 days", 60.0)]) == []


def test_a_record_with_no_weights_is_left_alone():
    event = {"metadata": {"mrn_no": "PT1", "event_index": 1, "date_offset": "-20 days"},
             "vitals": {}, "note": {"note": {}}, "lab_results": []}
    assert held_to_its_rate(PATIENT, [event]) == []


# ---- which of two weights is the stray ------------------------------------------------------------


def test_a_single_bad_figure_between_two_agreeing_ones_is_the_one_that_moves():
    """Pulling 68 down to 55 or pushing 47.8 up to 60 closes the same gap; the company decides."""
    events = [visit(6, "-240 days", 68.0, "Reviewed."),
              visit(7, "-215 days", 68.0, "Oedema, diuresed."),
              visit(8, "-210 days", 47.8, "Oedema, diuresed."),
              visit(9, "-180 days", 68.0, "Reviewed.")]
    held_to_its_rate(PATIENT, events)
    assert [weight_of(event) for event in events[:2]] == [68.0, 68.0]
    assert weight_of(events[3]) == 68.0
    assert weight_of(events[2]) > 47.8


def test_the_run_settles_rather_than_passing_the_problem_along():
    """A weight squeezed between two that disagree cannot settle them by moving."""
    events = [visit(1, "-300 days", 60.0, "Reviewed."), visit(2, "-200 days", 95.0, "Reviewed."),
              visit(3, "-195 days", 61.0, "Reviewed."), visit(4, "-100 days", 62.0, "Reviewed.")]
    held_to_its_rate(PATIENT, events)
    weights = [weight_of(event) for event in events]
    offsets = [300, 200, 195, 100]
    for position in range(len(weights) - 1):
        gap = offsets[position] - offsets[position + 1]
        assert abs(weights[position + 1] - weights[position]) <= allowance_between(gap, events[position + 1])


def test_a_weight_already_within_reach_is_not_touched():
    events = [visit(1, "-60 days", 70.0, "Reviewed."), visit(2, "-30 days", 73.0, "Reviewed.")]
    assert held_to_its_rate(PATIENT, events) == []
    assert [weight_of(event) for event in events] == [70.0, 73.0]


# ---- a child is held to their growth curve -------------------------------------------------------


def test_an_infant_may_gain_what_the_curve_gives() -> None:
    """Half a kilogram in a month is ordinary growth at six months and must not be called a swing."""
    from sampling.hold_the_weight_to_its_rate import allowance_for_a_child

    assert allowance_for_a_child(30.0, 7.6, 0.5) > 0.6


def test_a_school_age_child_may_not_gain_a_fifth_of_themselves_in_two_months() -> None:
    from sampling.hold_the_weight_to_its_rate import allowance_for_a_child

    assert allowance_for_a_child(60.0, 25.2, 7.1) < 4.4


def test_the_allowance_grows_with_the_gap_for_a_child_too() -> None:
    from sampling.hold_the_weight_to_its_rate import allowance_for_a_child

    assert allowance_for_a_child(365.0, 20.0, 6.0) > allowance_for_a_child(60.0, 20.0, 6.0)


def test_an_adult_is_held_to_kilograms_not_to_a_curve() -> None:
    from sampling.hold_the_weight_to_its_rate import TISSUE_CHANGES_AT_MOST_PER_DAY, allowance_between

    tissue = visit(1, "-90 days", 90.0, "Routine review.")
    assert allowance_between(90, tissue, 44.0, 90.0) == TISSUE_CHANGES_AT_MOST_PER_DAY * 90
