"""Keeping a record that rules out walking from describing the patient walking."""

import pytest

from collections import Counter

from sampling.settle_wheelchair_mobility import cannot_walk, seated, settled_throughout

NBH = "‑"  # the non-breaking hyphen the corpus writes ages and ranges with


# ---- which records the sweep speaks for -----------------------------------------------------------


@pytest.mark.parametrize("written", [
    "Neurological exam: complete T10 paraplegia with spasticity, intact sacral skin",
    "Chronic paraplegia (complete T10) secondary to traumatic spinal cord injury",
    "He reports that his legs remain paralysed and he continues self-catheterising",
    "Examination confirms no motor function in the lower limbs",
])
def test_a_record_that_settles_the_paralysis_is_spoken_for(written):
    assert cannot_walk([{"note": {"note": {"assessment": written}}}])


def test_a_record_that_leaves_the_deficit_open_is_left_to_a_reader():
    """A partial or unqualified weakness may well walk, so the sweep says nothing about it."""
    assert not cannot_walk([{"note": {"note": {"assessment": "Lower limb weakness, cause under evaluation"}}}])


# ---- a ward round and a discharge summary ---------------------------------------------------------


@pytest.mark.parametrize(("written", "settled"), [
    ("eating well and ambulating independently", "eating well and transferring independently"),
    ("tolerating oral intake, ambulatory without assistance", "tolerating oral intake, independent in transfers"),
    ("Patient ambulatory with assistance, eating regular meals",
     "Patient mobilising with assistance, eating regular meals"),
    ("able to eat, sit upright and ambulate independently", "able to eat, sit upright and transfer independently"),
    ("Ready for discharge - ambulating short distances with walker",
     "Ready for discharge - mobilising short distances in the wheelchair"),
    ("The patient was ambulating to the bedside chair with assistance",
     "The patient was transferring to the bedside chair with assistance"),
])
def test_a_ward_round_records_a_transfer_rather_than_a_walk(written, settled):
    assert seated(written) == settled


def test_mobility_already_recorded_as_the_wheelchair_is_left_alone():
    """`ambulating independently in her wheelchair` is the right sentence already."""
    written = "she was ambulating independently in her wheelchair, tolerating oral fluids"
    assert seated(written) == written


# ---- a neurological examination -------------------------------------------------------------------


def test_a_normal_gait_becomes_the_baseline_deficit():
    written = "cranial nerves intact; no focal motor deficits; gait normal; fundoscopic exam normal"
    assert seated(written) == ("cranial nerves intact; no new motor deficit above the level of injury; "
                               "fundoscopic exam normal")


def test_a_steady_gait_in_a_normal_exam_takes_the_exam_with_it():
    written = "Neurological exam normal – cranial nerves intact, no focal deficits, gait steady."
    assert seated(written) == ("Neurological exam unchanged from baseline – cranial nerves intact, "
                               "no new deficit above the level of injury.")


def test_sensation_below_the_level_is_absent_not_preserved():
    written = "chronic paraplegia with preserved sensation in lower limbs"
    assert seated(written) == "chronic paraplegia with sensory loss below the level of injury"


def test_rehabilitation_trains_transfers_rather_than_a_gait():
    assert seated("strengthening and gait training") == (
        "strengthening and transfer and wheelchair-skills training")


# ---- an exercise plan and getting about -----------------------------------------------------------


def test_an_exercise_plan_counts_wheelchair_propulsion():
    written = f"he continues the prescribed dietary plan and walks 30{NBH}45 minutes most days"
    assert "wheelchair propulsion" in seated(written)
    assert "walks" not in seated(written)


@pytest.mark.parametrize(("written", "settled"), [
    ("Hassan is able to walk to the clinic with his son's assistance",
     "Hassan is able to get to the clinic with his son's assistance"),
    ("an inability to walk to the mosque because of palpitations",
     "an inability to get to the mosque because of palpitations"),
    ("they have stopped walking to church or the mosque",
     "they have stopped getting to church or the mosque"),
])
def test_reaching_a_place_is_not_walking_to_it(written, settled):
    assert seated(written) == settled


def test_breathlessness_is_on_exertion_rather_than_on_stairs():
    assert seated("shortness of breath when climbing a few stairs") == "shortness of breath on mild exertion"


# ---- Parkinson's disease in a seated patient ------------------------------------------------------


def test_parkinsonism_is_recorded_on_the_signs_a_seated_patient_shows():
    written = "a resting right-hand tremor, rigidity and shuffling gait"
    assert seated(written) == "a resting right-hand tremor, rigidity and marked bradykinesia"


def test_freezing_of_gait_becomes_the_slowness_behind_it():
    assert seated("Marked freezing of gait with falls, postural instability") == (
        "Marked bradykinesia with falls during transfers, postural instability")


# ---- settling a whole record ----------------------------------------------------------------------


def test_a_record_is_settled_string_by_string():
    events = [{"note": {"note": {"assessment": "Complete T10 paraplegia, stable",
                                 "discharge_condition": "Stable, ambulatory without assistance"}}}]
    tally: Counter = Counter()
    settled = settled_throughout(events, tally)
    assert sum(tally.values()) == 1
    assert settled[0]["note"]["note"]["discharge_condition"] == "Stable, independent in transfers"


def test_the_walking_is_reached_wherever_it_is_written():
    """It turns up in a planned summary and in a nursing note, not only in the note body."""
    records = {"expected_event_timeline": [{"encounter_summary": "Discharged ambulatory with assistance."}],
               "observation_chart": [{"nursing_note": "Ambulating to bedside chair with assistance."}]}
    tally: Counter = Counter()
    settled = settled_throughout(records, tally)
    assert sum(tally.values()) == 2
    assert settled["expected_event_timeline"][0]["encounter_summary"] == (
        "Discharged mobilising with assistance.")
    assert settled["observation_chart"][0]["nursing_note"] == (
        "Transferring to the bedside chair with assistance.")


def test_a_number_beside_the_prose_is_left_as_a_number():
    records = {"length_of_stay_days": 5, "vitals": {"weight_kg": 70.0, "muac_cm": None}}
    assert settled_throughout(records, Counter()) == records


def test_settling_twice_changes_nothing_more():
    events = [{"note": {"note": {"objective": "Complete T10 paraplegia; gait normal."}}}]
    once = settled_throughout(events, Counter())
    tally: Counter = Counter()
    settled_throughout(once, tally)
    assert sum(tally.values()) == 0
