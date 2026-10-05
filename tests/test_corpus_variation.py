"""Varying a corpus that repeated itself: histories, conversation length, topic placement, cohort separation."""

import pytest

from sampling.conversation_length import MULTIPLIER_BOUNDS, length_note, normalised, raw_multiplier, rescaled_turns
from sampling.history_variation import canonical_history, varied_history
from sampling.reroute_implausible_topics import Slot, implausible_for, is_swappable
from sampling.separate_cohort_assessments import reasoning_first
from sampling.separate_cohort_names import renamed, replacement_for

PYELONEPHRITIS = ("Miracle presents with high fever with rigors, right loin pain, vomiting and burning urination "
                  "for 1 day. No known kidney stones, not pregnant.")
PROXY_STROKE = ("Trevor attended with a friend, who reports sudden right-sided weakness, facial droop and slurred "
                "speech that began 6 hours before arrival. No headache, no seizure at onset, no head trauma.")


# ==========================================================================
# A HISTORY TOLD IN THIS PATIENT'S WORDS
# ==========================================================================

@pytest.mark.parametrize("history", [PYELONEPHRITIS, PROXY_STROKE])
def test_two_patients_do_not_get_the_same_telling(history):
    tellings = {varied_history(history, f"PT{index}-1") for index in range(8)}
    assert len(tellings) > 1


@pytest.mark.parametrize("history", [PYELONEPHRITIS, PROXY_STROKE])
def test_rewriting_twice_changes_nothing_the_second_time(history):
    once = varied_history(history, "PT1-1")
    assert varied_history(once, "PT1-1") == once


@pytest.mark.parametrize("history", [PYELONEPHRITIS, PROXY_STROKE])
def test_every_variant_resolves_back_to_one_canonical_form(history):
    canonicals = {canonical_history(varied_history(history, f"PT{index}-1")) for index in range(8)}
    assert canonicals == {canonical_history(history)}


def test_the_clinical_content_survives_the_rewrite():
    for key in range(8):
        told = varied_history(PYELONEPHRITIS, f"PT{key}-1")
        for fact in ("high fever with rigors", "right loin pain", "vomiting", "burning urination",
                     "known kidney stones", "not pregnant"):
            assert fact in told


def test_a_history_with_nothing_to_vary_is_left_alone():
    flat = "Vital signs stable throughout."
    assert varied_history(flat, "PT1-1") == flat


# ==========================================================================
# HOW LONG THE CONVERSATION RUNS
# ==========================================================================

def _patient(connectivity="Reliable", cost=False, disposition="Cooperative"):
    return {"disposition": disposition,
            "sociocultural": {"digital_access": {"connectivity_quality": connectivity, "data_cost_sensitivity": cost}}}


def test_a_terse_cost_conscious_patient_runs_shorter_than_a_garrulous_one():
    terse = raw_multiplier(_patient("Very Limited / Data-Constrained", True, "Impatient"),
                           {"chat_style": "Terse/SMS-style"})
    garrulous = raw_multiplier(_patient("Reliable", False, "Anxious"), {"chat_style": "Garrulous/over-explaining"})
    assert terse < 1.0 < garrulous


def test_no_session_may_run_away_from_the_corpus():
    low, high = MULTIPLIER_BOUNDS
    assert normalised(10.0, 1.0) == high
    assert normalised(0.01, 1.0) == low


def test_a_segment_never_shrinks_below_the_turns_it_needs():
    assert rescaled_turns(6, 0.1) >= 6


def test_the_brief_says_what_register_and_length_to_use():
    note = length_note({"chat_style": "Terse/SMS-style"}, 42)
    assert "SMS-style" in note and "42 turns" in note


# ==========================================================================
# WHERE A TOPIC BELONGS
# ==========================================================================

@pytest.mark.parametrize("topic, sex, age, expected", [
    ("Ruptured Ectopic Pregnancy", "M", 87, True),
    ("Ruptured Ectopic Pregnancy", "F", 34, False),
    ("Ruptured Ectopic Pregnancy", "F", 78, True),
    ("Priapism (urological emergency)", "F", 77, True),
    ("Menstrual health education", "M", 42, True),
    ("Menstrual health education", "F", 16, False),
    ("Hypertension", "M", 60, False),
    ("Benign prostatic hyperplasia", "M", 24, True),
])
def test_a_topic_belongs_to_a_patient_its_own_record_allows(topic, sex, age, expected):
    assert implausible_for(topic, {"sex": sex, "age": age}) is expected


def test_a_segment_anchored_in_the_chart_does_not_move():
    assert is_swappable({"linked_emr_event_indices": [3]}) is False
    assert is_swappable({"linked_past_session_ids": ["S-002"]}) is False
    assert is_swappable({"linked_emr_event_indices": [], "linked_past_session_ids": []}) is True


def test_two_segments_only_trade_when_everything_but_the_topic_matches():
    base = {"discussion_type": "Educational Inquiry", "expected_outcome": "INFORMATION_PROVIDED_NO_ACTION",
            "severity": "N/A", "triage_category": "routine"}
    assert Slot.of(base) == Slot.of(dict(base))
    assert Slot.of(base) != Slot.of({**base, "expected_outcome": "EMERGENCY_DISPATCH"})


# ==========================================================================
# KEEPING THE TWO COHORTS APART
# ==========================================================================

def test_an_evaluation_assessment_reasons_before_it_concludes():
    written = ("Acute pyelonephritis, moderate presentation on a background of Hypertension. "
               "Fever with loin pain and pyuria indicates upper urinary tract infection.")
    assert reasoning_first(written) == (
        "Fever with loin pain and pyuria indicates upper urinary tract infection. "
        "Impression: Acute pyelonephritis, moderate on a background of Hypertension.")


def test_an_assessment_already_turned_round_is_left_alone():
    assert reasoning_first("Fever with loin pain. Impression: Acute pyelonephritis, moderate.") is None


def test_an_assessment_in_another_shape_is_left_alone():
    assert reasoning_first("• Type 2 Diabetes Mellitus with mild progression of neuropathy.") is None


def test_a_rename_reaches_the_first_name_as_well_as_the_full_one():
    note = "Mukamana Mukandayisenga presents with fever. Mukamana reports no cough."
    assert renamed(note, "Mukamana Mukandayisenga", "Beatrice Ndayisaba") == (
        "Beatrice Ndayisaba presents with fever. Beatrice reports no cough.")


def test_a_replacement_name_comes_from_the_patients_own_culture():
    patient = {"nationality": "Rwandan", "sex": "F"}
    assert replacement_for(patient, taken=set()).split()[-1] != ""
    assert replacement_for(patient, taken=set()) not in {"Mukamana Mukandayisenga"}


def test_a_culture_with_no_spare_vocabulary_keeps_its_name():
    assert replacement_for({"nationality": "Fictitious", "sex": "F"}, taken=set()) is None


# ---- a measurement whose name appears on more than one report ----------------------------------

from sampling.vary_the_shared_reading import analyte_of  # noqa: E402


def test_a_blood_gas_ph_is_the_measurement_this_sweep_moves():
    assert analyte_of("pH", {"panel_name": "Arterial Blood Gas"})[0] == "pH"


def test_an_abg_is_a_blood_gas_however_it_is_titled():
    assert analyte_of("pH", {"panel_name": "ABG 02:00"})[0] == "pH"


def test_a_urine_ph_is_not():
    """Urine pH runs 5 to 7.5 by design and is never the patient's acid-base balance."""
    assert analyte_of("pH", {"panel_name": "Urinalysis (Dipstick)"}) is None


def test_a_ph_with_no_report_named_is_not_moved():
    assert analyte_of("pH") is None


def test_a_measurement_named_on_one_report_only_needs_no_panel():
    assert analyte_of("Haemoglobin")[0] == "haemoglobin"
