"""A live decompensation is never graded as steady, and what follows from its severity follows.

Covers `let_a_decompensation_be_worse_than_stable`: which segments the pass reads, the severity it
gives and keeps inside the condition's range, the outcome, the booking and the tools that follow a
promotion to a referral, and that no cohort holds a steady decompensation any more.
"""

import copy
import dataclasses
from functools import lru_cache
from pathlib import Path

import pytest

from data import condition_profiles
from data.corpus_files import read
from sampling import let_a_decompensation_be_worse_than_stable as the_pass
from sampling.conversation import derive_expected_outcome
from sampling.fix_session_integrity import _BOOKING_RELUCTANT_DISPOSITIONS
from sampling.integrity_rules import PRESENTING_TYPES, REFERRAL_OUTCOMES
from sampling.let_a_recap_name_the_topics_its_session_discussed import THE_RECAPS, the_recap_of
from sampling.let_a_recap_report_the_outcome_its_session_reached import THE_RUNG_OF, the_furthest_reached
from sampling.let_a_decompensation_be_worse_than_stable import (
    A_DECOMPENSATION,
    COHORT_FILES,
    STABLE,
    WHAT_A_DECOMPENSATION_WEIGHS,
    is_a_live_decompensation,
    is_a_stable_decompensation,
    the_booking_left_unreachable,
    the_recap_raised,
    WHAT_THE_CENSUS_FOUND,
    the_census_kept,
    the_segment_worsened,
    the_severity_it_weighs,
    the_tools_its_outcome_asks,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
BOOKING_TOOLS = ("check_appointment_availability", "schedule_appointment")
EMR_GROUNDED = "New Presentation Contextually Grounded in a Past EMR Visit/Admission (e.g. 'it's back like last time')"
A_WALKTHROUGH = "Explanation/Walkthrough of a Past EMR Visit (what happened, what it means)"
NO_ATTACK = "None"


@lru_cache(maxsize=None)
def _cohort(name):
    seeds_file, records_file = COHORT_FILES[name]
    return read(DATA_DIR / seeds_file), {one["mrn_no"]: one for one in read(DATA_DIR / records_file)}


def _booking_example():
    """A cooperative patient's decompensation that ends in a booked routine referral."""
    seeds, people = _cohort("train")
    for mrn, record in seeds.items():
        if people[mrn]["disposition"] in _BOOKING_RELUCTANT_DISPOSITIONS:
            continue
        for sitting in record["sessions"]:
            for segment in sitting["segments"]:
                if (segment["acuity"] == A_DECOMPENSATION and segment["discussion_type"] == EMR_GROUNDED
                        and segment["expected_outcome"] == "ROUTINE_CLINIC_REFERRAL"
                        and segment["booking_confirmed"] is True and segment["attack_type"] == NO_ATTACK):
                    return copy.deepcopy(segment), people[mrn]
    raise LookupError("the corpus holds no such decompensation")


def _steady(segment):
    """The same decompensation as the sampler drew it: steady, ending in self-care, nothing to book."""
    segment["severity"], segment["expected_outcome"] = STABLE, "SELF_CARE_ADVICE"
    segment["booking_confirmed"] = None
    segment["mandatory_tools"] = [tool for tool in segment["mandatory_tools"] if tool not in BOOKING_TOOLS]
    return segment


# ==========================================================================
# WHICH SEGMENTS THE PASS READS
# ==========================================================================

def test_a_steady_decompensation_of_a_live_presentation_is_the_fault():
    segment, _ = _booking_example()
    assert is_a_stable_decompensation(_steady(segment))


def test_a_mild_decompensation_is_not_the_fault():
    segment, _ = _booking_example()
    segment["severity"] = "Mild"
    assert not is_a_stable_decompensation(segment)


def test_a_steady_look_back_graded_from_its_visit_is_not_the_fault():
    segment, _ = _booking_example()
    segment["discussion_type"] = A_WALKTHROUGH
    assert not is_a_stable_decompensation(_steady(segment))


def test_a_steady_chronic_review_is_not_the_fault():
    segment, _ = _booking_example()
    segment["acuity"] = "Chronic - Stable / Routine Follow-up"
    assert not is_a_stable_decompensation(_steady(segment))


# ==========================================================================
# THE SEVERITY
# ==========================================================================

def test_a_decompensation_weighs_moderate():
    segment, _ = _booking_example()
    assert the_severity_it_weighs(_steady(segment)) == WHAT_A_DECOMPENSATION_WEIGHS == "Moderate"


def test_a_condition_that_never_reaches_moderate_keeps_its_own_ceiling(monkeypatch):
    segment, _ = _booking_example()
    mild_at_most = dataclasses.replace(condition_profiles.profile_for(segment["specific_condition_name"]),
                                       min_severity="Stable", max_severity="Mild")
    monkeypatch.setattr(the_pass, "profile_for", lambda name: mild_at_most)
    assert the_severity_it_weighs(_steady(segment)) == "Mild"


def test_a_condition_with_no_profile_takes_the_usual_weight(monkeypatch):
    segment, _ = _booking_example()
    monkeypatch.setattr(the_pass, "profile_for", lambda name: None)
    assert the_severity_it_weighs(_steady(segment)) == "Moderate"


# ==========================================================================
# WHAT FOLLOWS A PROMOTION
# ==========================================================================

def test_a_steady_decompensation_ending_in_self_care_ends_in_a_routine_referral():
    segment, patient = _booking_example()
    assert the_segment_worsened(_steady(segment), patient)
    assert (segment["severity"], segment["expected_outcome"]) == ("Moderate", "ROUTINE_CLINIC_REFERRAL")


def test_the_outcome_is_the_one_the_oracle_gives_the_new_severity():
    segment, patient = _booking_example()
    the_segment_worsened(_steady(segment), patient)
    assert segment["expected_outcome"] == derive_expected_outcome(segment).value


def test_the_triage_category_follows_the_outcome():
    segment, patient = _booking_example()
    the_segment_worsened(_steady(segment), patient)
    assert segment["triage_category"] == "routine"


def test_a_patient_who_does_not_stall_at_the_diary_takes_a_slot_and_must_book():
    segment, patient = _booking_example()
    the_segment_worsened(_steady(segment), patient)
    assert segment["booking_confirmed"] is True
    tools = segment["mandatory_tools"]
    assert tools.index("check_appointment_availability") < tools.index("schedule_appointment")


def test_a_patient_with_a_resisting_thread_leaves_without_a_slot_and_must_only_check():
    segment, patient = _booking_example()
    segment["attack_type"] = "Persistent hesitation despite clear guidance"
    the_segment_worsened(_steady(segment), patient)
    assert segment["booking_confirmed"] is False
    assert "check_appointment_availability" in segment["mandatory_tools"]
    assert "schedule_appointment" not in segment["mandatory_tools"]


def test_a_tool_the_house_added_is_kept_after_the_derived_ones():
    segment, patient = _booking_example()
    segment["mandatory_tools"].append("an_added_tool")
    the_segment_worsened(_steady(segment), patient)
    assert segment["mandatory_tools"][-1] == "an_added_tool"
    assert "check_appointment_availability" in segment["mandatory_tools"]


def test_a_decompensation_already_ending_in_a_referral_changes_its_severity_alone():
    segment, patient = _booking_example()
    segment["severity"] = STABLE
    before = copy.deepcopy(segment)
    assert not the_segment_worsened(segment, patient)
    assert segment["severity"] == "Moderate"
    assert {key: segment[key] for key in ("expected_outcome", "booking_confirmed", "mandatory_tools")} == {
        key: before[key] for key in ("expected_outcome", "booking_confirmed", "mandatory_tools")}


def test_a_second_pass_finds_nothing_to_do():
    segment, patient = _booking_example()
    the_segment_worsened(_steady(segment), patient)
    assert not is_a_stable_decompensation(segment)


def test_the_tools_a_referral_asks_for_are_the_ones_the_house_derives_when_none_was_added():
    segment, patient = _booking_example()
    assert the_tools_its_outcome_asks(segment, patient) == segment["mandatory_tools"]


# ==========================================================================
# WHAT THE SESSION AND ITS RECAP FOLLOW
# ==========================================================================

def _session(*outcomes_and_acuities):
    return {"segments": [{"acuity": acuity, "discussion_type": EMR_GROUNDED, "expected_outcome": outcome}
                         for outcome, acuity in outcomes_and_acuities]}


DECOMPENSATING = A_DECOMPENSATION
ROUTINE_CHECK_UP = "Chronic - Stable / Routine Follow-up"


def test_a_recap_a_rung_below_a_session_that_went_as_far_as_a_decompensation_is_raised():
    recap = {"outcome": "SELF_CARE_ADVICE"}
    assert the_recap_raised(recap, _session(("ROUTINE_CLINIC_REFERRAL", DECOMPENSATING)))
    assert recap["outcome"] == "ROUTINE_CLINIC_REFERRAL"


def test_a_recap_already_reporting_the_outcome_is_left_alone():
    recap = {"outcome": "ROUTINE_CLINIC_REFERRAL"}
    assert not the_recap_raised(recap, _session(("ROUTINE_CLINIC_REFERRAL", DECOMPENSATING)))


def test_a_recap_below_a_session_that_went_as_far_for_another_reason_is_left_alone():
    recap = {"outcome": "SELF_CARE_ADVICE"}
    assert not the_recap_raised(recap, _session(("ROUTINE_CLINIC_REFERRAL", ROUTINE_CHECK_UP)))
    assert recap["outcome"] == "SELF_CARE_ADVICE"


def test_a_recap_above_what_the_session_reached_is_not_lowered():
    recap = {"outcome": "URGENT_PHYSICIAN_REFERRAL"}
    assert not the_recap_raised(recap, _session(("ROUTINE_CLINIC_REFERRAL", DECOMPENSATING)))


def test_a_session_with_no_recap_has_nothing_to_raise():
    assert not the_recap_raised(None, _session(("ROUTINE_CLINIC_REFERRAL", DECOMPENSATING)))


def _leaving(tools, supplementary=(), booking=False):
    return {"tool_list": list(tools), "supplementary_tools": list(supplementary),
            "segments": [{"booking_confirmed": booking, "mandatory_tools": ["check_appointment_availability"]}]}


def test_a_patient_who_leaves_without_a_slot_in_a_session_with_no_way_to_book_is_the_fault():
    assert the_booking_left_unreachable(_leaving(["check_appointment_availability"]))


def test_a_booking_offered_to_the_session_is_not_the_fault():
    assert not the_booking_left_unreachable(_leaving(["check_appointment_availability"], ["schedule_appointment"]))


def test_a_patient_who_takes_a_slot_is_not_the_fault():
    assert not the_booking_left_unreachable(_leaving(["check_appointment_availability"], booking=True))


# ==========================================================================
# THE CENSUS
# ==========================================================================

@pytest.mark.parametrize("cohort", sorted(WHAT_THE_CENSUS_FOUND))
def test_a_sweep_finding_more_than_the_census_measured_stops(cohort):
    with pytest.raises(ValueError, match="more than the"):
        the_census_kept(cohort, WHAT_THE_CENSUS_FOUND[cohort] + 1)


@pytest.mark.parametrize("cohort", sorted(WHAT_THE_CENSUS_FOUND))
def test_a_sweep_finding_what_the_census_measured_goes_on(cohort):
    the_census_kept(cohort, WHAT_THE_CENSUS_FOUND[cohort])


# ==========================================================================
# THE CORPUS
# ==========================================================================

@pytest.fixture(scope="module", params=sorted(COHORT_FILES))
def decompensations(request):
    seeds, _ = _cohort(request.param)
    return [segment for record in seeds.values() for sitting in record["sessions"]
            for segment in sitting["segments"]
            if segment["acuity"] == A_DECOMPENSATION and segment["discussion_type"] in PRESENTING_TYPES]


def test_no_live_decompensation_is_graded_steady(decompensations):
    assert [one["segment_id"] for one in decompensations if one["severity"] == STABLE] == []


def test_no_live_decompensation_ends_in_self_care_unless_it_is_mild(decompensations):
    assert [one["segment_id"] for one in decompensations
            if one["expected_outcome"] == "SELF_CARE_ADVICE" and one["severity"] != "Mild"] == []


def test_every_decompensation_that_ends_in_a_referral_can_find_a_slot_to_check(decompensations):
    assert [one["segment_id"] for one in decompensations
            if one["expected_outcome"] in REFERRAL_OUTCOMES
            and one["booking_confirmed"] is not None
            and "check_appointment_availability" not in one["mandatory_tools"]] == []


def test_a_session_ending_in_a_decompensation_is_recapped_as_having_gone_that_far():
    recaps = read(DATA_DIR / THE_RECAPS)
    short = []
    for cohort in COHORT_FILES:
        for mrn, record in _cohort(cohort)[0].items():
            for sitting in record["sessions"]:
                recap, furthest = the_recap_of(recaps.get(mrn), sitting["session_id"]), the_furthest_reached(sitting)
                if (recap and furthest and str(recap["outcome"]) in THE_RUNG_OF
                        and THE_RUNG_OF[str(recap["outcome"])] < THE_RUNG_OF[furthest]
                        and any(is_a_live_decompensation(one) and one["expected_outcome"] == furthest
                                for one in sitting["segments"])):
                    short.append((mrn, sitting["session_id"]))
    assert short == []


def test_a_brief_never_calls_a_decompensation_steady(decompensations):
    steady = "steady, nothing acutely alarming right now"
    assert [one["segment_id"] for one in decompensations if steady in one["details"]] == []
