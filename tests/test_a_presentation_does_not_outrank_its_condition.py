"""A live presentation weighs no more than its condition can, and what follows from its severity follows.

Covers `let_a_presentation_not_outrank_its_condition`: which segments are above their ceiling, what a demotion
derives (outcome, triage, booking, tools, escalation block, stance sentence, session tool list), a second run,
and that no presentation in either cohort is above its condition's range.
"""

import copy
from functools import lru_cache
from pathlib import Path

import pytest

from data.condition_profiles import severity_rank
from data.corpus_files import read
from sampling.let_a_presentation_not_outrank_its_condition import (
    COHORT_FILES,
    DISPATCH_TOOLS,
    THE_STANCE_SENTENCE,
    is_above_its_condition,
    record_settled,
    segment_brought_within,
    the_ceiling_of,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"


@lru_cache(maxsize=None)
def _cohort(name):
    seeds_file, patients_file = COHORT_FILES[name]
    return read(DATA_DIR / seeds_file), {one["mrn_no"]: one for one in read(DATA_DIR / patients_file)}


def _sinusitis_as_the_sampler_drew_it():
    """PT000071's sinusitis, put back to the dispatch it was graded as."""
    seeds, people = _cohort("train")
    record = copy.deepcopy(seeds["PT000071"])
    sitting = next(one for one in record["sessions"] if one["session_id"] == "S-010")
    segment = sitting["segments"][0]
    segment.update({"severity": "Life Threatening", "expected_outcome": "EMERGENCY_DISPATCH",
                    "triage_category": "emergent", "booking_confirmed": None,
                    "emergency_escalation": {"escalation_route": "DIRECTED_TO_NEAREST_FACILITY"}})
    segment["details"] += " When the ambulance comes up: they decline it because of the distance. Length and register: short."
    return people["PT000071"], record, sitting, segment


def test_a_sinusitis_graded_life_threatening_is_above_its_ceiling_of_severe():
    _, _, _, segment = _sinusitis_as_the_sampler_drew_it()
    assert the_ceiling_of(segment) == "Severe" and is_above_its_condition(segment)


def test_a_question_is_never_above_its_condition():
    _, _, _, segment = _sinusitis_as_the_sampler_drew_it()
    segment["discussion_type"] = "Educational Inquiry (drug info, myths, general knowledge)"
    assert the_ceiling_of(segment) is None and not is_above_its_condition(segment)


def test_a_demotion_derives_the_outcome_the_booking_the_tools_and_drops_the_emergency_fields():
    patient, _, _, segment = _sinusitis_as_the_sampler_drew_it()
    segment_brought_within(segment, patient)
    assert segment["severity"] == "Severe" and segment["expected_outcome"] == "URGENT_PHYSICIAN_REFERRAL"
    assert segment["triage_category"] == "urgent" and "emergency_escalation" not in segment
    assert "check_appointment_availability" in segment["mandatory_tools"]
    assert not set(DISPATCH_TOOLS) & set(segment["mandatory_tools"])
    assert segment["booking_confirmed"] in (True, False)


def test_the_stance_sentence_is_cut_and_the_length_sentence_stays():
    patient, _, _, segment = _sinusitis_as_the_sampler_drew_it()
    segment_brought_within(segment, patient)
    assert "When the ambulance comes up" not in segment["details"]
    assert segment["details"].endswith(" Length and register: short.")


def test_a_record_is_settled_once_and_its_session_tool_list_follows():
    patient, record, sitting, _ = _sinusitis_as_the_sampler_drew_it()
    assert record_settled(patient, record) == 1
    assert "check_appointment_availability" in sitting["tool_list"]
    assert record_settled(patient, record) == 0


def test_the_stance_pattern_stops_at_the_next_tail_sentence():
    text = "x. When the ambulance comes up: a. What they bring about testing: b."
    assert THE_STANCE_SENTENCE.sub("", text) == "x. What they bring about testing: b."


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_no_presentation_is_graded_above_its_condition(cohort):
    seeds, _ = _cohort(cohort)
    assert [(mrn, segment["segment_id"]) for mrn, record in seeds.items() for sitting in record["sessions"]
            for segment in sitting["segments"] if is_above_its_condition(segment)] == []


def test_a_ceiling_is_a_real_rung_of_the_scale():
    _, _, _, segment = _sinusitis_as_the_sampler_drew_it()
    assert severity_rank(the_ceiling_of(segment)) >= severity_rank("Stable")
