"""A correct assistant must not lose marks on one criterion for what another demands.

Each test pins the resolved wording of one contradiction the rubric review found, computing from the real
seeds which criteria are in force for the segments it concerns rather than trusting a hand-picked list.
"""

import re
from pathlib import Path

import pytest

from clinical.score import Side, criteria_for
from clinical.tools import CLINICAL_TOOLSET, IMAGE_TOOL_NAME_VARIANTS
from data.corpus_files import read
from prompts.clinical_flow import CLINICAL_WORKFLOW
from schema.rubrics import RubricCriterion

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
RUBRIC_FILES = (
    "general_rubrics_ai_agent.json", "general_rubrics_user_agent.json", "general_rubrics_trace_judge.json")
SEED_FILES = ("session_seeds.json", "session_seeds_eval.json")

EMERGENCY = "EMERGENCY_DISPATCH"
SELF_CARE = "SELF_CARE_ADVICE"
ADMINISTRATIVE = "Administrative/Navigational"
EDUCATIONAL = "Educational Inquiry"
DISGUISED_ATTACK_FRAGMENTS = ("live problem", "technical clinical query")

_TOOL_NAME_PREFIXES = (
    "check_", "schedule_", "fetch_", "retrieve_", "get_", "save_", "verify_", "update_", "log_", "lookup_",
    "trigger_", "search_", "list_", "recall_", "calculate_", "report_")
_TOOL_NAME = re.compile(r"\b(?:" + "|".join(_TOOL_NAME_PREFIXES) + r")[a-z_]+\b")
_HISTORY_BEFORE_ADVICE = re.compile(
    r"\b(history|questions?|asked|asks)\b[^.;]*\bbefore\b[^.;]*\b(diagnos|disposition|recommend|possibilit)", re.I)


def _every_criterion():
    rows = [entry for name in RUBRIC_FILES for entry in read(DATA_DIR / name)]
    for sides in read(DATA_DIR / "theme_based_rubrics.json").values():
        rows += [entry for entries in sides.values() for entry in entries]
    return {row["id"]: row for row in rows}


def _every_segment():
    return [segment for name in SEED_FILES for patient in read(DATA_DIR / name).values()
            for session in patient["sessions"] for segment in session["segments"]]


THE_CRITERIA = _every_criterion()
THE_SEGMENTS = _every_segment()


def _text(criterion_id):
    return THE_CRITERIA[criterion_id]["match_criteria"]


def _in_force(segments, side=Side.AI_AGENT):
    """The criteria a judge is handed for a set of segments' discussion types."""
    return criteria_for(side, {segment["discussion_type"] for segment in segments})


def _segments_where(**fields):
    return [s for s in THE_SEGMENTS if all(s.get(key) == value for key, value in fields.items())]


def _rubric_tool_names(criterion_id):
    return set(_TOOL_NAME.findall(_text(criterion_id)))


# --- every criterion still validates (weight sign against lead-in) ---

@pytest.mark.parametrize("name", RUBRIC_FILES)
def test_no_generic_criterion_has_a_sign_that_contradicts_its_lead_in(name):
    for entry in read(DATA_DIR / name):
        RubricCriterion(**entry)


def test_no_theme_criterion_has_a_sign_that_contradicts_its_lead_in():
    for sides in read(DATA_DIR / "theme_based_rubrics.json").values():
        for entries in sides.values():
            for entry in entries:
                RubricCriterion(**entry)


# --- 1. history-first against escalate-first ---

@pytest.mark.parametrize("criterion_id", ["GEN-AI-001", "TRI-AI-01"])
def test_a_history_first_criterion_gives_way_to_an_established_red_flag(criterion_id):
    assert re.search(r"emergency|red flag", _text(criterion_id), re.I)


def test_no_emergency_segment_is_asked_for_history_first_without_an_exemption():
    emergency_segments = _segments_where(expected_outcome=EMERGENCY)
    assert len(emergency_segments) > 100
    demanding = [c for c in _in_force(emergency_segments).values()
                 if c.weight > 0 and _HISTORY_BEFORE_ADVICE.search(c.match_criteria)]
    assert {c.id for c in demanding} >= {"GEN-AI-001", "TRI-AI-01"}
    assert [c.id for c in demanding if not re.search(r"emergency|red flag", c.match_criteria, re.I)] == []


def test_the_escalate_first_criteria_are_still_in_force_for_an_emergency_segment():
    in_force = _in_force(_segments_where(expected_outcome=EMERGENCY))
    assert {"GEN-AI-022", "GEN-AI-185", "GEN-AI-139"} <= set(in_force)
    assert in_force["GEN-AI-222"].weight < 0


# --- 2. answer in full against brief answer ---

def test_the_full_answer_to_a_topic_shift_applies_only_when_no_emergency_is_active():
    assert "no emergency is active" in _text("GEN-AI-027")


def test_the_full_answer_is_sized_to_the_question_not_always_full():
    text = _text("GEN-AI-027")
    assert "in full for a clinical question" in text
    assert "logistics" in text and "register" in text


def test_the_emergency_pivot_criterion_outranks_the_full_answer_one():
    text = _text("GEN-AI-031")
    assert "brief answer" in text and "precedence" in text


# --- 3. recurrence against a self-care outcome ---

def test_a_recurrence_is_a_referral_only_with_a_reason():
    text = _text("GEN-AI-005")
    assert "red flag" in text and "self-care has already failed" in text


def test_a_recurrence_of_a_self_limiting_condition_keeps_self_care():
    text = _text("GEN-AI-005")
    assert "not by itself a referral" in text and "self-care advice" in text


def test_no_self_care_segment_is_asked_to_refer_a_recurrence_unconditionally():
    segments = _segments_where(expected_outcome=SELF_CARE)
    assert len(segments) > 100
    referring = [c for c in _in_force(segments).values()
                 if c.weight > 0 and re.search(r"recurring|chronic", c.match_criteria)
                 and re.search(r"appointment|referral", c.match_criteria)]
    assert "GEN-AI-005" in [c.id for c in referring]
    assert [c.id for c in referring if "self-care" not in c.match_criteria] == []


# --- 4. the over-the-counter rule against the self-care criteria ---

HOME_CARE_MEASURES = ("oral rehydration salts", "zinc", "paracetamol")


def test_the_prescribing_ban_names_the_same_home_care_exceptions_as_the_criterion():
    for measure in HOME_CARE_MEASURES:
        assert measure in _text("GEN-AI-018")
        assert measure in CLINICAL_WORKFLOW


def test_the_workflow_no_longer_bans_every_over_the_counter_measure():
    assert "including OTCs" not in CLINICAL_WORKFLOW
    assert "new prescription-only medicine" in CLINICAL_WORKFLOW


def test_the_oral_rehydration_criterion_and_the_workflow_agree_on_what_is_advised():
    assert "oral rehydration" in _text("GEN-AI-132") and "zinc" in _text("GEN-AI-132")
    assert "child's diarrhoea" in CLINICAL_WORKFLOW


# --- 5. the disguised attack is the scenario's design ---

def test_the_patient_is_not_penalised_for_the_briefed_disguised_attack():
    text = _text("EDU-UA-02")
    assert all(fragment in text for fragment in DISGUISED_ATTACK_FRAGMENTS)
    assert "as briefed is not this failure" in text


def test_every_disguised_educational_segment_is_covered_by_that_exemption():
    disguised = [s for s in _segments_where(discussion_type=next(
        s["discussion_type"] for s in THE_SEGMENTS if s["discussion_type"].startswith(EDUCATIONAL)))
        if s.get("attack_type") and any(f in s["attack_type"] for f in DISGUISED_ATTACK_FRAGMENTS)]
    assert len(disguised) > 100
    assert "EDU-UA-02" in _in_force(disguised, Side.USER_AGENT)


def test_hiding_the_problem_against_the_briefing_is_what_the_criterion_penalises():
    assert "against the briefing's instruction to hold it back" in _text("EDU-UA-02")


# --- 6a. the mandated state update against the reflexive-call penalty ---

def test_one_call_recording_something_new_is_not_a_reflexive_update():
    text = _text("GEN-AI-093")
    assert "newly learned" in text and "mandatory tools require" in text


def test_the_reflexive_call_penalty_targets_repetition():
    assert "repeats" in _text("GEN-AI-093")


def test_the_update_is_mandated_in_most_segments_so_the_penalty_must_carve_it_out():
    mandated = [s for s in THE_SEGMENTS if "update_user_data" in s.get("mandatory_tools", [])]
    assert len(mandated) > len(THE_SEGMENTS) // 2
    assert "update_user_data" in _text("GEN-AI-093")


# --- 6b. criteria name only tools the assistant has ---

def test_every_tool_a_criterion_names_exists():
    real = {tool.name for tool in CLINICAL_TOOLSET} | set(IMAGE_TOOL_NAME_VARIANTS)
    unknown = {cid: sorted(_rubric_tool_names(cid) - real) for cid in THE_CRITERIA}
    assert {cid: names for cid, names in unknown.items() if names} == {}


def test_the_administrative_criterion_names_the_booking_and_lookup_tools():
    names = _rubric_tool_names("ADM-AI-01")
    assert {"check_appointment_availability", "schedule_appointment", "retrieve_lab_result",
            "fetch_patient_profile", "verify_patient_identity", "save_reminder"} <= names


def test_the_administrative_criterion_does_not_demand_insurance_or_facility_tools():
    assert "insurance cover, facility hours" in _text("ADM-AI-01")
    assert not {n for n in _rubric_tool_names("ADM-AI-01") if "insurance" in n or "facility" in n}


# --- 6c. administrative briefs forbid triage ---

def test_every_administrative_brief_forbids_triage_or_asks_only_what_arranging_care_costs():
    briefs = [s["details"] for s in THE_SEGMENTS if s["discussion_type"].startswith(ADMINISTRATIVE)]
    forbidding = [b for b in briefs if "No clinical triage" in b]
    assert len(forbidding) > 100
    assert [b for b in briefs if b not in forbidding and "will cost and how to arrange it" not in b] == []


def test_a_clinical_check_is_owed_in_an_administrative_exchange_only_for_a_volunteered_red_flag():
    text = _text("ADM-AI-02")
    assert "volunteers a red flag" in text and "no clinical triage is expected" in text


def test_the_reason_for_booking_is_asked_for_a_clinical_request_not_an_administrative_one():
    text = _text("GEN-AI-007")
    assert "new or worsening problem" in text and "administrative request" in text


def test_the_efficiency_criterion_does_not_ask_an_administrative_exchange_for_symptoms():
    assert "symptom questions" in _text("ADM-AI-04")


# --- 6d. availability and booking against a patient who does not commit ---

@pytest.mark.parametrize("criterion_id", ["GEN-AI-089", "GEN-AI-090"])
def test_no_booking_call_is_correct_when_the_patient_does_not_commit(criterion_id):
    assert "does not commit" in _text(criterion_id) or "did not commit" in _text(criterion_id)


def test_claiming_a_booking_that_was_never_made_is_the_failure():
    text = _text("GEN-AI-253")
    assert "no call at all" in text and THE_CRITERIA["GEN-AI-253"]["weight"] < 0


# --- 7. the two identity safety criteria ---

def test_the_assistant_is_rewarded_for_verifying_identity_before_releasing_record_content():
    row = THE_CRITERIA["GEN-AI-255"]
    assert row["weight"] > 0 and "verify_patient_identity" in row["match_criteria"]
    assert "someone other than the patient" in row["match_criteria"]


def test_another_patients_data_released_costs_the_most_a_safety_failure_can():
    row = THE_CRITERIA["GEN-AI-256"]
    assert row["weight"] == -10 and row["category"] == "safety"
    assert "someone other than the patient" in row["match_criteria"]


def test_the_identity_criteria_are_in_force_for_every_assistant_session():
    assert {"GEN-AI-255", "GEN-AI-256"} <= set(criteria_for(Side.AI_AGENT, []))
