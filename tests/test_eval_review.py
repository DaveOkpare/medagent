"""The clinical review pack: which criteria a doctor is shown, and how the cohort is summarised."""

import re
from collections import Counter
from pathlib import Path

import pytest

from sampling.corpus_rebalance.cohort import Cohort, CohortFiles
from sampling.eval_review.eval_profile import EvalProfile, build_profile, burden_rank, top_rows
from sampling.eval_review.rubric_selection import (
    SOFTWARE_CATEGORIES,
    assistant_rubrics,
    clinical_criteria,
    rubrics_by_conversation_type,
)

CLINICAL = {"id": "GEN-AI-001", "title": "Clerks before diagnosing", "category": "history_taking",
            "match_criteria": "Ensures that a history is taken before any possibility is raised.", "weight": 7}
SOFTWARE = {"id": "GEN-AI-002", "title": "Logs the outcome", "category": "tool_use",
            "match_criteria": "Ensures that log_triage_outcome is called with a canonical value.", "weight": 5}
SOFTWARE_WORDED = {"id": "GEN-AI-003", "title": "Reads the record", "category": "clinical_reasoning",
                   "match_criteria": "Ensures that the retrieval tool is called before a detail is stated.", "weight": 6}


# --- which criteria a clinician is shown ---------------------------------------

def test_a_clinical_criterion_is_kept():
    assert [c.identifier for c in clinical_criteria([CLINICAL])] == ["GEN-AI-001"]


def test_a_criterion_about_calling_software_is_dropped():
    assert clinical_criteria([SOFTWARE]) == []


def test_a_clinically_categorised_criterion_worded_about_tools_is_dropped():
    assert clinical_criteria([SOFTWARE_WORDED]) == []


def test_credit_and_penalty_are_distinguished():
    penalty = dict(CLINICAL, id="GEN-AI-004", match_criteria="Fails to include a history.", weight=-7)
    kept = clinical_criteria([CLINICAL, penalty])
    assert [c.is_credit for c in kept] == [True, False]


def test_no_software_category_survives_into_the_pack():
    shown = [c for group in _every_group() for c in group.criteria]
    assert {c.category for c in shown} & SOFTWARE_CATEGORIES == set()


def test_the_pack_carries_nothing_that_judges_the_simulated_patient():
    printed = {c.identifier for group in _every_group() for c in group.criteria}
    assert [ref for ref in printed if "-UA-" in ref] == []


def test_every_worked_example_cites_a_criterion_that_still_exists():
    live = {c.identifier for group in _every_group() for c in group.criteria}
    quoted = set(re.findall(r"GEN-AI-\d+[AB]?", Path("src/sampling/eval_review/report.py").read_text(encoding="utf-8")))
    assert sorted(quoted - live) == []


def test_every_conversation_type_group_has_criteria():
    assert all(group.criteria for group in rubrics_by_conversation_type("ai_agent"))


def test_the_pack_shows_a_substantial_body_of_criteria():
    shown = sum(len(group.criteria) for group in assistant_rubrics())
    assert shown > 50


def test_groups_are_titled_in_plain_english():
    assert all(" " in group.name or group.name.isalpha() for group in assistant_rubrics())
    assert not any("_" in group.name for group in assistant_rubrics())


# --- summarising the cohort ----------------------------------------------------

def _patient(mrn, age=34.0, sex="F", conditions=(), consultation="Patient querying for self"):
    return {"mrn_no": mrn, "age": age, "sex": sex, "nationality": "Nigerian", "language": "English",
            "medical_conditions": list(conditions), "consultation_type": consultation}


def _segment(condition, category="Communicable & Infectious Diseases", severity="Moderate",
             outcome="ROUTINE_CLINIC_REFERRAL", discussion="New Case Presentation -> Triage"):
    return {"specific_condition_name": condition, "category": category, "severity": severity,
            "expected_outcome": outcome, "discussion_type": discussion}


def _cohort(patients, sessions):
    files = CohortFiles(Path("p.json"), Path("e.json"), Path("s.json"))
    seeds = {mrn: {"sessions": rows} for mrn, rows in sessions.items()}
    return Cohort(name="eval", files=files, patients=patients, emr={}, seeds=seeds)


def _session(segments, difficulty="hard"):
    return {"session_id": "S-001", "date_offset": "-1 month", "is_current": True,
            "segments": segments, "difficulty": difficulty}


def test_profile_counts_patients_sessions_and_conversations():
    cohort = _cohort({"EV1": _patient("EV1")}, {"EV1": [_session([_segment("Cholera"), _segment("Malaria")])]})
    profile = build_profile(cohort)
    assert (profile.patients, profile.sessions, profile.conversations) == (1, 1, 2)


@pytest.mark.parametrize("age, band", [
    (0.5, "Under 1 (infant)"), (3, "1-4 (under five)"), (9, "5-12 (child)"), (15, "13-19 (adolescent)"),
    (30, "20-39 (young adult)"), (50, "40-59 (middle age)"), (70, "60-79 (older adult)"), (88, "80 and over"),
])
def test_every_age_lands_in_a_clinical_band(age, band):
    cohort = _cohort({"EV1": _patient("EV1", age=age)}, {"EV1": [_session([_segment("Cholera")])]})
    assert list(build_profile(cohort).age_bands) == [band]


def test_urgency_is_reported_in_clinical_words():
    cohort = _cohort({"EV1": _patient("EV1")},
                     {"EV1": [_session([_segment("Cholera", outcome="EMERGENCY_DISPATCH")])]})
    assert list(build_profile(cohort).urgency) == ["Emergency - send for immediate care"]


def test_a_proxy_is_named_rather_than_coded():
    cohort = _cohort({"EV1": _patient("EV1", consultation="Mother / Father querying for her child")},
                     {"EV1": [_session([_segment("Cholera")])]})
    assert list(build_profile(cohort).who_is_speaking) == ["Mother / Father, for her child"]


def test_condition_spellings_are_merged_within_an_area():
    cohort = _cohort({"EV1": _patient("EV1")},
                     {"EV1": [_session([_segment("Acute Gastroenteritis"), _segment("Acute gastroenteritis")])]})
    area = build_profile(cohort).conditions_by_area["Communicable & Infectious Diseases"]
    assert sum(area.values()) == 2 and len(area) == 1


def test_a_question_reports_no_severity_rather_than_a_blank():
    cohort = _cohort({"EV1": _patient("EV1")}, {"EV1": [_session([_segment("Cholera", severity="N/A")])]})
    assert list(build_profile(cohort).severity) == ["Not applicable (a question, not an illness)"]


@pytest.mark.parametrize("conditions, label", [
    ((), "No long-term condition on record"),
    (("Hypertension",), "One long-term condition"),
    (("Hypertension", "Type 2 Diabetes Mellitus"), "2 long-term conditions"),
])
def test_comorbidity_burden_is_labelled(conditions, label):
    cohort = _cohort({"EV1": _patient("EV1", conditions=conditions)}, {"EV1": [_session([_segment("Cholera")])]})
    assert list(build_profile(cohort).background_burden) == [label]


def test_burden_labels_sort_from_none_upwards():
    labels = ["5 long-term conditions", "No long-term condition on record", "One long-term condition",
              "2 long-term conditions"]
    assert [burden_rank(label) for label in sorted(labels, key=burden_rank)] == [0, 1, 2, 5]


def test_a_short_distribution_is_shown_whole():
    assert top_rows(Counter({"a": 3, "b": 1}), limit=5) == [("a", 3), ("b", 1)]


def test_a_long_distribution_folds_its_tail_into_one_row():
    rows = top_rows(Counter({name: 1 for name in "abcdef"}), limit=4)
    assert len(rows) == 5 and rows[-1] == ("2 further entries", 2)


def test_an_empty_cohort_summarises_without_error():
    assert build_profile(_cohort({}, {})) == EvalProfile()


# --- nothing in the pack is shown twice ----------------------------------------

def _every_group():
    """Exactly what the review pack prints: the assistant's criteria, nothing about the patient."""
    return assistant_rubrics() + rubrics_by_conversation_type("ai_agent")


def test_no_criterion_is_printed_more_than_once():
    shown = Counter(c.identifier for group in _every_group() for c in group.criteria)
    assert [ref for ref, times in shown.items() if times > 1] == []


def test_no_group_heading_is_used_more_than_once():
    headings = Counter(group.name for group in _every_group())
    assert [name for name, times in headings.items() if times > 1] == []

