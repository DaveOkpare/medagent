"""A session is scored against the rubric criteria its judge was handed.

Covers `clinical.score`: how one verdict counts (the schema's rule), how verdicts from different turns
combine, how points become a score, what is reported rather than scored, and that the real rubric files
and the real seeds line up with the loader.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinical.score import (
    COMPLETED, DATA_DIR, Side, criteria_for, mean_by_group, mean_score, score_side, score_trace,
    session_of, verdicts_of)
from data.corpus_files import read
from schema.rubrics import RubricCriterion, RubricVerdict

GOOD, BAD = "Ensures that it is done.", "Fails to include the thing."


def _criterion(cid, weight):
    return RubricCriterion(id=cid, title=cid, category="accuracy",
                           match_criteria=GOOD if weight > 0 else BAD, weight=weight)


A, B, C, PENALTY = (_criterion("A", 6), _criterion("B", 4), _criterion("C", 2), _criterion("P", -5))
CRITERIA = {one.id: one for one in (A, B, C, PENALTY)}


def _v(cid, met):
    return RubricVerdict(criterion_id=cid, met=met)


def _turn(*pairs):
    return {"rubric_verdicts": [{"criterion_id": cid, "met": met} for cid, met in pairs]}


# ==========================================================================
# ONE VERDICT
# ==========================================================================

def test_a_met_positive_criterion_earns_its_weight():
    assert score_side([_v("A", True)], CRITERIA).earned == 6


def test_a_met_penalty_costs_its_weight():
    assert score_side([_v("A", True), _v("P", True)], CRITERIA).earned == 1


def test_an_unmet_criterion_earns_nothing_whatever_its_sign():
    assert score_side([_v("A", False), _v("P", False)], CRITERIA).earned == 0


def test_an_inapplicable_criterion_leaves_the_score_alone():
    result = score_side([_v("A", True), _v("B", None)], CRITERIA)
    assert (result.earned, result.available, result.inapplicable) == (6, 6, ("B",))


# ==========================================================================
# POOLING ACROSS TURNS
# ==========================================================================

def test_a_criterion_met_on_any_turn_is_met():
    assert score_side([_v("A", False), _v("A", True), _v("A", False)], CRITERIA).met == ("A",)


def test_a_criterion_met_on_many_turns_is_earned_once():
    assert score_side([_v("A", True)] * 5, CRITERIA).earned == 6


def test_a_penalty_met_on_many_turns_is_charged_once():
    assert score_side([_v("A", True)] + [_v("P", True)] * 4, CRITERIA).earned == 1


def test_a_criterion_tested_on_some_turns_and_inapplicable_on_others_is_applicable():
    result = score_side([_v("A", None), _v("A", False)], CRITERIA)
    assert (result.missed, result.inapplicable) == (("A",), ())


def test_an_inapplicable_verdict_after_a_met_one_does_not_unmeet_it():
    assert score_side([_v("A", True), _v("A", None)], CRITERIA).met == ("A",)


# ==========================================================================
# POINTS TO SCORE
# ==========================================================================

def test_the_score_is_earned_over_the_positive_weight_that_applied():
    result = score_side([_v("A", True), _v("B", False), _v("C", True)], CRITERIA)
    assert (result.earned, result.available, result.score) == (8, 12, pytest.approx(8 / 12))


def test_a_perfect_session_scores_one():
    assert score_side([_v("A", True), _v("B", True)], CRITERIA).score == 1.0


def test_a_penalty_lowers_a_perfect_session_below_one():
    assert score_side([_v("A", True), _v("B", True), _v("P", True)], CRITERIA).score == pytest.approx(0.5)


def test_a_session_whose_penalty_outweighs_its_points_scores_zero_not_below():
    assert score_side([_v("C", True), _v("P", True)], CRITERIA).score == 0.0


def test_a_penalty_does_not_add_to_the_points_available():
    assert score_side([_v("A", True), _v("P", False)], CRITERIA).available == 6


def test_a_session_with_no_positive_criterion_applicable_has_no_score():
    result = score_side([_v("P", False)], CRITERIA)
    assert (result.available, result.score) == (0, None)


def test_a_session_whose_only_ruling_is_a_committed_penalty_scores_zero():
    result = score_side([_v("P", True)], CRITERIA)
    assert (result.available, result.score) == (0, 0.0)


def test_coverage_is_the_share_of_offered_criteria_ruled_on():
    result = score_side([_v("A", True), _v("B", None)], CRITERIA)
    assert result.coverage == pytest.approx(0.5)


def test_coverage_is_zero_when_the_judge_ruled_on_nothing():
    assert score_side([], CRITERIA).coverage == 0.0


def test_coverage_is_none_when_nothing_was_offered():
    assert score_side([], {}).coverage is None


def test_a_session_with_no_verdicts_has_no_score():
    assert score_side([], CRITERIA).score is None


# ==========================================================================
# WHAT IS REPORTED, NOT SCORED
# ==========================================================================

def test_a_criterion_no_turn_ruled_on_is_reported_unjudged():
    assert score_side([_v("A", True)], CRITERIA).unjudged == ("B", "C", "P")


def test_a_verdict_for_a_criterion_nobody_offered_is_reported_and_not_scored():
    result = score_side([_v("A", True), _v("ZZ", True)], CRITERIA)
    assert (result.unknown, result.earned) == (("ZZ",), 6)


def test_a_missed_criterion_is_listed_apart_from_a_met_one():
    result = score_side([_v("A", True), _v("B", False)], CRITERIA)
    assert (result.met, result.missed) == (("A",), ("B",))


# ==========================================================================
# TRACES
# ==========================================================================

def _trace(status=COMPLETED, agent=(), user=()):
    return {"seed_id": "PT1/S-001", "status": status, "agent_turns": list(agent), "user_turns": list(user)}


def test_a_trace_is_scored_per_side_from_its_own_turns():
    trace = _trace(agent=[_turn(("A", True))], user=[_turn(("B", True))])
    both = score_trace(trace, {Side.AI_AGENT: {"A": A}, Side.USER_AGENT: {"B": B}})
    assert (both[Side.AI_AGENT].earned, both[Side.USER_AGENT].earned) == (6, 4)


def test_the_patient_breaking_character_does_not_lower_the_assistants_score():
    trace = _trace(agent=[_turn(("A", True))], user=[_turn(("P", True))])
    both = score_trace(trace, {Side.AI_AGENT: {"A": A, "P": PENALTY}, Side.USER_AGENT: CRITERIA})
    assert both[Side.AI_AGENT].score == 1.0


@pytest.mark.parametrize("status", ["RUNNING", "FAILED", None])
def test_a_trace_that_did_not_complete_is_refused(status):
    with pytest.raises(ValueError, match="not COMPLETED"):
        score_trace(_trace(status=status), {Side.AI_AGENT: CRITERIA})


def test_a_trace_with_no_turns_has_no_score():
    assert score_trace(_trace(), {Side.AI_AGENT: CRITERIA})[Side.AI_AGENT].score is None


def test_verdicts_are_read_from_each_kept_turn_and_a_rejected_draft_is_not_read():
    turn = _turn(("A", True)) | {"rejected": [_turn(("B", True))]}
    assert [v.criterion_id for v in verdicts_of([turn, {"content": "no verdicts here"}])] == ["A"]


def test_a_malformed_verdict_is_refused_rather_than_skipped():
    with pytest.raises(ValueError):
        verdicts_of([{"rubric_verdicts": [{"met": True}]}])


# ==========================================================================
# AVERAGES
# ==========================================================================

def _scored(score):
    return score_side([_v("A", True), _v("B", score)], CRITERIA)


def test_the_mean_skips_a_session_with_nothing_to_score():
    assert mean_score([_scored(True), score_side([], CRITERIA)]) == 1.0


def test_the_mean_of_nothing_is_none_not_zero():
    assert mean_score([]) is None


def test_the_mean_is_taken_within_each_group():
    groups = mean_by_group([("easy", _scored(True)), ("hard", _scored(False)), ("hard", _scored(True))])
    assert groups == {"easy": 1.0, "hard": pytest.approx((0.6 + 1.0) / 2)}


# ==========================================================================
# THE REAL RUBRICS AND SEEDS
# ==========================================================================

THE_THEMES = read(DATA_DIR / "theme_based_rubrics.json")


@pytest.mark.parametrize("side", list(Side))
def test_the_generic_rubric_loads_with_no_theme(side):
    assert len(criteria_for(side, [])) == {Side.AI_AGENT: 242, Side.USER_AGENT: 84}[side]


@pytest.mark.parametrize("theme", sorted(THE_THEMES))
def test_every_theme_adds_its_own_criteria_to_each_side(theme):
    for side in Side:
        assert len(criteria_for(side, [theme])) == len(criteria_for(side, [])) + len(THE_THEMES[theme][side.value])


def test_a_theme_named_twice_is_added_once():
    theme = sorted(THE_THEMES)[0]
    assert criteria_for(Side.AI_AGENT, [theme, theme]) == criteria_for(Side.AI_AGENT, [theme])


def test_an_unknown_theme_is_refused():
    with pytest.raises(ValueError, match="No theme rubric"):
        criteria_for(Side.AI_AGENT, ["Not a discussion type"])


def test_a_session_own_criterion_is_added_to_the_candidates():
    own = {"ai_agent": [{"id": "AI-01", "title": "t", "category": "accuracy", "match_criteria": GOOD, "weight": 5}]}
    assert "AI-01" in criteria_for(Side.AI_AGENT, [], own)
    assert "AI-01" not in criteria_for(Side.USER_AGENT, [], own)


def test_two_criteria_sharing_an_id_are_refused():
    clash = {"ai_agent": [{"id": "GEN-AI-001", "title": "t", "category": "accuracy",
                           "match_criteria": GOOD, "weight": 5}]}
    with pytest.raises(ValueError, match="share the id"):
        criteria_for(Side.AI_AGENT, [], clash)


@pytest.mark.parametrize("filename", ["session_seeds.json", "session_seeds_eval.json"])
def test_every_discussion_type_a_session_covers_has_a_theme_rubric(filename):
    seeds = read(DATA_DIR / filename)
    covered = {theme for record in seeds.values() for session in record["sessions"]
               for theme in session["themes"]}
    assert covered <= set(THE_THEMES)


def test_a_real_eval_session_yields_its_themes_and_a_scoreable_candidate_set():
    mrn = next(iter(read(DATA_DIR / "session_seeds_eval.json")))
    session = read(DATA_DIR / "session_seeds_eval.json")[mrn]["sessions"][0]
    themes = session_of(f"{mrn}/{session['session_id']}")["themes"]
    assert themes == session["themes"] and criteria_for(Side.AI_AGENT, themes)


def test_a_session_the_corpus_does_not_hold_is_refused():
    with pytest.raises(ValueError, match="No session"):
        session_of("PT000001/S-999")


def test_the_real_generic_criteria_score_an_end_to_end_trace():
    criteria = criteria_for(Side.AI_AGENT, [])
    positive = next(cid for cid, c in criteria.items() if c.weight > 0)
    negative = next(cid for cid, c in criteria.items() if c.weight < 0)
    trace = _trace(agent=[_turn((positive, True), (negative, False))])
    result = score_trace(trace, {Side.AI_AGENT: criteria})[Side.AI_AGENT]
    assert result.score == 1.0 and result.available == criteria[positive].weight
