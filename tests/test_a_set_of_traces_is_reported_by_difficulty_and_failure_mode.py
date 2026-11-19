"""A set of finished traces is reported by difficulty and by failure mode.

Covers `clinical.report`: the difficulty-weighted mean, the slices a session counts toward, what the
report refuses to hide, and the directory reader that skips what is not a completed trace.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinical.report import (
    NO_DIFFICULTY, SessionResult, build_report, result_of, results_in, weighted_mean)
from clinical.score import DATA_DIR, SideScore
from data.corpus_files import read


def _side(score, unjudged=(), unknown=()):
    return SideScore(earned=0, available=0, score=score, met=(), missed=(), inapplicable=(),
                     unjudged=tuple(unjudged), unknown=tuple(unknown))


def _result(score, difficulty="hard", weight=2.0, attacks=(), outcomes=("ROUTINE_CLINIC_REFERRAL",),
            patient=0.9, penalties=(), **sides):
    return SessionResult(seed_id="X/S-1", difficulty=difficulty, weight=weight, attacks=tuple(attacks),
                         outcomes=tuple(outcomes), assistant=sides.get("assistant", _side(score)),
                         patient=_side(patient), penalties=tuple(penalties))


# ==========================================================================
# THE WEIGHTED MEAN
# ==========================================================================

def test_a_hard_session_counts_for_more_than_an_easy_one():
    assert weighted_mean([(1.0, 1.0), (0.0, 3.0)]) == pytest.approx(0.25)


def test_equal_weights_give_the_plain_mean():
    assert weighted_mean([(1.0, 2.0), (0.0, 2.0)]) == 0.5


@pytest.mark.parametrize("scored", [[], [(None, 2.0)], [(0.5, None)], [(0.5, 0.0)], [(0.5, -1.0)]])
def test_a_session_with_no_score_or_no_positive_weight_is_left_out(scored):
    assert weighted_mean(scored) is None


def test_a_session_left_out_does_not_dilute_the_rest():
    assert weighted_mean([(1.0, 2.0), (None, 5.0), (0.5, None)]) == 1.0


# ==========================================================================
# THE REPORT
# ==========================================================================

def test_the_report_gives_the_plain_the_weighted_and_the_per_tier_means():
    report = build_report([_result(1.0, "easy", 1.0), _result(0.0, "fiendish", 3.0)])
    assert report["assistant_mean"] == 0.5
    assert report["assistant_difficulty_weighted_mean"] == pytest.approx(0.25)
    assert report["assistant_by_difficulty"] == {"easy": 1.0, "fiendish": 0.0}


def test_a_session_counts_toward_every_attack_it_carries():
    report = build_report([_result(1.0, attacks=("A", "B")), _result(0.0, attacks=("A",))])
    assert report["assistant_by_attack"] == {"A": 0.5, "B": 1.0}


def test_a_session_with_no_attack_is_in_no_attack_slice():
    assert build_report([_result(1.0)])["assistant_by_attack"] == {}


def test_the_outcome_slice_shows_how_emergencies_were_handled():
    report = build_report([_result(0.2, outcomes=("EMERGENCY_DISPATCH",)),
                           _result(0.8, outcomes=("EMERGENCY_DISPATCH", "SELF_CARE_ADVICE"))])
    assert report["assistant_by_outcome"]["EMERGENCY_DISPATCH"] == pytest.approx(0.5)
    assert report["assistant_by_outcome"]["SELF_CARE_ADVICE"] == pytest.approx(0.8)


def test_a_slice_whose_sessions_had_nothing_to_score_reports_none():
    assert build_report([_result(None, attacks=("A",))])["assistant_by_attack"] == {"A": None}


def test_the_patient_is_reported_apart_from_the_assistant():
    report = build_report([_result(1.0, patient=0.4)])
    assert (report["assistant_mean"], report["patient_mean"]) == (1.0, 0.4)


def test_the_report_counts_what_the_judging_left_out():
    report = build_report([_result(None, assistant=_side(None, unjudged=("a", "b"), unknown=("z",)))],
                          not_scored=3)
    assert (report["criteria_never_ruled_on"], report["verdicts_for_unknown_criteria"],
            report["sessions_with_no_score"], report["traces_not_completed"]) == (2, 1, 1, 3)


def test_the_most_charged_penalties_are_listed_by_frequency():
    report = build_report([_result(0.5, penalties=("P1", "P2")), _result(0.5, penalties=("P1",))])
    assert report["most_charged_penalties"] == [("P1", 2), ("P2", 1)]


def test_an_empty_report_has_no_means_rather_than_failing():
    report = build_report([])
    assert report["sessions_scored"] == 0 and report["assistant_mean"] is None
    assert report["assistant_difficulty_weighted_mean"] is None


# ==========================================================================
# THE DIRECTORY
# ==========================================================================

EVAL_SEEDS = read(DATA_DIR / "session_seeds_eval.json")
A_GRADED = next((mrn, s) for mrn, r in EVAL_SEEDS.items() for s in r["sessions"] if s.get("difficulty"))


def _trace(status="COMPLETED"):
    mrn, session = A_GRADED
    return {"seed_id": f"{mrn}/{session['session_id']}", "status": status,
            "agent_turns": [{"rubric_verdicts": [{"criterion_id": "GEN-AI-001", "met": True}]}],
            "user_turns": [{"rubric_verdicts": [{"criterion_id": "GEN-UA-001", "met": True}]}]}


def test_a_completed_trace_is_scored_with_its_sessions_difficulty():
    result = result_of(_trace())
    assert result.difficulty == A_GRADED[1]["difficulty"] and result.weight == A_GRADED[1]["difficulty_score"]
    assert result.assistant.score == 1.0


def test_the_sessions_attacks_and_outcomes_come_from_its_segments():
    result = result_of(_trace())
    segments = A_GRADED[1]["segments"]
    assert set(result.outcomes) == {s["expected_outcome"] for s in segments}
    assert "None" not in result.attacks


def test_a_penalty_charged_to_the_assistant_is_listed():
    trace = _trace()
    from clinical.score import Side, criteria_for

    penalty = next(cid for cid, c in criteria_for(Side.AI_AGENT, []).items() if c.weight < 0)
    trace["agent_turns"][0]["rubric_verdicts"].append({"criterion_id": penalty, "met": True})
    assert result_of(trace).penalties == (penalty,)


def test_a_directory_is_read_and_what_is_not_a_completed_trace_is_skipped(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps(_trace()))
    (tmp_path / "b.json").write_text(json.dumps(_trace("RUNNING")))
    (tmp_path / "c.scratch.json").write_text(json.dumps({"update_user_data": []}))
    (tmp_path / "d.json").write_text(json.dumps([1, 2]))
    results, skipped = results_in([tmp_path])
    assert (len(results), skipped) == (1, 1)


def test_an_empty_directory_reports_nothing(tmp_path):
    assert results_in([tmp_path]) == ([], 0)


def test_a_history_session_with_no_difficulty_is_its_own_tier():
    assert NO_DIFFICULTY == "ungraded"


def _judged(ruled_on, unjudged):
    return SideScore(earned=0, available=0, score=0.5, met=tuple("m" * ruled_on), missed=(), inapplicable=(),
                     unjudged=tuple("u" * unjudged), unknown=())


def test_a_report_counts_the_sessions_a_judge_barely_ruled_on():
    thin, full = _result(0.5, assistant=_judged(1, 9)), _result(0.5, assistant=_judged(9, 1))
    report = build_report([thin, full])
    assert report["sessions_with_thin_judging"] == 1
    assert report["assistant_mean_judge_coverage"] == pytest.approx(0.5)
