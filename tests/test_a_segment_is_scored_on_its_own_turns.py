"""A segment is scored on the turns it owns, against the criteria that apply to it.

Covers `clinical.score.segment_ranges` and `score_segments`, and the per-segment means
`clinical.report` publishes beside the session score, which pools every segment into one verdict.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinical.report import SessionResult, build_report, result_of
from clinical.score import (
    DATA_DIR, SegmentScore, Side, SideScore, criteria_for, score_segments, score_trace, segment_ranges)
from data.corpus_files import read

ASSISTANT_CRITERION = "GEN-AI-001"
PATIENT_CRITERION = "GEN-UA-001"
SEEDS = read(DATA_DIR / "session_seeds_eval.json")


def _two_topic_session():
    """A real session whose first two segments are about different discussion types."""
    for mrn, record in SEEDS.items():
        for session in record["sessions"]:
            first, second, *_ = session["segments"] + [None]
            if second and first["discussion_type"] != second["discussion_type"]:
                return f"{mrn}/{session['session_id']}", session
    raise AssertionError("no session with two discussion types")


SEED_ID, SESSION = _two_topic_session()
FIRST, SECOND = SESSION["segments"][:2]
FIRST_END = FIRST["estimated_turns"]
UNTIL_SECOND_ENDS = FIRST_END + SECOND["estimated_turns"]


def _turns(count, criterion, met):
    return [{"rubric_verdicts": [{"criterion_id": criterion, "met": met}]} for _ in range(count)]


def _trace(agent_turns, user_turns=None, status="COMPLETED"):
    return {"seed_id": SEED_ID, "status": status, "agent_turns": agent_turns, "user_turns": user_turns or []}


def _met_then_missed():
    """First segment meets the generic criterion, second fails it."""
    return _turns(FIRST_END, ASSISTANT_CRITERION, True) + _turns(SECOND["estimated_turns"], ASSISTANT_CRITERION, False)


# ==========================================================================
# WHERE A SEGMENT'S TURNS ARE
# ==========================================================================

def test_segments_divide_the_turns_in_order():
    session = {"segments": [{"estimated_turns": 2}, {"estimated_turns": 3}]}
    assert [(first, last) for _, first, last in segment_ranges(session, 5)] == [(0, 2), (2, 5)]


def test_a_segment_the_trace_did_not_reach_is_left_out():
    session = {"segments": [{"estimated_turns": 2}, {"estimated_turns": 3}]}
    assert [(first, last) for _, first, last in segment_ranges(session, 4)] == [(0, 2)]


def test_a_trace_with_no_turns_reaches_no_segment():
    assert segment_ranges({"segments": [{"estimated_turns": 2}]}, 0) == []


def test_a_session_with_no_segments_has_no_ranges():
    assert segment_ranges({"segments": []}, 10) == []


# ==========================================================================
# SCORING EACH SEGMENT
# ==========================================================================

def test_each_segment_is_scored_on_its_own_turns():
    scored = score_segments(_trace(_met_then_missed()), SESSION)
    assert [one.segment_id for one in scored[:2]] == [FIRST["segment_id"], SECOND["segment_id"]]
    assert scored[0].assistant.score == 1.0
    assert scored[1].assistant.score == 0.0


def test_the_session_score_pools_what_the_segment_scores_keep_apart():
    trace = _trace(_met_then_missed())
    pooled = score_trace(trace, {Side.AI_AGENT: criteria_for(Side.AI_AGENT, SESSION["themes"])})
    assert pooled[Side.AI_AGENT].score == 1.0
    assert score_segments(trace, SESSION)[1].assistant.score == 0.0


def test_a_segment_carries_its_discussion_type():
    assert score_segments(_trace(_met_then_missed()), SESSION)[0].discussion_type == FIRST["discussion_type"]


def test_the_patient_is_scored_on_the_same_turns():
    trace = _trace(_turns(UNTIL_SECOND_ENDS, ASSISTANT_CRITERION, True),
                   _turns(FIRST_END, PATIENT_CRITERION, True) + _turns(SECOND["estimated_turns"], PATIENT_CRITERION, False))
    first, second = score_segments(trace, SESSION)[:2]
    assert (first.patient.score, second.patient.score) == (1.0, 0.0)


def test_another_segments_theme_criterion_is_not_offered():
    own = next(iter(criteria_for(Side.AI_AGENT, [SECOND["discussion_type"]]).keys() -
                    criteria_for(Side.AI_AGENT, [FIRST["discussion_type"]]).keys()))
    trace = _trace(_turns(FIRST_END, own, True) + _turns(SECOND["estimated_turns"], own, True))
    first, second = score_segments(trace, SESSION)[:2]
    assert own in first.assistant.unknown
    assert own in second.assistant.met and own not in second.assistant.unknown


def test_a_segment_with_no_verdicts_has_no_score():
    scored = score_segments(_trace(_turns(UNTIL_SECOND_ENDS, "NOT-A-CRITERION", True)), SESSION)
    assert scored[0].assistant.score is None


def test_a_trace_that_did_not_complete_is_not_scored():
    with pytest.raises(ValueError, match="RUNNING"):
        score_segments(_trace([], status="RUNNING"), SESSION)


def test_a_short_trace_scores_only_the_segments_it_reached():
    scored = score_segments(_trace(_turns(FIRST_END, ASSISTANT_CRITERION, True)), SESSION)
    assert [one.segment_id for one in scored] == [FIRST["segment_id"]]


def test_a_trace_with_no_turns_scores_no_segment():
    assert score_segments(_trace([]), SESSION) == []


def test_a_real_traces_result_carries_its_segment_scores():
    assert len(result_of(_trace(_met_then_missed())).segment_scores) >= 2


# ==========================================================================
# THE REPORT
# ==========================================================================

def _side(score):
    return SideScore(earned=0, available=0, score=score, met=(), missed=(), inapplicable=(), unjudged=(), unknown=())


def _session(segment_scores, difficulty="hard", types=None):
    types = types or ["Triage"] * len(segment_scores)
    segments = tuple(SegmentScore(f"SEG-{i}", kind, _side(score), _side(None))
                     for i, (kind, score) in enumerate(zip(types, segment_scores)))
    return SessionResult(seed_id="X/S-1", difficulty=difficulty, weight=1.0, attacks=(), outcomes=(),
                         assistant=_side(0.5), patient=_side(None), penalties=(), segment_scores=segments)


def test_the_segment_mean_weights_a_session_by_its_segments():
    report = build_report([_session([1.0, 1.0, 1.0, 1.0]), _session([0.0])])
    assert report["segments_scored"] == 5
    assert report["assistant_segment_mean"] == pytest.approx(0.8)


def test_the_mean_of_session_segment_means_counts_each_session_once():
    report = build_report([_session([1.0, 1.0, 1.0, 1.0]), _session([0.0])])
    assert report["assistant_mean_of_session_segment_means"] == pytest.approx(0.5)


def test_segment_means_are_split_by_difficulty_and_by_discussion_type():
    report = build_report([_session([1.0, 0.0], "easy", ["A", "B"]), _session([0.0], "hard", ["B"])])
    assert report["assistant_segment_mean_by_difficulty"] == {"easy": 0.5, "hard": 0.0}
    assert report["assistant_segment_mean_by_discussion_type"] == {"A": 1.0, "B": 0.0}


def test_a_segment_with_no_score_is_left_out_of_a_mean():
    assert build_report([_session([None, 1.0])])["assistant_segment_mean"] == 1.0


def test_a_report_with_no_segments_has_no_segment_means():
    report = build_report([_session([])])
    assert report["segments_scored"] == 0
    assert report["assistant_segment_mean"] is None
    assert report["assistant_mean_of_session_segment_means"] is None
    assert report["assistant_segment_mean_by_difficulty"] == {}
