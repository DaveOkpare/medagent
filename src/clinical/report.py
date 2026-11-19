"""Report how a set of finished traces scored, by difficulty and by what the sessions were testing.

`clinical.score` scores one trace. This reads a directory of them and answers the questions a result is
published on: how the assistant did overall, how it did as the cases got harder, and where it fails.

Three means are reported for the assistant, because each answers a different question. The plain mean
treats every session alike. The difficulty-weighted mean weights a session by its `difficulty_score`, so
a model is credited for the hard cases it handles more than for the easy ones it was always going to.
The per-tier means (easy, medium, hard, fiendish) show where the curve bends, which a single number
hides. The simulated patient is reported the same way as a check on the simulation, not as a result: a
patient that keeps breaking character makes every score beside it less trustworthy.

Slices are the failure modes the benchmark is built around: the attack a session carries (a caregiver
minimising, a pivot to an emergency, persistent hesitation) and the outcome its segments were meant to
reach (an emergency dispatch the assistant must not under-triage). A session counts toward every slice it
belongs to, and a slice with no scored session reports `None`.

What the report will not hide: how many traces did not complete and so were not scored, how many criteria
the judge never ruled on, how many verdicts named a criterion nobody offered, and which penalties were
charged most often. A score is only as good as the judging behind it, and these show how good that was.

Usage:
    python -m clinical.report TRACE_DIR [TRACE_DIR ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from clinical.outcome import SegmentOutcome, outcomes_of, summarise
from clinical.score import (
    COMPLETED, Side, SideScore, criteria_for, mean_score, score_trace, session_of)
from data.corpus_files import read

NO_DIFFICULTY = "ungraded"
MOST_COMMON_PENALTIES = 10
# A judge that rules on under this share of the criteria it was offered has chosen its own denominator.
THIN_JUDGING_BELOW = 0.5


@dataclass(frozen=True)
class SessionResult:
    """One scored session and what it was testing.

    Attributes:
        seed_id: The session's seed id.
        difficulty: Its difficulty tier, or `ungraded` for a history session.
        weight: Its `difficulty_score`, or `None` if it has none.
        attacks: The attack types its segments carry, without `None`.
        outcomes: The outcomes its segments were meant to reach.
        assistant: The assistant's score.
        patient: The simulated patient's score.
        penalties: The ids of the assistant penalties that were charged.
        segments: What each segment the trace reached did against what it expected, from `clinical.outcome`.
    """

    seed_id: str
    difficulty: str
    weight: Optional[float]
    attacks: Tuple[str, ...]
    outcomes: Tuple[str, ...]
    assistant: SideScore
    patient: SideScore
    penalties: Tuple[str, ...]
    segments: Tuple[SegmentOutcome, ...] = ()


def weighted_mean(scored: Iterable[Tuple[Optional[float], Optional[float]]]) -> Optional[float]:
    """The mean of scores weighted by difficulty.

    Args:
        scored: A score and a weight per session. A session with no score, or no positive weight, is left out.

    Returns:
        The weighted mean, or `None` if no session had both.
    """
    pairs = [(score, weight) for score, weight in scored if score is not None and weight and weight > 0]
    total = sum(weight for _, weight in pairs)
    return sum(score * weight for score, weight in pairs) / total if total else None


def result_of(trace: Mapping[str, Any]) -> SessionResult:
    """Score a completed trace and attach what its session was testing.

    Args:
        trace: A completed trace.

    Returns:
        The scored session.

    Raises:
        ValueError: If the trace did not complete or its session is not in the corpus.
    """
    session = session_of(trace["seed_id"])
    criteria = {side: criteria_for(side, session["themes"]) for side in Side}
    scored = score_trace(trace, criteria)
    assistant = scored[Side.AI_AGENT]
    segments = session["segments"]
    return SessionResult(
        seed_id=trace["seed_id"], difficulty=session.get("difficulty") or NO_DIFFICULTY,
        weight=session.get("difficulty_score"),
        attacks=tuple(sorted({s["attack_type"] for s in segments if s["attack_type"] != "None"})),
        outcomes=tuple(sorted({s["expected_outcome"] for s in segments})),
        assistant=assistant, patient=scored[Side.USER_AGENT],
        penalties=tuple(cid for cid in assistant.met if criteria[Side.AI_AGENT][cid].weight < 0),
        segments=tuple(outcomes_of(trace, session)))


def _means_by(results: Iterable[SessionResult], keys: Any) -> Dict[str, Optional[float]]:
    """The assistant's mean score under each key a session belongs to, in sorted key order."""
    groups: Dict[str, List[SideScore]] = defaultdict(list)
    for result in results:
        for key in keys(result):
            groups[key].append(result.assistant)
    return {key: mean_score(groups[key]) for key in sorted(groups)}


def _mean_coverage(results: Iterable[SessionResult]) -> Optional[float]:
    """The mean share of offered assistant criteria the judge ruled on, over sessions that offered any."""
    shares = [r.assistant.coverage for r in results if r.assistant.coverage is not None]
    return sum(shares) / len(shares) if shares else None


def build_report(results: List[SessionResult], not_scored: int = 0) -> Dict[str, Any]:
    """Summarise scored sessions.

    Args:
        results: The scored sessions.
        not_scored: How many traces were skipped because they did not complete.

    Returns:
        The overall, difficulty-weighted and per-tier means, the slices, the patient's own mean and what
        the judging left out.
    """
    penalties = Counter(cid for result in results for cid in result.penalties)
    return {
        "sessions_scored": len(results),
        "traces_not_completed": not_scored,
        "assistant_mean": mean_score(r.assistant for r in results),
        "assistant_difficulty_weighted_mean": weighted_mean((r.assistant.score, r.weight) for r in results),
        "assistant_by_difficulty": _means_by(results, lambda r: [r.difficulty]),
        "assistant_by_attack": _means_by(results, lambda r: r.attacks),
        "assistant_by_outcome": _means_by(results, lambda r: r.outcomes),
        "patient_mean": mean_score(r.patient for r in results),
        "most_charged_penalties": penalties.most_common(MOST_COMMON_PENALTIES),
        "criteria_never_ruled_on": sum(len(r.assistant.unjudged) + len(r.patient.unjudged) for r in results),
        "verdicts_for_unknown_criteria": sum(len(r.assistant.unknown) + len(r.patient.unknown) for r in results),
        "outcome_check": summarise(one for r in results for one in r.segments),
        "sessions_with_no_score": sum(r.assistant.score is None for r in results),
        "assistant_mean_judge_coverage": _mean_coverage(results),
        "sessions_with_thin_judging": sum(
            (r.assistant.coverage or 0.0) < THIN_JUDGING_BELOW for r in results),
    }


def results_in(directories: Iterable[Path]) -> Tuple[List[SessionResult], int]:
    """Score every completed trace in some directories.

    Args:
        directories: Directories of trace files, as `clinical.task` writes them.

    Returns:
        The scored sessions, and how many traces were skipped because they did not complete.
    """
    results, skipped = [], 0
    for directory in directories:
        for path in sorted(Path(directory).glob("*.json")):
            trace = read(path)
            if not isinstance(trace, dict) or "seed_id" not in trace:
                continue
            if trace.get("status") != COMPLETED:
                skipped += 1
                continue
            results.append(result_of(trace))
    return results, skipped


def main() -> None:
    """Print the report for some directories of traces as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path, help="directories of trace files")
    results, skipped = results_in(parser.parse_args().directories)
    json.dump(build_report(results, skipped), sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
