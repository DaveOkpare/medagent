"""
Marks a stratified 10% of data/session_seeds.json's sessions is_eval=True, for
use as a held-out validation split during training.

NOTE on repurposing `is_eval`: this field already existed, previously written
by select_benchmark_sessions.py to flag a ~150-250-session *hardest-difficulty*
benchmark subset (a different concept -- adversarial stress-testing, not a
representative validation split; the real benchmark/eval cohort for that
purpose is the separate data/session_seeds_eval.json file, 229 patients, built
after select_benchmark_sessions.py was written). Per explicit request this
field is repurposed here to mean "held-out training validation sample" going
forward; running this script overwrites whatever select_benchmark_sessions.py
last wrote to it. If both purposes are ever needed simultaneously, they should
get distinct field names -- flagged, not resolved, by this script.

Stratifies proportionally across (discussion_type, expected_outcome) jointly
(the two fields most predictive of what a session is actually testing) so the
validation sample's own distribution mirrors the full corpus's, rather than
either a hardest-only or a uniformly-random sample that could over/under-
represent a rare combination. Within each stratum, sessions are chosen by
weighted-without-replacement (Efraimidis-Spirakis, rng.random() ** (1/1) here
since within a stratum every session is equally likely -- i.e. plain random
sampling) so a rerun with a different --seed reshuffles which sessions land in
validation without changing the per-stratum proportions.

Usage:
    python src/sampling/mark_train_validation_split.py [--fraction 0.1] [--seed N] [--dry-run]
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

SESSIONS_PATH = Path(__file__).resolve().parents[1] / "data" / "session_seeds.json"


def _session_stratum(session: Dict[str, Any]) -> Tuple[str, str]:
    """The joint (discussion_type, expected_outcome) of a session's FIRST
    segment -- a session can carry up to 4 segments of different types, but its
    first segment sets the scenario a reviewer would file it under."""
    first_seg = session["segments"][0]
    return first_seg["discussion_type"], first_seg["expected_outcome"]


def stratified_validation_keys(session_seeds: Dict[str, Any], fraction: float,
                                rng: random.Random) -> set:
    by_stratum: Dict[Tuple[str, str], List[Tuple[str, str]]] = defaultdict(list)
    for mrn_no, record in session_seeds.items():
        for session in record["sessions"]:
            by_stratum[_session_stratum(session)].append((mrn_no, session["session_id"]))

    selected = set()
    for stratum_sessions in by_stratum.values():
        rng.shuffle(stratum_sessions)
        n_take = round(len(stratum_sessions) * fraction)
        selected.update(stratum_sessions[:n_take])
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=20260912)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    session_seeds = json.loads(SESSIONS_PATH.read_text(encoding="utf-8"))
    rng = random.Random(args.seed)
    selected_keys = stratified_validation_keys(session_seeds, args.fraction, rng)

    n_total = n_true = 0
    for mrn_no, record in session_seeds.items():
        for session in record["sessions"]:
            n_total += 1
            session["is_eval"] = (mrn_no, session["session_id"]) in selected_keys
            n_true += session["is_eval"]

    print(f"Marked {n_true}/{n_total} sessions ({100 * n_true / n_total:.1f}%) is_eval=True "
          f"(target {100 * args.fraction:.0f}%), stratified by (discussion_type, expected_outcome).")

    if args.dry_run:
        print("--dry-run: not writing.")
        return

    SESSIONS_PATH.write_text(json.dumps(session_seeds, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {SESSIONS_PATH}")


if __name__ == "__main__":
    main()
