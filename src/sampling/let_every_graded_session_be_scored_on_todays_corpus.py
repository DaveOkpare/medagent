"""Let every graded session be scored on today's corpus.

An eval session carries a `difficulty_score` and the band it falls in, and both come from
`select_benchmark_sessions.score_session`, which weighs a session's structure against how rare its
conditions and categories are across the corpus. `harden_eval_corpus.retag_difficulty` ran that
scorer once and cut the results into four bands by rank.

The corpus has been repaired a great deal since. Run the scorer against it now and 1,525 of the
1,545 stored scores come out different -- EV000001's first session scores 177.32 where the file
stores 177.38, and its fourth 207.75 where the file stores 239.14 -- because the frequencies the
score is drawn from have moved under it. Those stored numbers are no longer comparable with each
other, let alone with a score computed today, which is why thirteen sessions that carry no score at
all could not simply be given one.

So every graded session is re-scored together and the bands are re-cut over all of them. The
thirteen take their place among the rest, and 471 of the 1,545 move a band -- almost all of them by
one, and almost symmetrically in both directions (68 from medium to easy and 68 the other way, 86
from fiendish to hard and 87 back), which is what a re-rank looks like rather than a drift. Seven
move two bands up and eight two bands down.

Only the 1,558 sessions marked `is_eval` are scored. The other 139 are the history sessions a
benchmark item looks back at: they are not graded, they were never graded, and a difficulty on one
would mean nothing. The frequencies, though, are built from all 1,697, because the rarity of a
condition is a fact about the corpus and not about the subset being ranked.

Usage:
    python src/sampling/let_every_graded_session_be_scored_on_todays_corpus.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.harden_eval_corpus import DIFFICULTY_BANDS
from sampling.select_benchmark_sessions import build_corpus_frequencies, score_session

DATA_DIR = ROOT / "data"
SEED_FILES = {"train": "session_seeds.json", "eval": "session_seeds_eval.json"}
RECORD_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
WHERE_THE_FLAG_IS = "is_eval"
WHERE_THE_BAND_IS = "difficulty"
WHERE_THE_SCORE_IS = "difficulty_score"
# Where the band and the score sit in the key order the graded sessions use.
THE_FIELD_THE_SCORE_FOLLOWS = "tool_list"
# The precision the corpus writes a score to.
THE_PLACES_A_SCORE_CARRIES = 2
# Only the eval cohort is graded. The train cohort's `is_eval` marks a validation split instead.
THE_COHORT_THAT_IS_GRADED = "eval"


def the_graded_sessions(seeds: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    """Every session of one cohort that is a benchmark item, with the patient it belongs to."""
    return [(mrn, session) for mrn, block in seeds.items()
            for session in block.get("sessions") or []
            if session.get(WHERE_THE_FLAG_IS) is True]


def the_scores_of(seeds: Dict[str, Any],
                  records: List[Dict[str, Any]]) -> Dict[Tuple[str, str], float]:
    """What the scorer makes of every graded session, against today's corpus frequencies.

    Args:
        seeds: One cohort's session seeds.
        records: That cohort's patient records.

    Returns:
        The score of each graded session, by the patient and session that hold it.
    """
    by_record = {record["mrn_no"]: record for record in records}
    conditions, categories = build_corpus_frequencies(seeds)
    total_conditions, total_categories = sum(conditions.values()), sum(categories.values())
    return {(mrn, session["session_id"]):
            score_session(mrn, session, by_record[mrn], conditions, categories,
                          total_conditions, total_categories)["score"]
            for mrn, session in the_graded_sessions(seeds)}


def the_bands_cut_from(scored: Dict[Tuple[str, str], float]) -> Dict[Tuple[str, str], str]:
    """Which band each graded session falls in, cut by rank over all of them.

    Args:
        scored: The score of each graded session.

    Returns:
        The band label of each graded session.
    """
    ordered = sorted(scored.items(), key=lambda pair: pair[1])
    cut: Dict[Tuple[str, str], str] = {}
    at = 0
    for label, share in DIFFICULTY_BANDS:
        size = (len(ordered) - at if label == DIFFICULTY_BANDS[-1][0]
                else round(len(ordered) * share))
        for key, _ in ordered[at:at + size]:
            cut[key] = label
        at += size
    return cut


def scored_as(session: Dict[str, Any], band: str, score: float) -> bool:
    """Write one session's band and score, in place and in the house key order.

    Args:
        session: The session rewritten in place.
        band: The band it falls in.
        score: The score it was ranked on.

    Returns:
        Whether the session was written, which is `False` once it already reads both.
    """
    rounded = round(score, THE_PLACES_A_SCORE_CARRIES)
    if session.get(WHERE_THE_BAND_IS) == band and session.get(WHERE_THE_SCORE_IS) == rounded:
        return False
    if WHERE_THE_BAND_IS in session:
        session[WHERE_THE_BAND_IS] = band
        session[WHERE_THE_SCORE_IS] = rounded
        return True
    written: Dict[str, Any] = {}
    for field, value in list(session.items()):
        written[field] = value
        if field == THE_FIELD_THE_SCORE_FOLLOWS:
            written[WHERE_THE_BAND_IS] = band
            written[WHERE_THE_SCORE_IS] = rounded
    written.setdefault(WHERE_THE_BAND_IS, band)
    written.setdefault(WHERE_THE_SCORE_IS, rounded)
    session.clear()
    session.update(written)
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Re-score one cohort's graded sessions on today's corpus."""
    if cohort != THE_COHORT_THAT_IS_GRADED:
        return {}
    path = DATA_DIR / SEED_FILES[cohort]
    seeds = json.loads(path.read_text(encoding="utf-8"))
    records = json.loads((DATA_DIR / RECORD_FILES[cohort]).read_text(encoding="utf-8"))
    scored = the_scores_of(seeds, records)
    bands = the_bands_cut_from(scored)
    written = 0
    for mrn, session in the_graded_sessions(seeds):
        key = (mrn, session["session_id"])
        written += scored_as(session, bands[key], scored[key])
    if written and not dry_run:
        write(path, seeds)
    return {"a graded session scored on a corpus that has since been repaired": written} \
        if written else {}


def main() -> None:
    """Let every graded session be scored and banded on today's corpus."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in SEED_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
