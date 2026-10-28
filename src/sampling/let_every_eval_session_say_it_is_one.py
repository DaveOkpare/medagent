"""Let every session say whether it is an eval item.

A session carries `is_eval`, and the two cohorts use it for different things: in the train corpus it
marks a ten per cent training-validation split, and in the eval corpus it marks the benchmark
target. Thirteen eval sessions carry the key at all -- 1,545 read true, 139 read false, and these
thirteen have no key.

The value is not a judgement. No record in either cohort mixes the flag: of the 495 eval records,
137 are false throughout and one more holds two false sessions, and every other record is true
throughout. All thirteen sit in records that are true throughout, so each takes true, which is what
its own siblings say.

What the thirteen are also missing is not filled in. Each lacks `difficulty`, `difficulty_score`
and `supplementary_tools` as well, and none of the three can be honestly supplied:

* The score is no longer reproducible. `harden_eval_corpus.retag_difficulty` computes it from
  corpus frequencies with `build_eval_sessions.score_session`, and running that scorer against
  today's corpus gives EV000001's first session 177.32 where the file stores 177.38, and its
  fourth 207.75 where the file stores 239.14. The stored scores were computed before the segments
  were repaired, so a freshly computed one is not on the same scale as the 1,545 already there,
  and re-running the scorer across the cohort would re-cut every band.

* The band follows the score, so it cannot be assigned either. The four bands are contiguous and
  do not overlap -- easy runs 24.39 to 57.50, medium to 116.88, hard to 203.75 and fiendish to
  380.01 -- which is only useful if the score being placed is comparable.

* `supplementary_tools` is never rebuilt. Thirty-one train sessions lack it too, so its absence is
  tolerated across the corpus, and rebuilding it is what that list's own owner refuses to do.

Usage:
    python src/sampling/let_every_eval_session_say_it_is_one.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
SEED_FILES = {"train": "session_seeds.json", "eval": "session_seeds_eval.json"}
WHERE_THE_FLAG_IS = "is_eval"
# Where the flag sits in the key order the other 1,545 sessions use.
THE_FIELD_THE_FLAG_FOLLOWS = "tool_list"


class AsTheSessionIsFlagged(NamedTuple):
    """One session carrying no `is_eval` key at all."""

    mrn: str
    session_id: str
    it_is_an_eval_item: bool


AS_THE_SESSION_IS_FLAGGED: Dict[str, Tuple[AsTheSessionIsFlagged, ...]] = {
    "train": (),
    "eval": (
        AsTheSessionIsFlagged("EV000062", "S-003", True),
        AsTheSessionIsFlagged("EV000071", "S-004", True),
        AsTheSessionIsFlagged("EV000077", "S-002", True),
        AsTheSessionIsFlagged("EV000095", "S-002", True),
        AsTheSessionIsFlagged("EV000110", "S-004", True),
        AsTheSessionIsFlagged("EV000110", "S-007", True),
        AsTheSessionIsFlagged("EV000116", "S-007", True),
        AsTheSessionIsFlagged("EV000133", "S-002", True),
        AsTheSessionIsFlagged("EV000141", "S-002", True),
        AsTheSessionIsFlagged("EV000154", "S-004", True),
        AsTheSessionIsFlagged("EV000215", "S-003", True),
        AsTheSessionIsFlagged("EV000224", "S-007", True),
        AsTheSessionIsFlagged("EV000226", "S-004", True),
    ),
}


def the_session_of(block: Dict[str, Any], session_id: str) -> Optional[Dict[str, Any]]:
    """One session of a patient's seed block, found by the id it names itself with."""
    return next((session for session in block.get("sessions") or []
                 if session.get("session_id") == session_id), None)


def the_flag_its_siblings_hold(block: Dict[str, Any]) -> Optional[bool]:
    """What the other sessions of one record say, or `None` where they disagree or are silent.

    Args:
        block: One patient's seed block.

    Returns:
        The flag every sibling that carries it holds.
    """
    held = {session[WHERE_THE_FLAG_IS] for session in block.get("sessions") or []
            if WHERE_THE_FLAG_IS in session}
    return held.pop() if len(held) == 1 else None


def flagged(session: Dict[str, Any], row: AsTheSessionIsFlagged) -> bool:
    """Write one session's `is_eval` flag, in place and in the house key order.

    Args:
        session: The session rewritten in place.
        row: The session named and the flag it takes.

    Returns:
        Whether the flag was written, which is `False` once the session already carries it.
    """
    if WHERE_THE_FLAG_IS in session:
        return False
    written = {}
    for field, value in list(session.items()):
        written[field] = value
        if field == THE_FIELD_THE_FLAG_FOLLOWS:
            written[WHERE_THE_FLAG_IS] = row.it_is_an_eval_item
    written.setdefault(WHERE_THE_FLAG_IS, row.it_is_an_eval_item)
    session.clear()
    session.update(written)
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's sessions each say whether they are an eval item.

    Raises:
        ValueError: If a measured session is gone, or its own siblings deny the flag it takes.
    """
    path = DATA_DIR / SEED_FILES[cohort]
    seeds = json.loads(path.read_text(encoding="utf-8"))
    written = 0
    for row in AS_THE_SESSION_IS_FLAGGED[cohort]:
        block = seeds.get(row.mrn) or {}
        session = the_session_of(block, row.session_id)
        if session is None:
            msg = f"No session {row.session_id} of {row.mrn}"
            raise ValueError(msg)
        held = the_flag_its_siblings_hold(block)
        if held is not row.it_is_an_eval_item:
            msg = (f"{row.mrn} siblings say {held!r}, not {row.it_is_an_eval_item!r}")
            raise ValueError(msg)
        written += flagged(session, row)
    if written and not dry_run:
        write(path, seeds)
    return {"a session saying nothing about whether it is an eval item": written} if written else {}


def main() -> None:
    """Let every session say whether it is an eval item."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in SEED_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
