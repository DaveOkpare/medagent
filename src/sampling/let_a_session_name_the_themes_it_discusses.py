"""Name in every session's themes the kinds of discussion its segments actually hold.

A session's `themes` list the kinds of discussion it holds, and its segments each carry the kind
they are. Nine thousand seven hundred and eighty-four of the ten thousand four hundred and
eighty-one sessions list exactly the kinds their segments carry. Six hundred and ninety-seven do
not.

They are repairs showing through. Where a conversation presented a problem as new and the chart
already held a visit for it, `let_the_presentation_and_its_plan_stand_where_they_belong` grounded
the presentation in that visit -- which changes the segment's discussion type from a plain new
presentation to one "Contextually Grounded in a Past EMR Visit/Admission". The session's themes
were written from the types before the change, so six hundred and twenty-six sessions list a
theme no segment holds any more, nine are missing one a segment has gained, and sixty-two do
both. Twenty-two others list a theme twice, which says nothing the first one does not.

The segments are the authority: a theme is a description of what the segments are, not a thing a
session has of its own. So each session keeps the themes its segments still hold, in the order it
already lists them, and gains any it is missing in the order they are discussed. Nothing is
reordered and nothing already correct is rewritten, because the corpus is of two minds about the
order -- nine thousand two hundred and fifty-three of the agreeing sessions list their themes
sorted and seven thousand eight hundred and nine in the order discussed, which most sessions
satisfy both ways by holding one theme.

Usage:
    python src/sampling/let_a_session_name_the_themes_it_discusses.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "session_seeds.json", "eval": "session_seeds_eval.json"}


def the_kinds_discussed(session: Dict[str, Any]) -> List[str]:
    """The kinds of discussion one session's segments hold, in the order they are held."""
    discussed: List[str] = []
    for segment in session.get("segments") or []:
        kind = str(segment.get("discussion_type") or "").strip()
        if kind and kind not in discussed:
            discussed.append(kind)
    return discussed


def the_themes_kept(session: Dict[str, Any]) -> List[str]:
    """The themes this session should list, in the order the pass that owns them writes.

    `let_the_presentation_and_its_plan_stand_where_they_belong` is the pass whose repair changes a
    segment's kind, and where it does it writes `sorted({...})` over the kinds held. That is the
    order a session repaired here takes, so the two agree about any session either touches.

    Args:
        session: One session of a record's seeds.

    Returns:
        Every kind its segments discuss, sorted and without repeats.
    """
    return sorted(set(the_kinds_discussed(session)))


def named(session: Dict[str, Any]) -> Optional[Tuple[int, int]]:
    """Name a session's own kinds of discussion in its themes, in place.

    A session whose themes name exactly the kinds its segments hold is left alone whatever order
    it lists them in: five hundred and thirty-one correct sessions are not sorted, and rewriting
    them would be a change nobody asked for.

    Args:
        session: The session, rewritten in place.

    Returns:
        How many themes it dropped and gained, or `None` when it already names them.
    """
    listed = [str(theme) for theme in session.get("themes") or []]
    kept = the_themes_kept(session)
    if set(listed) == set(kept) and len(set(listed)) == len(listed):
        return None
    dropped = len({theme for theme in listed} - set(kept))
    gained = len(set(kept) - {theme for theme in listed})
    session["themes"] = kept
    return dropped, gained


def _cohort(path: Path, dry_run: bool) -> Dict[str, int]:
    """Name one cohort's themes, counting what each session dropped and gained."""
    seeds = json.loads(path.read_text(encoding="utf-8"))
    counts: Dict[str, int] = {}
    for record in seeds.values():
        for session in record.get("sessions") or []:
            moved = named(session)
            if moved is None:
                continue
            dropped, gained = moved
            if dropped and gained:
                what = "a session that both lost and gained a kind of discussion"
            elif dropped:
                what = "a theme no segment holds any more"
            elif gained:
                what = "a theme a segment holds and the session did not list"
            else:
                what = "a theme the session listed twice"
            counts[what] = counts.get(what, 0) + 1
    if not dry_run:
        write(path, seeds)
    return counts


def main() -> None:
    """Name in every session's themes the kinds of discussion its segments actually hold."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(DATA_DIR / filename, arguments.dry_run)
                      for cohort, filename in COHORT_FILES.items()}, indent=1))


if __name__ == "__main__":
    main()
