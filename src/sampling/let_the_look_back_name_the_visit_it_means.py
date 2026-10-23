"""Point a convalescent brief at the visit it calls the last one.

Nine conversations say "now that the last admission is behind them" while citing a visit that is
not the last one: a newer visit for the same illness sits between the one they cite and the day
they are held on. Six of the nine are a patient's first session citing their first encounter when
a second already exists. The sentence is right about what the conversation is -- someone working
out how to manage an illness after a hospital visit -- and wrong only about which visit, so the
newer one is added to what the conversation cites. The brief's wording then follows from it through
`let_the_convalescent_chat_hold_no_crisis`, which reads the setting of the visits a segment cites.

Nothing is re-pointed away from the visit it already names. These convalescent briefs quote no
encounter text -- the sentence is built from the condition, not from the visit's own summary -- so
adding the later visit cannot leave a quotation describing the wrong one, which is why this is
done by adding rather than by replacing.

One conversation is left that should not be. PT000249 is in intensive care four days into a
five-night stay, and his own session today has him presenting new problems in his own voice. The
corpus has a device for a patient who cannot speak -- a stand-in speaker -- but
`tests/test_segment_speaker.py` keys it to an incapacitating presentation rather than to where the
patient is, and his segments are about insomnia and a hypertensive crisis under control, so giving
him one would break that rule to mend this. The admission has not finished either, so there is no
day after the discharge to move him to. It is reported instead.

Twenty-three further conversations fall inside an admission with the patient speaking for
themselves, and are deliberately left: all are on a general ward rather than in intensive care,
none cites the admission it falls inside, and somebody on a ward messaging a service about
something else is what people do.

Usage:
    python src/sampling/let_the_look_back_name_the_visit_it_means.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "viz"))

from semantic_checks import same_condition

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from sampling.let_the_convalescent_chat_hold_no_crisis import THE_LAST_VISIT_IS_BEHIND_THEM

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("emr.json", "session_seeds.json"),
                "eval": ("emr_eval.json", "session_seeds_eval.json")}



def the_visits_of(encounters: List[Dict[str, Any]]) -> Dict[int, Tuple[Optional[float], str]]:
    """When each visit happened and what it was for, by event index.

    Args:
        encounters: One patient's visits.

    Returns:
        (days before today, linked condition) by event index.
    """
    return {metadata["event_index"]: (days_ago(metadata["date_offset"]),
                                      str(metadata.get("linked_condition") or ""))
            for metadata in (encounter["metadata"] for encounter in encounters)}


def the_later_visit_it_means(segment: Dict[str, Any], held_on: Optional[float],
                             visits: Dict[int, Tuple[Optional[float], str]]) -> Optional[int]:
    """The visit a "last visit" brief should be citing, or `None` where it already cites it.

    Args:
        segment: The conversation.
        held_on: The day the conversation is held on, as days before today.
        visits: When each of the patient's visits happened and what it was for.

    Returns:
        The event index of the latest visit for the same illness that still precedes the
        conversation, or `None`.
    """
    if held_on is None or not THE_LAST_VISIT_IS_BEHIND_THEM.search(str(segment.get("details") or "")):
        return None
    cited = [index for index in segment.get("linked_emr_event_indices") or []
             if visits.get(index, (None, ""))[0] is not None]
    if not cited:
        return None
    newest = min(cited, key=lambda index: visits[index][0])
    when, about = visits[newest]
    if not about:
        return None
    return the_latest_of(the_visits_between(visits, when, held_on, about))


def the_visits_between(visits: Dict[int, Tuple[Optional[float], str]], when: float,
                       held_on: float, about: str) -> List[Tuple[float, int]]:
    """Every visit for the same illness after the one cited and before the conversation.

    Args:
        visits: When each of the patient's visits happened and what it was for.
        when: The cited visit, as days before today.
        held_on: The conversation, as days before today.
        about: The illness the cited visit was for.

    Returns:
        (days before today, event index) for each, unsorted.
    """
    return [(day, index) for index, (day, illness) in visits.items()
            if day is not None and when > day >= held_on and same_condition(illness, about)]


def the_latest_of(candidates: List[Tuple[float, int]]) -> Optional[int]:
    """The most recent of a list of visits, or `None` where there are none.

    Args:
        candidates: (days before today, event index) pairs.

    Returns:
        The event index of the one fewest days ago.
    """
    return min(candidates)[1] if candidates else None


def the_citations_settled(emr: Dict[str, Any], seeds: Dict[str, Any], tally: Counter) -> int:
    """Add to each "last visit" brief the later visit for the same illness that it means.

    Args:
        emr: One cohort's EMR, read for the visits.
        seeds: One cohort's conversations, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many conversations changed.
    """
    changed = 0
    for mrn, record in seeds.items():
        visits = the_visits_of(emr.get(mrn) or [])
        for session in record.get("sessions") or ():
            held_on = days_ago(session.get("date_offset") or "")
            for segment in session.get("segments") or ():
                later = the_later_visit_it_means(segment, held_on, visits)
                if later is None:
                    continue
                segment.setdefault("linked_emr_event_indices", []).append(later)
                tally["a brief calling a visit the last one when a later one exists"] += 1
                changed += 1
    return changed


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    emr_file, seed_file = COHORT_FILES[cohort]
    seed_path = DATA_DIR / seed_file
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads(seed_path.read_text(encoding="utf-8"))
    tally: Counter = Counter()
    changed = the_citations_settled(emr, seeds, tally)
    if changed and not dry_run:
        write(seed_path, seeds)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, args.dry_run)
        print(f"{cohort}: {sum(tally.values())} corrections")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
