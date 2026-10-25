"""Ground thirty care-plan conversations in the latest review of the illness they plan for.

A conversation that works out how to live with an illness over months is given the visits it may
read, and thirty of them are given only an old one. Udo's family is building a plan for his chronic
obstructive pulmonary disease today and the record it may read is a visit six hundred days ago,
though he was seen for the same disease two hundred and seventy days ago, eighty days ago and
sixty-five days ago. PT000175's hypertension plan reads a visit from seven years back with four
later ones on the chart.

This narrows the rule the stale-citation rows were refuted under. Five hundred and seventy-nine of
them make no claim about recency -- "it's back like last time" and "help me understand an earlier
visit" are about the older visit on purpose, and so is a request to retrieve one detail from one
note -- and those are still left alone. A plan is the exception, because a plan is about what to do
next, and the current state of an illness is the thing it has to be built on. A plan that cannot
see the exacerbation two months ago is a plan built on a patient who no longer exists.

The latest review is added rather than substituted, and none of the thirty briefs quotes the visit
it cites, so no sentence anywhere ends up describing the wrong visit. The older citation stays
because a plan for a long illness is entitled to its history.

Usage:
    python src/sampling/let_the_care_plan_stand_on_the_latest_review.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "viz"))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from sampling.let_the_look_back_name_the_visit_it_means import (
    the_latest_of, the_visits_between, the_visits_of)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("emr.json", "session_seeds.json"),
                "eval": ("emr_eval.json", "session_seeds_eval.json")}

# The one discussion type whose whole subject is what to do from here on.
A_PLAN_FOR_LIVING_WITH_IT = ("Collaborative Care/Lifestyle-Change Program Development "
                             "(e.g. a weight-management plan, a postpartum-depression support "
                             "plan, a diabetes lifestyle plan)")


def the_review_it_should_stand_on(segment: Dict[str, Any], held_on: Optional[float],
                                  visits: Dict[int, Tuple[Optional[float], str]]) -> Optional[int]:
    """The latest review of the illness a plan is for, or `None` where it already reads it.

    Args:
        segment: The conversation.
        held_on: The day the conversation is held on, as days before today.
        visits: When each of the patient's visits happened and what it was for.

    Returns:
        The event index of the most recent visit for the same illness that still precedes the
        conversation, or `None`.
    """
    if held_on is None or segment.get("discussion_type") != A_PLAN_FOR_LIVING_WITH_IT:
        return None
    read = [index for index in segment.get("linked_emr_event_indices") or []
            if visits.get(index, (None, ""))[0] is not None]
    if not read:
        return None
    newest = min(read, key=lambda index: visits[index][0])
    when, subject = visits[newest]
    # The illness to bring a plan up to date on is the one the plan is for, not whatever the visit
    # it happens to cite is filed under. PT000301's COPD plan cites a visit filed as chronic heart
    # failure -- the two run together through that record -- and reading the file rather than the
    # plan sent it on to the next heart failure review, which holds no COPD at all.
    about = str(segment.get("specific_condition_name") or "") or subject
    if not about:
        return None
    return the_latest_of(the_visits_between(visits, when, held_on, about))


def the_plans_grounded(emr: Dict[str, Any], seeds: Dict[str, Any], tally: Counter) -> int:
    """Add to each care plan the latest review of the illness it plans for.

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
                latest = the_review_it_should_stand_on(segment, held_on, visits)
                if latest is None:
                    continue
                segment.setdefault("linked_emr_event_indices", []).append(latest)
                tally["a plan built on an old review with a newer one on the chart"] += 1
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
    if the_plans_grounded(emr, seeds, tally) and not dry_run:
        write(seed_path, seeds)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, args.dry_run)
        print(f"{cohort}: {sum(tally.values())} plans grounded")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()
