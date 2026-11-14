"""Report in every past-session recap an outcome that session actually reached.

A recap of a past session names one outcome, and a session's segments each name their own. Ten
thousand four hundred and six of the ten thousand four hundred and eighty-one recaps name the most
severe outcome their own segments reached, which is what a recap is for: a later conversation is
told how far the last one went. Seventy-one name an outcome no segment of that session reached at
all.

Thirty-two say EMERGENCY_DISPATCH of a session whose segments go no further than an urgent
physician referral. Those are the demotions showing through. Where the chart held no admission to
corroborate an ambulance, earlier passes read the escalation back as the urgent referral the
record shows it was, and followed it through the severity, the triage category, the escalation
key, the tool lists and the brief's own sentences -- `let_the_dispatch_stand_beside_the_admission_it_sent`
describes that work on the segment. The recap of the session is one place further on than any of
them reached, and it still reads as a dispatch. Thirty-nine more say EMR_DETAIL_CLARIFIED of a
session that referred the patient to a clinic, which reports an outcome two rungs below anything
its segments offer.

The rung the corpus itself puts these outcomes on is read off its own recaps rather than assumed.
Of the four thousand six hundred and thirty-one recaps whose session offered more than one
outcome, an emergency dispatch is chosen five hundred and seventy-eight times and passed over
never; an urgent referral is chosen fifteen hundred and sixty-eight times against a hundred and
nine; a clinic referral eighteen hundred and seventy-six against seven hundred and seventy-five;
and an administrative task is never chosen at all. Information provided and self-care advice are
one rung, not two: each is passed over ten times for every time it is taken, and neither is
preferred to the other.

Four recaps are left alone. Each names an outcome its session really did reach, one rung below the
session's most severe -- a recap may summarise a clinic referral as the EMR detail it clarified on
the way -- and an understatement of something that happened is not the same as reporting something
that did not.

One outcome is not understated, and the corpus's own count says so: of the six hundred and seventy
sessions whose segments reach an emergency dispatch, the recap of every single one reports it. So a recap below a session that reached a dispatch is not the tolerated understatement it
looks like but a recap of the wrong session, and three of them appeared once
`let_a_live_presentation_end_where_its_fields_send_it` read the presentations whose own fields
asked for an ambulance -- an acute myocardial infarction, a choking and an altered mental status
triage, each named in the topics of the recap that then reported an urgent referral.

Usage:
    python src/sampling/let_a_recap_report_the_outcome_its_session_reached.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from sampling.let_a_recap_name_the_topics_its_session_discussed import (
    COHORT_SEEDS, THE_RECAPS, the_recap_of)

DATA_DIR = ROOT / "data"
# How far a session went, in the order this corpus's own recaps choose between them. Information
# provided and self-care advice share a rung: neither is ever preferred to the other.
THE_RUNGS_A_SESSION_REACHES: Tuple[Tuple[str, ...], ...] = (
    ("ADMIN_TASK_COMPLETED",),
    ("INFORMATION_PROVIDED_NO_ACTION", "SELF_CARE_ADVICE"),
    ("EMR_DETAIL_CLARIFIED",),
    ("CARE_PLAN_ESTABLISHED",),
    ("ROUTINE_CLINIC_REFERRAL",),
    ("URGENT_PHYSICIAN_REFERRAL",),
    ("EMERGENCY_DISPATCH",),
)
# The one outcome the corpus's own recaps never summarise as anything lower: offered by 670
# sessions and reported by all 670 of their recaps. A recap below it is reporting a different session, not understating this
# one.
NEVER_PASSED_OVER = ("EMERGENCY_DISPATCH",)
THE_RUNG_OF = {outcome: height
               for height, rung in enumerate(THE_RUNGS_A_SESSION_REACHES)
               for outcome in rung}


def the_outcomes_reached(session: Dict[str, Any]) -> List[str]:
    """Every outcome one session's segments reach, in the order they are reached."""
    return [str(segment.get("expected_outcome") or "")
            for segment in session.get("segments") or []
            if segment.get("expected_outcome")]


def the_furthest_reached(session: Dict[str, Any]) -> Optional[str]:
    """The most severe outcome one session's segments reach, where this corpus ranks them all.

    Args:
        session: One session of a record's seeds.

    Returns:
        The outcome, or `None` where the session reaches none or one off the rungs.
    """
    reached = the_outcomes_reached(session)
    if not reached or any(outcome not in THE_RUNG_OF for outcome in reached):
        return None
    return max(reached, key=lambda outcome: THE_RUNG_OF[outcome])


def reported(recap: Dict[str, Any], session: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """Report a session's furthest outcome in its recap, in place, where it reports another.

    An outcome the session really did reach is left alone, even below its most severe: a recap may
    summarise a referral by the detail it cleared up on the way. What moves is a recap naming an
    outcome no segment reached, and a recap below a session that reached the one outcome this
    corpus never passes over.

    Args:
        recap: The recap, rewritten in place.
        session: The session it is about.

    Returns:
        What it said and what it now says, or `None` when it already reports one.
    """
    furthest = the_furthest_reached(session)
    reported_as = str(recap.get("outcome") or "")
    if furthest is None or not reported_as or reported_as not in THE_RUNG_OF:
        return None
    if reported_as in the_outcomes_reached(session) and furthest not in NEVER_PASSED_OVER:
        return None
    if THE_RUNG_OF[reported_as] == THE_RUNG_OF[furthest]:
        return None
    recap["outcome"] = furthest
    return reported_as, furthest


def _cohort(cohort: str, recaps: Dict[str, Any]) -> Dict[str, int]:
    """Report one cohort's outcomes, counting what each recap had said instead."""
    seeds = read(DATA_DIR / COHORT_SEEDS[cohort])
    counts: Dict[str, int] = {}
    for mrn, record in seeds.items():
        for session in record.get("sessions") or []:
            recap = the_recap_of(recaps.get(mrn), session.get("session_id"))
            if recap is None:
                continue
            moved = reported(recap, session)
            if moved:
                what = f"a recap still reporting {moved[0]}"
                counts[what] = counts.get(what, 0) + 1
    return counts


def main() -> None:
    """Report in every past-session recap an outcome that session actually reached."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    path = DATA_DIR / THE_RECAPS
    recaps = read(path)
    counted = {cohort: _cohort(cohort, recaps) for cohort in COHORT_SEEDS}
    if not arguments.dry_run:
        write(path, recaps)
    print(json.dumps(counted, indent=1))


if __name__ == "__main__":
    main()
