"""Let an emergency dispatch not be prompted by a quiet moment.

A brief says what brought the patient to the assistant today, drawn by `prompted_today` from the
patient's own life. It is drawn from the patient and nothing else, so severity never reaches it:
across the 670 segments that end in an emergency dispatch, the ten motives of the shared pool
appear 18 to 48 times each, in the same even spread they have everywhere.

Eight of the ten survive an emergency. A relative who kept pushing, something they read that
frightened them, a bad night that finally decided it, running out of the tablets they were
managing on, somebody else in the household with the same thing, a home remedy that stopped
working, a colleague's comment, someone they know newly diagnosed -- each of those can precede a
genuine crisis, and several are how a crisis gets spoken about at all.

Two cannot, because they assert that nothing urgent is happening:

    nothing new -- they simply had airtime and a quiet moment            39 dispatches
    a form, a trip or an event coming up that they need to be well for   48 dispatches

Eighty-seven in all, 61 in the main cohort and 26 in the eval, one clause to a segment.

A segment that ends with an ambulance did not begin with nothing new. The clause is one item of a
semicolon-separated list inside the brief's persona sentence, so it is removed with its separator
and the sentence reads on through the items either side of it. Removing rather than substituting
is what the record supports: an emergency needs no account of why today, and choosing a different
motive would be writing one.

What this does not touch is a motive that merely sits oddly beside its condition. The reviewer's
other example -- "they have run out of the tablets they were managing on" on a caustic ingestion
and a necrotising fasciitis -- is a judgement about that condition rather than about urgency, and
reading it as a fault of the dispatch class would take in all 43 dispatches that carry the same
motive legitimately. A brand-new severe problem is the one kind that cannot have it, and
`let_a_fresh_severe_presentation_not_be_prompted_by_a_lapsed_refill` takes it off those.

Usage:
    python src/sampling/let_a_dispatch_be_prompted_by_something_urgent.py [--dry-run]
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

from data import corpus_files
from data.corpus_files import read

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SEED_FILES = {"train": "session_seeds.json", "eval": "session_seeds_eval.json"}
A_DISPATCH = "EMERGENCY_DISPATCH"
BETWEEN_THE_ITEMS = "; "
# The two motives that say nothing urgent is happening. Both are from the shared pool, so both
# are spelled exactly as `presentation_axes.WHAT_PROMPTED_TODAY` spells them.
WHAT_AN_EMERGENCY_DENIES = (
    "what brought them here today is nothing new -- they simply had airtime and a quiet moment",
    "what brought them here today is a form, a trip or an event coming up that they need to be "
    "well for",
    # Six more of the same kind, each measured before it was added. A religious fast and leave to
    # book or lose are the event to be well for, under other names. A quiet hour at the stall is
    # the quiet moment. The other three are a decision taken for later -- tomorrow's lift, the
    # next outreach weeks away, what to leave off the next refill -- and none of them is why an
    # ambulance is being called now.
    "what brought them here today is a fast coming up that they are not sure their condition "
    "allows",
    "what brought them here today is leave they have to book or lose",
    "what brought them here today is that they had a quiet hour at the stall for the first time "
    "in a week",
    "what brought them here today is that somebody with transport is travelling that way tomorrow "
    "and they have to decide now",
    "what brought them here today is that the next outreach visit to their area is weeks away",
    "what brought them here today is that the last refill cost more than they expected and they "
    "want to know what is essential",
)
# What the census found, so a sweep cannot quietly widen past the motives it was measured on.
# The first two were sixty-one and twenty-six; the six added since are seventy-four and forty-four.
WHAT_THE_CENSUS_FOUND = {"train": 135, "eval": 70}
# The motives left standing on a dispatch, which a crisis does not deny: a bad night that finally
# decided it, running out of the tablets they were managing on -- which is how a ketoacidosis and a
# hypertensive crisis begin -- somebody else in the household with the same thing, a home remedy
# that has stopped working, a relative who kept pushing, and the transport fare itself.
MOTIVES_A_CRISIS_ALLOWS = {"train": 348, "eval": 116}


def the_clause_removed(details: str, clause: str) -> str:
    """One semicolon-separated item taken out of a brief, with its separator.

    The item may sit anywhere in its list, so the separator before it goes where there is one and
    the separator after it otherwise, which leaves the sentence reading either way.

    Args:
        details: The brief.
        clause: The item to remove.

    Returns:
        The brief without it, or unchanged where it holds no such item.
    """
    for spelling in (BETWEEN_THE_ITEMS + clause, clause + BETWEEN_THE_ITEMS, clause):
        if spelling in details:
            return details.replace(spelling, "", 1)
    return details


def what_an_emergency_denies_in(details: str) -> Tuple[str, ...]:
    """Which urgency-denying motives one brief carries."""
    return tuple(clause for clause in WHAT_AN_EMERGENCY_DENIES if clause in details)


def _settle(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Take the urgency-denying motives out of one cohort's dispatches.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        How many clauses went, empty where none did.

    Raises:
        ValueError: If more clauses qualify than the census measured.
    """
    path = DATA_DIR / SEED_FILES[cohort]
    seeds = read(path)
    moved = 0
    for mrn, record in seeds.items():
        for sitting in record.get("sessions") or []:
            for segment in sitting.get("segments") or []:
                if segment.get("expected_outcome") != A_DISPATCH:
                    continue
                details = segment.get("details") or ""
                for clause in what_an_emergency_denies_in(details):
                    details = the_clause_removed(details, clause)
                    moved += 1
                segment["details"] = details
    allowed = WHAT_THE_CENSUS_FOUND[cohort]
    if moved > allowed:
        msg = (f"{cohort}: {moved} clauses is more than the {allowed} measured, so what counts as "
               f"a motive an emergency denies has changed and the pass stops")
        raise ValueError(msg)
    if moved and not dry_run:
        corpus_files.write(path, seeds)
    return {"a motive an emergency denies": moved} if moved else {}


def main() -> None:
    """Take the urgency-denying motives out of every dispatch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _settle(cohort, arguments.dry_run) for cohort in SEED_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
