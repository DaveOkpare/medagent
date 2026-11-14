"""Let a note not deny the episode its own record recorded.

A note that says a patient has had no episode like this before is checkable against the chart it
sits in. Four do it where the chart holds the episode: PT000341's contact dermatitis at its own
first visit, PT000250's hypertensive emergency with acute kidney injury at the visit before it,
PT000396's chronic pancreatitis with acute exacerbation, and EV000463's anaphylaxis at its own
first visit.

The denial is removed rather than qualified. The corpus does both -- PT000268's pyelonephritis
keeps its denial and acknowledges the stone, "reports no prior episode of pyelonephritis, though
her first visit here was for a ureteric stone", while PT000242's acute pancreatitis simply lost
the clause -- and removing it states nothing the record does not hold, where a qualifier has to
name a visit and a date.

**Most of this class is not one.** A denial naming an illness, matched against earlier visits by
the words their diagnoses share, reports 20 passages, and 16 of them are the match and not the
note: "Uncomplicated Urinary Tract Infection" and "Viral Upper Respiratory Tract Infection" share
two words of five letters or more and are different illnesses, which took eight UTI visits on its
own. Two more refute on reading -- a hypertensive emergency whose only other emergency is a later
visit, a herbal poisoning whose chart holds no other poisoning -- and PT000386's "No prior history
of recurrent UTIs" is true of a record with exactly one earlier UTI.

**Three of the four the reviewer named are already settled.** PT000143's denial now ends "since
the pyelonephritis treated ten days ago", PT000242's lost its clause, and PT000268's acknowledges
the stone.

Usage:
    python src/sampling/let_a_note_not_deny_its_own_record.py
"""

from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

from data import corpus_files

from data.corpus_files import read

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
THE_PATIENTS_OWN_ACCOUNT = "subjective"


class AsADenialIsSettled(NamedTuple):
    """One denial of an episode the chart it sits in records, and the visit that records it."""

    mrn: str
    at: int
    said: str
    recorded_at: int


AS_A_DENIAL_IS_SETTLED: Dict[str, Tuple[AsADenialIsSettled, ...]] = {
    "train": (
        AsADenialIsSettled("PT000250", 27, " She denies prior similar episodes.", 26),
        AsADenialIsSettled("PT000341", 3, " No prior similar episodes are recalled.", 1),
        AsADenialIsSettled("PT000396", 11, " No prior similar episodes are recalled.", 4),
    ),
    "eval": (
        AsADenialIsSettled("EV000463", 2, " No prior episodes of anaphylaxis are known.", 1),
    ),
}


def the_visit_at(charts: Dict[str, Any], mrn: str, at: int) -> Optional[Dict[str, Any]]:
    """Return the visit a row addresses, by its own event index rather than its position."""
    return next((event for event in charts.get(mrn) or ()
                 if event["metadata"]["event_index"] == at), None)


def settled(event: Dict[str, Any], row: AsADenialIsSettled) -> int:
    """Remove the denial the record refutes, in place.

    Returns:
        How many denials were removed, which is nought once the account has settled.
    """
    body = (event.get("note") or {}).get("note") or {}
    said = body.get(THE_PATIENTS_OWN_ACCOUNT)
    if not isinstance(said, str) or row.said not in said:
        return 0
    body[THE_PATIENTS_OWN_ACCOUNT] = said.replace(row.said, "", 1)
    return 1


def _cohort(cohort: str) -> int:
    """Settle every denial one cohort's roster names.

    Raises:
        ValueError: If a measured visit, or the visit that records the episode, is gone.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    removed = 0
    for row in AS_A_DENIAL_IS_SETTLED[cohort]:
        event = the_visit_at(charts, row.mrn, row.at)
        if event is None or the_visit_at(charts, row.mrn, row.recorded_at) is None:
            msg = f"No visit {row.at} of {row.mrn}, or no visit {row.recorded_at} to refute it"
            raise ValueError(msg)
        removed += settled(event, row)
    if removed:
        corpus_files.write(path, charts)
    return removed


def main() -> Dict[str, int]:
    """Settle every denial the roster names.

    Returns:
        How many were removed in each cohort, empty where none were.
    """
    return {cohort: removed for cohort in CHART_FILES if (removed := _cohort(cohort))}


if __name__ == "__main__":
    print(main())
