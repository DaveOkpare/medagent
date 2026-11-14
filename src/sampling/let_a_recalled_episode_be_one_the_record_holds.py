"""Let a note's recalled episode be one the record it sits in actually holds.

A chart is a window, not a life, so care from before its first visit is not checkable against
it and is left alone -- 14 of the 19 recalled courses the detector reports are a "short course
of antibiotics" for an illness the record never had to carry. What is checkable is a recollection
that lands inside the window: the record says what that patient was treated for then.

Four do not survive it, and PT000328's does: its "six-month course of pulmonary tuberculosis
treatment five weeks ago" lands exactly on the visit coded "Pulmonary tuberculosis, treatment
completed".

PT000060 recalls "two 7-day courses of ceftriaxone for complicated enteric fever eight months
and six months ago". Those months hold a leg ulcer and a post-polio review, and the record's
only enteric fever before this one is the typhoid the same sentence already cites correctly.
The two courses go, and the relapse keeps the episode that grounds it.

EV000197 recalls a complicated enteric fever treated with ceftriaxone "about four months ago",
where the record holds an acute gastroenteritis at three months and a Buruli ulcer at eight.
Its only prior enteric fever is the typhoid of three years ago, which the same sentence cites.

PT000389 recalls "a 7-day course of nitrofurantoin for a urinary tract infection two weeks ago"
at a visit whose two preceding weeks hold nothing. Its cystitis is four months back and was
treated with a 7-day course of cefixime, so the recollection is re-pointed rather than dropped.
That note also opened with its own offset as a label, which `let_the_current_visit_be_dated_today`
owns.

PT000321 recalls its azithromycin course at "approximately ten months ago" from a visit three
months out, where the enteric fever it treated is at ten months absolute -- seven months before.
The interval is counted from today rather than from the visit that states it.

Usage:
    python src/sampling/let_a_recalled_episode_be_one_the_record_holds.py
"""

import json
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

from data import corpus_files

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
THE_PATIENT_S_OWN_ACCOUNT = "subjective"
A_NON_BREAKING_HYPHEN = "\u2011"


class AsAnEpisodeIsRecalled(NamedTuple):
    """One recollection, with the phrasing the record it sits in settles."""

    mrn: str
    at: int
    said: str
    read_as: str


AS_AN_EPISODE_IS_RECALLED: Dict[str, Tuple[AsAnEpisodeIsRecalled, ...]] = {
    "train": (
        # The typhoid of twelve months ago is real and is cited in the same breath; the two
        # ceftriaxone courses are not, and "those regimens" falls to the one that is left.
        AsAnEpisodeIsRecalled(
            "PT000060", 18,
            f"a 10{A_NON_BREAKING_HYPHEN}day course of ciprofloxacin for typhoid fever twelve"
            f" months ago and two 7{A_NON_BREAKING_HYPHEN}day courses of ceftriaxone for"
            " complicated enteric fever eight months and six months ago, respectively."
            " Despite completing those regimens,",
            f"a 10{A_NON_BREAKING_HYPHEN}day course of ciprofloxacin for typhoid fever twelve"
            " months ago. Despite completing that regimen,"),
        # Re-pointed to the cystitis the record does hold, four months back, with the drug and
        # the duration its own order carries: cefixime 200 mg once daily for 7 days.
        AsAnEpisodeIsRecalled(
            "PT000389", 21,
            f"She completed a 7{A_NON_BREAKING_HYPHEN}day course of nitrofurantoin for a"
            " urinary tract infection two weeks ago with full resolution.",
            f"She completed a 7{A_NON_BREAKING_HYPHEN}day course of cefixime for a urinary"
            " tract infection four months ago with full resolution."),
        AsAnEpisodeIsRecalled("PT000321", 26,
                              "enteric fever approximately ten months ago",
                              "enteric fever approximately seven months ago"),
    ),
    "eval": (
        AsAnEpisodeIsRecalled(
            "EV000197", 7,
            "He notes that the current illness began after completing a full course of"
            " ceftriaxone for a complicated enteric fever about four months ago, and he"
            " completed an earlier outpatient course of ceftriaxone for typhoid fever three"
            " years ago. He denies any missed doses of the prior treatments",
            "He notes that he completed an outpatient course of ceftriaxone for typhoid fever"
            " three years ago and had been well since. He denies any missed doses of that"
            " treatment"),
    ),
}


def the_visit_at(charts: Dict[str, Any], mrn: str, at: int) -> Optional[Dict[str, Any]]:
    """Return the visit a row addresses, by its own event index rather than its position."""
    return next((event for event in charts.get(mrn) or ()
                 if event["metadata"]["event_index"] == at), None)


def recalled(event: Dict[str, Any], row: AsAnEpisodeIsRecalled) -> int:
    """Rewrite the patient's own account as the record settles it, in place.

    Returns:
        How many times the phrasing was replaced, which is nought once it has settled.
    """
    body = (event.get("note") or {}).get("note") or {}
    said = body.get(THE_PATIENT_S_OWN_ACCOUNT)
    if not isinstance(said, str) or row.said not in said:
        return 0
    body[THE_PATIENT_S_OWN_ACCOUNT] = said.replace(row.said, row.read_as)
    return said.count(row.said)


def _cohort(cohort: str) -> int:
    """Settle one cohort's recollections against the records that hold them.

    Raises:
        ValueError: If a measured visit is no longer in the chart.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    charts = json.loads(path.read_text(encoding="utf-8"))
    settled = 0
    for row in AS_AN_EPISODE_IS_RECALLED[cohort]:
        event = the_visit_at(charts, row.mrn, row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        settled += recalled(event, row)
    if settled:
        corpus_files.write(path, charts)
    return settled


def main() -> Dict[str, int]:
    """Settle every recollection the roster names.

    Returns:
        How many were settled in each cohort, empty where none were.
    """
    return {cohort: settled for cohort in CHART_FILES if (settled := _cohort(cohort))}


if __name__ == "__main__":
    print(main())
