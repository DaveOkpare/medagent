"""Let the companion a note names be one the record allows the patient to have.

Six sentences in four records put a spouse beside a patient the profile says never married, and
the sixth was found by writing the invariant: EV000200's plan counsels a spouse two fields away
from the subjective that said one called the ambulance.
The profile is not alone in saying so: each record's household structure says who is actually
there, and PT000999's consultation type is "Adult child querying for an elderly parent" in so
many words. So the prose is what moves.

What it moves to is the corpus's own word for a companion. Of the people its notes say a patient
was accompanied by, "adult child" is the commonest at 123, ahead of adult son at 38 and daughter
at 22, and it is what EV000014's "Lives with adult children who help provide care" and
PT000999's own proxy already describe. PT000771 lives with family in a shared household and
answers to a family elder, so her sentence counsels the family. EV000200 is eighteen and lives
alone, supported remotely, so the person who called the ambulance is a neighbour -- the spelling
the corpus writes 99 times against 17 of the American one.

No brief quotes any of the six, so each has the one home.

Usage:
    python src/sampling/let_a_companion_be_one_the_record_allows.py
"""

from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

from data import corpus_files

from data.corpus_files import read

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}


class AsACompanionIsNamed(NamedTuple):
    """One sentence naming a spouse the record does not allow, and who is there instead."""

    mrn: str
    at: int
    field: str
    said: str
    read_as: str


AS_A_COMPANION_IS_NAMED: Dict[str, Tuple[AsACompanionIsNamed, ...]] = {
    "train": (
        AsACompanionIsNamed("PT000771", 1, "plan",
                            "the patient and her husband", "the patient and her family"),
        AsACompanionIsNamed("PT000999", 1, "plan",
                            "the patient and his wife", "the patient and his adult child"),
    ),
    "eval": (
        AsACompanionIsNamed("EV000014", 1, "subjective",
                            "His spouse is present", "His adult child is present"),
        AsACompanionIsNamed("EV000014", 2, "subjective",
                            "Spouse present for support", "Adult child present for support"),
        AsACompanionIsNamed("EV000014", 2, "plan",
                            "patient and spouse", "patient and adult child"),
        AsACompanionIsNamed("EV000014", 5, "plan",
                            "patient and spouse", "patient and adult child"),
        AsACompanionIsNamed("EV000014", 10, "subjective",
                            "His spouse notes", "His adult child notes"),
        AsACompanionIsNamed("EV000200", 5, "subjective",
                            "after his spouse called for transport",
                            "after a neighbour called for transport"),
        AsACompanionIsNamed("EV000200", 5, "plan",
                            "Counsel patient and spouse",
                            "Counsel patient and a trusted relative"),
    ),
}


def the_visit_at(charts: Dict[str, Any], mrn: str, at: int) -> Optional[Dict[str, Any]]:
    """Return the visit a row addresses, by its own event index rather than its position."""
    return next((event for event in charts.get(mrn) or ()
                 if event["metadata"]["event_index"] == at), None)


def named_as_the_record_allows(event: Dict[str, Any], row: AsACompanionIsNamed) -> int:
    """Name the companion the record allows, in place.

    Returns:
        How many namings moved, which is nought once the sentence has settled.
    """
    body = (event.get("note") or {}).get("note") or {}
    said = body.get(row.field)
    if not isinstance(said, str) or row.said not in said:
        return 0
    body[row.field] = said.replace(row.said, row.read_as)
    return said.count(row.said)


def _cohort(cohort: str) -> int:
    """Settle every companion one cohort's roster names.

    Raises:
        ValueError: If a measured visit is no longer in the chart.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    named = 0
    for row in AS_A_COMPANION_IS_NAMED[cohort]:
        event = the_visit_at(charts, row.mrn, row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        named += named_as_the_record_allows(event, row)
    if named:
        corpus_files.write(path, charts)
    return named


def main() -> Dict[str, int]:
    """Settle every companion the roster names.

    Returns:
        How many namings moved in each cohort, empty where none did.
    """
    return {cohort: named for cohort in CHART_FILES if (named := _cohort(cohort))}


if __name__ == "__main__":
    print(main())
