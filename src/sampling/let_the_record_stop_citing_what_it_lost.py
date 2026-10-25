"""
Stops a note pointing at an admission the record does not hold.

A note that opens by setting the scene says what came before it: "5 weeks ago Claudine was in
intensive care with severe malaria, and that admission is the background to this consultation."
Two hundred and fifty-six notes say something of that shape. Twenty pointed at nothing at all --
the dispersals took the admission, and the sentence referring to it stayed behind -- and those are
gone.

Sixty more are the same fault wearing a disguise: they name an illness no earlier admission on the
record records, while some admission does sit where the sentence points, which is usually the visit
writing it. A man whose record holds an influenza, a polytrauma and a cirrhosis is read against the
intensive care stay he had four weeks ago for a myocardial infarction; a woman with a kidney failure
and a heart failure against an avian influenza. Whether an admission happened is not the question --
whether this one did is -- so the illness the sentence names has to be an illness an earlier
admission recorded, by the viewer's own reading of what the same illness is.

Three name an illness the record does hold, at an admission four weeks back when the real one is
six months, eleven months or two years back. There the look-back is true and only the interval is
wrong, so the interval is written again from the visit it names.

The sentence is the whole of the claim and it is self-contained, so where nothing answers it, it
goes. What it was doing -- telling a reader that something came before -- the visits that are still
there do by being there.

Usage:
    python src/sampling/let_the_record_stop_citing_what_it_lost.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago
import semantic_checks as checks

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "emr.json", "eval": "emr_eval.json"}

# A sentence that sets the scene by pointing back at an admission, taken whole so that removing it
# leaves no half-sentence behind. Twenty of them say the admission was spent in theatre, which the
# pattern read as no citation at all until it was asked to.
AN_ADMISSION_IS_CITED = re.compile(
    r"\s*\b(\d+)\s*(day|week|month|year)s?\s+ago\b[^.]{0,40}?\b(?:was|were)\b[^.]{0,30}?"
    r"(?:in intensive care|admitted to|brought in as an emergency|in hospital|in theatre)"
    r"[^.]{0,200}?\.", re.I)
DAYS_IN = {"day": 1.0, "week": 7.0, "month": 30.44, "year": 365.25}
# Where the record keeps an admission, so that a citation can be checked against one.
AN_ADMISSION_HAPPENED_AT = re.compile(r"ICU|Inpatient|Emergency|Surgical", re.I)
# How far a cited admission may sit from a real one and still be that one. The citation rounds --
# "5 weeks ago" for 32 days -- and the visit dates are themselves written in months.
A_CITATION_POINTS_WITHIN_DAYS = 30.0
# The illness the sentence says that admission was for, which is what decides whether the record
# holds the admission it means rather than merely an admission.
AN_ILLNESS_IS_NAMED = re.compile(r"\bwith\s+(?P<illness>[^,.;]{2,70})", re.I)
# A visit cannot be its own background, so a cited admission has to be a day or more earlier.
AN_ADMISSION_IS_EARLIER_BY_DAYS = 1.0
# The interval the sentence opens on, taken with its own plural so that rewriting it leaves no
# "22 monthss ago" behind.
AN_INTERVAL_IS_WRITTEN = re.compile(r"\b\d+\s*(?:day|week|month|year)s?\b", re.I)
# How a corrected interval is written, in the units the notes use.
THE_UNIT_EACH_INTERVAL_TAKES = ((14.0, "day", 1.0), (70.0, "week", 7.0),
                                (730.0, "month", 30.44), (None, "year", 365.25))


class Admission(NamedTuple):
    """One admission on a record: when it was, and every illness it records."""

    days: float
    illnesses: Tuple[str, ...]


def _days_ago(encounter: Dict[str, Any]) -> Optional[float]:
    """When a visit happened, in days before today."""
    return parse_date_offset_days_ago(str((encounter.get("metadata") or {}).get("date_offset") or ""))


def _notes_of(encounter: Dict[str, Any]) -> Dict[str, Any]:
    """The written note's sections, which is where the scene is set."""
    return (encounter.get("note") or {}).get("note") or {}


def the_admissions_in(encounters: List[Dict[str, Any]]) -> List[Admission]:
    """Every admission in a record: when it happened, and what it was for.

    Args:
        encounters: The patient's visits.

    Returns:
        One `Admission` per admission, in the order the visits are held.
    """
    held = []
    for encounter in encounters:
        metadata = encounter.get("metadata") or {}
        days = _days_ago(encounter)
        if days is None or not AN_ADMISSION_HAPPENED_AT.search(str(metadata.get("setting") or "")):
            continue
        illnesses = [str(diagnosis.get("name") or "")
                     for diagnosis in metadata.get("diagnoses") or ()]
        illnesses.append(str(metadata.get("linked_condition") or ""))
        held.append(Admission(days, tuple(one for one in illnesses if one)))
    return held


def the_illness_cited(cited: "re.Match[str]") -> str:
    """The illness a scene-setting sentence says the admission was for."""
    named = AN_ILLNESS_IS_NAMED.search(cited.group(0))
    return named.group("illness").strip() if named else ""


def the_admission_cited(cited: "re.Match[str]", asked_on: float,
                        admissions: List[Admission]) -> Optional[Admission]:
    """The admission a sentence points back at, where the record holds it.

    An admission answers the sentence only if it is earlier than the visit citing it and recorded
    the illness the sentence names. Of those that do, the one nearest to where the sentence points
    is the one it means.

    Args:
        cited: The sentence, read for how far back it points and for the illness it names.
        asked_on: How many days ago the visit making the citation happened.
        admissions: Every admission the record holds.

    Returns:
        The admission, or `None` where the record holds none that answers.
    """
    illness = the_illness_cited(cited)
    if not illness:
        return None
    back = asked_on + float(cited.group(1)) * DAYS_IN[cited.group(2).lower()]
    answering = [one for one in admissions
                 if one.days > asked_on + AN_ADMISSION_IS_EARLIER_BY_DAYS
                 and any(checks.same_condition(illness, named) for named in one.illnesses)]
    if not answering:
        return None
    return min(answering, key=lambda one: abs(one.days - back))


def the_interval_written(days: float) -> Tuple[str, str]:
    """How many, and of what, a gap of this many days is written as.

    Args:
        days: The gap, in days.

    Returns:
        The figure and its unit, singular, as the sentence spells them.
    """
    for below, unit, each in THE_UNIT_EACH_INTERVAL_TAKES:
        if below is None or days < below:
            return str(max(1, round(days / each))), unit
    return str(max(1, round(days / 365.25))), "year"


def _the_interval_restated(cited: "re.Match[str]", gap: float) -> str:
    """One sentence with the interval it opens on written from the admission it names."""
    how_many, unit = the_interval_written(gap)
    spelled = f"{how_many} {unit}" + ("s" if how_many != "1" else "")
    return AN_INTERVAL_IS_WRITTEN.sub(spelled, cited.group(0), count=1)


def citations_settled(encounters: List[Dict[str, Any]]) -> Counter:
    """Hold every scene-setting sentence to the admission it names, in place.

    Args:
        encounters: The patient's visits, corrected in place.

    Returns:
        What was corrected, by reason.
    """
    admissions = the_admissions_in(encounters)
    counted: Counter = Counter()
    for encounter in encounters:
        asked_on = _days_ago(encounter)
        if asked_on is None:
            continue

        def settle(found: "re.Match[str]") -> str:
            """One citation, dropped or re-dated against the admission it names."""
            cited = the_admission_cited(found, asked_on, admissions)
            if cited is None:
                counted["a citation of an admission the record does not hold"] += 1
                return ""
            back = asked_on + float(found.group(1)) * DAYS_IN[found.group(2).lower()]
            if abs(cited.days - back) <= A_CITATION_POINTS_WITHIN_DAYS:
                return found.group(0)
            counted["an interval written from the admission it names"] += 1
            return _the_interval_restated(found, cited.days - asked_on)

        for section, written in _notes_of(encounter).items():
            if not isinstance(written, str):
                continue
            settled = AN_ADMISSION_IS_CITED.sub(settle, written)
            if settled != written:
                _notes_of(encounter)[section] = settled.lstrip()
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Hold one cohort's citations to the admissions they name."""
    emr_file = COHORT_FILES[cohort]
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counted: Counter = Counter()
    for encounters in emr.values():
        settled = citations_settled(encounters)
        if settled:
            counted["patients"] += 1
        counted.update(settled)
    if counted and not dry_run:
        write(DATA_DIR / emr_file, emr)
    return dict(counted.most_common())


def main() -> None:
    """Let every record stop pointing at an admission it no longer holds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
