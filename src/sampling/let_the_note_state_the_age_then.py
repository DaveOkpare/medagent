"""
Makes a note give the age the patient was on the day it was written.

A note written eighteen months ago opens "The mother brings Sizwe, a 1.58-year-old boy". That is the
age the patient is now, carried into a note from a visit at which he was five weeks old, and nothing
else in the note fits it: the weight is a newborn's and the feeding history is a newborn's. Twenty-nine
passages across twenty-one records do this, and all but a handful are infants and toddlers, where a
year of error is the difference between a baby and a child.

An age in prose is not always the patient's. A note may give a relative's -- "her 3-month-old infant",
"his 91-year-old mother" -- or a threshold rather than an age -- "honey for cough (if >1 year old)" --
and a dermatology review eight years old is not a person at all. Those are left as they stand; only
the patient's own age is rewritten, and only when it is out by more than a fifth.

Usage:
    python src/sampling/let_the_note_state_the_age_then.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

# Every hyphen the corpus writes an age with, including the non-breaking one its typography uses.
A_HYPHEN_CHARS = r"[\s‐‑‒–—-]"
A_HYPHEN = A_HYPHEN_CHARS + "*"
AN_AGE_IN_PROSE = re.compile(
    rf"\b(\d{{1,3}}(?:\.\d{{1,2}})?){A_HYPHEN}(year|month|week|day)s?{A_HYPHEN}"
    rf"(?:(\d{{1,2}}){A_HYPHEN}(month|week|day)s?{A_HYPHEN})?old\b", re.I)
A_YEAR_HOLDS = {"year": 1.0, "month": 1 / 12.0, "week": 7 / 365.25, "day": 1 / 365.25}
# How a note abbreviates an age, which is always in years: "19 y/o", "70 y.o.", "43 yrs old",
# "35 years of age". The pattern above wants the word "old" after the unit, so an age written this
# way escaped it entirely, and a patient put at nineteen when she was fourteen went uncorrected
# through every run of this pass.
AN_AGE_ABBREVIATED = re.compile(
    r"\b(\d{1,3}(?:\.\d)?)(\s*)(y/o\b|y\.o\.|yo\b|yrs?\.?\s+old\b|years?\s+of\s+age\b)", re.I)
# An abbreviation says nothing but years, so a patient who turns out to be younger than this is
# written out in the long form instead of being squeezed into "0 y/o".
AN_ABBREVIATION_NEEDS_YEARS = 1.0

# An age that belongs to somebody the patient brought with them, or to nobody.
SOMEBODY_ELSES = re.compile(r"\b(?:her|his|their|my|our|patient'?s)\s+(?:\w+\s+)?$", re.I)
A_RELATIVE_FOLLOWS = re.compile(r"^[\s,]*(?:\w+\s+)?(?:mother|father|son|daughter|brother|sister|"
                                r"sibling|grand(?:mother|father|child|son|daughter)|wife|husband|"
                                r"aunt|uncle|niece|nephew|cousin|twin|neighbou?r|co-?wife)\b", re.I)
NOT_A_PERSON_FOLLOWS = re.compile(r"^[\s,]*(?:review|scar|wound|lesion|history|injury|record|note|"
                                  r"visit|appointment|referral|result|report|admission)\b", re.I)
A_THRESHOLD_PRECEDES = re.compile(r"(?:>|<|≥|≤|if|over|under|above|below|older than|"
                                  r"younger than|at least|more than|less than|reaches|reach|"
                                  r"turns|turn|until|from|after|before|by|once)\s*$", re.I)
AN_ARTICLE_PRECEDES = re.compile(r"\b(a|an)(\s+)$", re.I)
# How far back and forward a phrase is read for whose age it is.
THE_WORDS_AROUND_IT = 24

# A stated age this far from the truth is a slip rather than the rounding a coarse date leaves behind.
# The figure is the viewer's own tolerance: a share of the age instead let a note call an
# eighty-year-old sixty-five, and the verifier reads that as the mismatch it is.
# A year and a half was the viewer's own figure and too loose to be worth correcting towards: it
# left eighteen notes putting a patient a year or more from the age they were, because a year and
# a quarter is inside it. A year is the most a note can be out and still be rounding.
AGREES_WITHIN_YEARS = 1.0
# Under these ages a year and a half of slack hides a newborn written up as a toddler, so the slack
# tightens: a quarter for a toddler, because a clinic calls a twenty-two-month-old a two-year-old and
# means it, and a fortnight for a baby, because five days old and five weeks old are not the same
# patient.
A_SMALL_CHILD_IS_UNDER = 3.0
A_QUARTER_IN_YEARS = 0.25
A_BABY_IS_UNDER = 1.0
A_FORTNIGHT_IN_YEARS = 14 / 365.25
MONTHS_IN_A_YEAR = 12
# Where a record stops counting an age in days, in weeks and in months.
A_NEWBORN_IS_COUNTED_IN_WEEKS_FROM_DAYS = 28
A_BABY_IS_COUNTED_IN_MONTHS_FROM_DAYS = 91
A_CHILD_IS_COUNTED_IN_YEARS_FROM = 2.0
# Numbers an English article reads as beginning with a vowel.
TAKES_AN = ("8", "11", "18")


def the_age_at(age_now: float, days_ago: float) -> float:
    """How old the patient was that many days before today."""
    return age_now - days_ago / 365.25


def as_the_record_writes_it(years: float, hyphen: str) -> str:
    """One age in the unit a clinician would use for it, written as the note around it writes one.

    A record counts a newborn in days, a baby in weeks, an infant in months and anyone older in
    years, and it hyphenates the compound -- "a 7-week-old boy" -- or not -- "is now 7 weeks old" --
    whichever the passage already did. An unhyphenated unit takes its plural.

    Args:
        years: The age in years.
        hyphen: The separator the passage being rewritten uses.

    Returns:
        The age phrase, without its article.
    """
    figure, unit = _the_figure_and_unit_for(years)
    plural = "s" if figure != 1 and not hyphen.strip() else ""
    return f"{figure}{hyphen}{unit}{plural}{hyphen}old"


def _the_figure_and_unit_for(years: float) -> Tuple[int, str]:
    """The number and the unit a clinician would give this age in."""
    if years >= A_CHILD_IS_COUNTED_IN_YEARS_FROM:
        return round(years), "year"
    months = round(years * MONTHS_IN_A_YEAR)
    if months and months % MONTHS_IN_A_YEAR == 0:
        return months // MONTHS_IN_A_YEAR, "year"
    days = round(years * 365.25)
    if days >= A_BABY_IS_COUNTED_IN_MONTHS_FROM_DAYS:
        return months, "month"
    if days >= A_NEWBORN_IS_COUNTED_IN_WEEKS_FROM_DAYS:
        return round(days / 7), "week"
    return max(1, days), "day"


def _article_for(phrase: str) -> str:
    """The article English puts before a number: an eight-year-old, a nine-year-old."""
    number = re.match(r"\d+", phrase)
    figure = number.group(0) if number else ""
    return "an" if figure in TAKES_AN or (len(figure) == 2 and figure.startswith("8")) else "a"


def _hyphen_of(phrase: str) -> str:
    """The separator a phrase already uses, so a rewrite keeps the note's own typography."""
    found = re.search(rf"\d({A_HYPHEN_CHARS}+)\w", phrase)
    return found.group(1) if found else "-"


def _the_age_stated(found: re.Match) -> float:
    """The age a matched phrase states, in years, compound forms included."""
    years = float(found.group(1)) * A_YEAR_HOLDS[found.group(2).lower()]
    if found.group(3):
        years += float(found.group(3)) * A_YEAR_HOLDS[found.group(4).lower()]
    return years


def _is_the_patients_own(section: str, found: re.Match) -> bool:
    """Whether a matched age describes the patient rather than a relative or a threshold."""
    before = section[max(0, found.start() - THE_WORDS_AROUND_IT):found.start()]
    after = section[found.end():found.end() + THE_WORDS_AROUND_IT]
    return not (A_THRESHOLD_PRECEDES.search(before.rstrip())
                or SOMEBODY_ELSES.search(before)
                or A_RELATIVE_FOLLOWS.search(after)
                or NOT_A_PERSON_FOLLOWS.search(after))


def _is_out(stated: float, then: float) -> bool:
    """Whether a stated age is too far from the age the patient was to be rounding."""
    if then < A_BABY_IS_UNDER:
        allowed = A_FORTNIGHT_IN_YEARS
    elif then < A_SMALL_CHILD_IS_UNDER:
        allowed = A_QUARTER_IN_YEARS
    else:
        allowed = AGREES_WITHIN_YEARS
    return abs(stated - then) > allowed


def restated(section: str, then: float) -> str:
    """One note section with the patient's own age put at the age they then were.

    Args:
        section: The written passage.
        then: The age the patient was on the day of the visit.

    Returns:
        The passage, with any age of the patient's that was wrong corrected.
    """
    def _settled(found: re.Match) -> str:
        if not _is_the_patients_own(section, found) or not _is_out(_the_age_stated(found), then):
            return found.group(0)
        return as_the_record_writes_it(then, _hyphen_of(found.group(0)))

    def _settled_abbreviation(found: re.Match) -> str:
        stated = float(found.group(1))
        if not _is_the_patients_own(section, found) or not _is_out(stated, then):
            return found.group(0)
        if then < AN_ABBREVIATION_NEEDS_YEARS:
            return as_the_record_writes_it(then, " ")
        return f"{round(then)}{found.group(2)}{found.group(3)}"

    rewritten = AN_AGE_IN_PROSE.sub(_settled, section)
    rewritten = AN_AGE_ABBREVIATED.sub(_settled_abbreviation, rewritten)
    return _articles_agreeing(rewritten)


def _articles_agreeing(section: str) -> str:
    """Every article before an age put back into agreement with the number that follows it."""
    def _settled(found: re.Match) -> str:
        wanted = _article_for(found.group(3))
        article = wanted.capitalize() if found.group(1)[0].isupper() else wanted
        return f"{article}{found.group(2)}{found.group(3)}"

    return re.sub(rf"\b(a|an)(\s+)(\d{{1,3}}(?:\.\d{{1,2}})?{A_HYPHEN}"
                  rf"(?:year|month|week|day)s?{A_HYPHEN}old\b)", _settled, section, flags=re.I)


def _notes_of(encounter: Dict[str, Any]) -> Dict[str, Any]:
    """The written note's sections, which is where an age is given in prose."""
    return (encounter.get("note") or {}).get("note") or {}


def _days_ago(encounter: Dict[str, Any]) -> Optional[float]:
    """When a visit happened, in days before today."""
    return parse_date_offset_days_ago(str((encounter.get("metadata") or {}).get("date_offset") or ""))


def ages_settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> int:
    """Put every note's statement of the patient's age at the age they then were, in place.

    Args:
        patient: The patient, read for the age they are now.
        encounters: Their visits.

    Returns:
        How many passages were rewritten.
    """
    age_now = patient.get("age")
    if not isinstance(age_now, (int, float)):
        return 0
    rewritten = 0
    for encounter in encounters:
        days_ago = _days_ago(encounter)
        if days_ago is None:
            continue
        then = the_age_at(float(age_now), days_ago)
        for section, written in _notes_of(encounter).items():
            if isinstance(written, str) and (settled := restated(written, then)) != written:
                _notes_of(encounter)[section] = settled
                rewritten += 1
    return rewritten


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's stated ages."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    passages = people = 0
    for patient in patients:
        settled = ages_settled(patient, emr.get(patient["mrn_no"]) or [])
        passages += settled
        people += bool(settled)
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
    return {"passages rewritten": passages, "patients": people}


def main() -> None:
    """Let every note state the age the patient was when it was written."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
