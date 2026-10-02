"""Take the generator's own clock and arithmetic out of the notes.

A note is dated by the record's offset, not by a calendar. Where the generator wrote its own run date
into the prose -- `Day 0 (2026-09-27)`, `attended the clinic on 2026-07-15` -- the note contradicts the
visit it belongs to, and a reader has no way to tell which is meant. The same goes for the offset
itself leaking through as `-20 months from index encounter`.

A note also states the patient's age, and states the age they are today rather than the age they were
on the day. A note from four years ago calling a 43-year-old 43 is a note written from the wrong end of
the record.

Nothing here rewrites clinical content. A date is removed and the sentence closed up; an age is
restated as the age the record gives the patient on that day.

Usage:
    python src/sampling/fix_note_provenance.py            # apply
    python src/sampling/fix_note_provenance.py --dry-run  # report only
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORTS: Dict[str, Tuple[str, str]] = {"train": ("patients.json", "emr.json"),
                                       "eval": ("patient_eval.json", "emr_eval.json")}
DAYS_PER_YEAR = 365.25
# The corpus writes hyphens typographically, so every pattern that spans one has to accept them.
HYPHEN = r"[\s‐-―-]"
# It writes spaces typographically too, and a narrow space between a number and its unit.
SPACE = r"[\s\u202f\u00a0]"
# Inside a word there is no space to allow: `55-year-old`, never `55 year old`.
HYPHEN_IN_A_WORD = r"[‐-―-]"

# A calendar date, however the hyphens are typed -- the corpus writes them typographically, and a
# pattern that only knows the plain form leaves the date in the note while the checks still see it.
# The generator writes the day first with slashes and spells the month out as well, and all three say
# the same contradicting thing: `2026-09-27`, `07/09/2026`, `27 September 2026`, `10 Nov 2025`.
MONTH = r"Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec"
SPELLED_DATE = rf"(?:\d{{1,2}}\s*{SPACE}*(?:{MONTH})[a-z]*\.?\s*{SPACE}*20\d\d"
SPELLED_DATE += rf"|(?:{MONTH})[a-z]*\.?\s*{SPACE}*\d{{1,2}},?\s*{SPACE}*20\d\d)"
# With slashes the generator writes the day first and the month first both, so either order counts.
SLASHED_DATE = r"[0-3]?\d/[0-3]?\d/20\d\d"
DATE = rf"(?:20\d\d{HYPHEN}\d\d{HYPHEN}\d\d|{SLASHED_DATE}|{SPELLED_DATE})"
# The generator's own arithmetic, written out. It reaches the note three ways: as a clause of its own
# (`-20 months from index encounter`), as a diary marker opening a line (`Day -22 months:`), and after
# a preposition (`presented on day -9 months`).
AN_INTERVAL = rf"-\s*\d+\s*{SPACE}*(?:days?|weeks?|months?|years?)"
# As a diary marker the unit is often left off altogether -- `Day -95:` -- and the minus sign is what
# marks it as the generator's offset rather than a day of the stay.
A_DAY_OFFSET = rf"-\s*\d+\s*{SPACE}*(?:days?|weeks?|months?|years?)?"
OFFSET_LEAK = rf",?\s*{AN_INTERVAL}\s+from\s+(?:the\s+)?(?:index\s+\w+|today|admission|presentation)"
# A diary marker that is the offset rather than a day of the stay. Whatever follows it in brackets is
# left alone: `Day -180 (6 months ago):` keeps the part a reader can use.
OFFSET_AS_A_MARKER = re.compile(rf"(?:^|(?<=[.;\n]))\s*[-\u2010-\u2015]?\s*Day\s*{A_DAY_OFFSET}\s*:?\s*", re.I)
# A bracket that holds nothing but the offset: `(Day -56)`, `(visit -2 months)`, `(-11 months)`.
OFFSET_IN_A_BRACKET = re.compile(rf"\s*\(\s*(?:day|visit|presentation|dated)?\s*{A_DAY_OFFSET}\s*\)", re.I)
# The offset tucked into the end of a longer bracket: `(presentation, -9 months)`, `(visit at -8 years)`.
OFFSET_ENDING_A_BRACKET = re.compile(rf"[,;]?\s*(?:at|dated|on)?\s*{AN_INTERVAL}(?=\s*\))", re.I)
# The offset opening a bracket that goes on to say something a reader wants: `(Day -13, 08:15)`.
OFFSET_STARTING_A_BRACKET = re.compile(rf"(\()\s*Day\s*{A_DAY_OFFSET}\s*,\s*", re.I)
# A span written in offsets: `(day -2 to day 0)`.
OFFSET_SPAN = re.compile(rf"\s*\(\s*day\s*{A_DAY_OFFSET}\s*(?:to|-|\u2013)\s*day\s*-?\s*\d+\s*\)", re.I)
# The same offset where a sentence says when the patient was seen.
OFFSET_AFTER_A_PREPOSITION = re.compile(
    rf"\s+(?:on|at|from|by|until|since|through)\s+day\s*{A_DAY_OFFSET}", re.I)
# A clause whose whole job is to date the note: `Date of visit: 2026-09-29.`
DATING_CLAUSE = re.compile(rf"(?:^|(?<=[.;\n]))\s*(?:date of visit|visit date|date)\s*:\s*{DATE}\s*\.?", re.I)
# A date introduced by a preposition: `on 2026-07-15`, `scheduled for 2026-10-27`.
DATE_AFTER_PREPOSITION = re.compile(rf"\s+(?:on|dated|as of|for|from)\s+{DATE}\b", re.I)
# A date opening a diary line, with or without the dash that follows it.
DATE_OPENING_A_LINE = re.compile(rf"(?m)^\s*{DATE}\s*(?:[\u2010-\u2015-]\s*)?")
# A bracket holding dates and the words that introduce them, and nothing a reader needs.
DATING_BRACKET = re.compile(rf"\s*\(\s*(?:{DATE}|{OFFSET_LEAK}|approximately|approx\.?|date|to|and|or|[;,:]|\s)+\)", re.I)
# Any date or offset left over, with the space it leaves behind.
LEFTOVER_DATING = re.compile(rf"\s*(?:{DATE}|{OFFSET_LEAK})\s*")

# A note introduces the patient every way a person can be described -- "a 64-year-old woman", "a
# 64-year-old Beninese market trader", "Isata Kamara, 55-year-old female" -- so the occupation is not
# enumerated. The age is its own group so the article and the wording around it survive untouched.
# Only the hyphenated form is an age: "honey for cough if >1 year old" is advice, not a patient. A
# clerking writes it shorter -- "70 y/o male", "45 yrs old" -- which says exactly the same thing.
AS_A_CLERKING_WRITES_IT = r"y/o|y\.o\.|yo|yrs?\s*old"
STATED_AGE = re.compile(
    rf"\b((?:a|an|this|the)\s+)?(\d{{1,3}})"
    rf"({HYPHEN_IN_A_WORD}year{HYPHEN_IN_A_WORD}old|\s*(?:{AS_A_CLERKING_WRITES_IT})\b)", re.I)
# What follows an age when the age belongs to a person: the person, or what the person did. Without
# this, "his baseline 8-year-old dermatology review" reads as somebody aged eight.
IS_SOMEBODY = r"man|woman|male|female|boy|girl|patient|gentleman|lady|adult|child|infant|" \
              r"primigravida|multigravida|pregnant|G\dP\d|M\b|F\b"
DID_SOMETHING = r"presents?|presented|presenting|attends?|attended|attending|was|is|reports?|" \
                r"reported|brought|came|complains?|complained|arrives?|arrived|known|with|who|" \
                r"referred|admitted|seen|returns?|returned|underwent|re\u2011?attended"
# The person may be described first -- "a 64-year-old retired seamstress, presents" -- so a few
# describing words are allowed before the person or the verb appears.
DESCRIBING_WORDS = 3
BELONGS_TO_A_PERSON = re.compile(rf"^[\s,;(]*(?:[A-Za-z\u2019'\u2010-\u2015-]+[\s,]+){{0,{DESCRIBING_WORDS}}}?"
                                 rf"(?:{IS_SOMEBODY}|{DID_SOMETHING})\b", re.I)
# Somebody else's age is theirs, not the patient's, and what marks it as theirs is a possessive:
# "her 12-year-old daughter", "her daughter, a 12-year-old girl". Without the possessive the relative
# word is describing the patient -- "a 20-year-old breastfeeding mother" is the patient herself.
A_RELATIVE = r"daughter|son|mother|father|brother|sister|husband|wife|grand\w+|niece|nephew|aunt|" \
             r"uncle|cousin|neighbour|neighbor|friend|carer|caregiver|sibling|twin|child"
BELONGS_TO_SOMEBODY_ELSE = re.compile(rf"\b(?:her|his|their|my|our|\w+[\u2019']s)\s+"
                                      rf"(?:(?:{A_RELATIVE})\b[,\s]*(?:is\s+)?(?:a|an|the)?[,\s]*)?$", re.I)
# How far back a possessive may stand and still own the age that follows.
POSSESSIVE_REACH = 40
# A note giving an age this far from the age the record gives is written from the wrong day.
AGE_TOLERANCE_YEARS = 1.5
# Below this the record's own age is months rather than years, and the prose says so too.
MIN_AGE_TO_RESTATE = 2.0
MONTHS_PER_YEAR = 12
# `an 18-month-old boy`, which is how a note gives an infant's age. Restating it in years would be a
# note no clinician writes, so the months are restated as months.
STATED_MONTHS = re.compile(rf"\b((?:a|an|this|the)\s+)?(\d{{1,2}})({HYPHEN_IN_A_WORD}month{HYPHEN_IN_A_WORD}old)", re.I)
# A note giving an infant's age this far from the record's is written from the wrong day.
AGE_TOLERANCE_MONTHS = 1.5
# The numbers that are read aloud starting with a vowel, so `a 64-year-old` becomes `an 80-year-old`
# rather than `a 80-year-old` when the age is restated.
SPOKEN_WITH_AN = re.compile(r"^(?:8|11|18|8\d)$")


def _article_before(count: int, written: Optional[str]) -> str:
    """The article the note used, agreeing with the number that now follows it.

    Args:
        count: The number being written.
        written: The article as the note had it, or `None` where it had none.

    Returns:
        The article, with the note's own capitalisation kept.
    """
    if not written or written.strip().lower() not in ("a", "an"):
        return written or ""
    article = "an" if SPOKEN_WITH_AN.match(str(count)) else "a"
    spaced = written[len(written.rstrip()):] or " "
    return (article.capitalize() if written[:1].isupper() else article) + spaced
# Closing up after a removal: the doubled space it leaves, the empty bracket, the space before a
# punctuation mark or a closing bracket, and a day marker left in brackets of its own at the start of
# a line, which is a day of the stay rather than an aside.
TIDY = ((re.compile(r"[ \t]{2,}"), " "), (re.compile(r"\(\s*\)"), ""),
        (re.compile(r"\s+([,.;:])"), r"\1"), (re.compile(r"\(\s+"), "("), (re.compile(r"\s+\)"), ")"),
        (re.compile(r"(?m)^\s*\(([^)]{1,30})\)"), r"\1"),
        (re.compile(r"\s*\((?:visit|day|presentation|dated)\)", re.I), ""))


def _note_fields(event: Dict[str, Any]) -> Dict[str, str]:
    """The written parts of an encounter's note, by field name."""
    note = (event.get("note") or {}).get("note") or {}
    return {field: value for field, value in note.items() if isinstance(value, str)}


def _tidied(text: str) -> str:
    """The text with the spacing a removal left behind closed up."""
    for pattern, replacement in TIDY:
        text = pattern.sub(replacement, text)
    return text.strip()


def without_generator_dating(text: str) -> str:
    """One note field with the generator's calendar dates and offset arithmetic removed.

    Args:
        text: The note field as written.

    Returns:
        The field with its dating removed and the spacing closed up.
    """
    stripped = text
    for pattern in (DATING_CLAUSE, DATING_BRACKET, OFFSET_SPAN, OFFSET_IN_A_BRACKET,
                    OFFSET_ENDING_A_BRACKET, OFFSET_AS_A_MARKER, OFFSET_AFTER_A_PREPOSITION,
                    DATE_AFTER_PREPOSITION, DATE_OPENING_A_LINE):
        stripped = pattern.sub(lambda _: "", stripped)
    stripped = OFFSET_STARTING_A_BRACKET.sub(r"\1", stripped)
    stripped = LEFTOVER_DATING.sub(" ", stripped)
    # Tidying only where something was taken out. Run over every note it would report the corpus's
    # ordinary double spaces as dating removed, which is 1,014 fields rather than the 87 that carry a date.
    return _tidied(stripped) if stripped != text else text


def age_at_visit(event: Dict[str, Any], patient: Dict[str, Any]) -> float:
    """How old the record says the patient was on the day of this visit."""
    ago = days_ago(str(event["metadata"].get("date_offset") or "")) or 0.0
    return float(patient.get("age") or 0.0) - ago / DAYS_PER_YEAR


def with_age_on_the_day(text: str, age: float) -> str:
    """One note field with any stated age restated as the age on the day of the visit.

    Args:
        text: The note field as written.
        age: The age the record gives the patient on that day.

    Returns:
        The field with the age corrected, its wording and hyphens untouched.
    """
    def restate(found: "re.Match") -> str:
        if abs(int(found.group(2)) - age) <= AGE_TOLERANCE_YEARS:
            return found.group(0)
        if not BELONGS_TO_A_PERSON.match(text[found.end():found.end() + POSSESSIVE_REACH]):
            return found.group(0)
        if BELONGS_TO_SOMEBODY_ELSE.search(text[max(0, found.start() - POSSESSIVE_REACH):found.start()]):
            return found.group(0)
        restated = round(age)
        return f"{_article_before(restated, found.group(1))}{restated}{found.group(3)}"

    return STATED_AGE.sub(restate, text)


def with_months_on_the_day(text: str, age: float) -> str:
    """One note field with any age in months restated as the months the patient had lived.

    Args:
        text: The note field as written.
        age: The age in years the record gives the patient on that day.

    Returns:
        The field with the months corrected, its wording and hyphens untouched.
    """
    months = age * MONTHS_PER_YEAR

    def restate(found: "re.Match") -> str:
        if abs(int(found.group(2)) - months) <= AGE_TOLERANCE_MONTHS:
            return found.group(0)
        if not BELONGS_TO_A_PERSON.match(text[found.end():found.end() + POSSESSIVE_REACH]):
            return found.group(0)
        if BELONGS_TO_SOMEBODY_ELSE.search(text[max(0, found.start() - POSSESSIVE_REACH):found.start()]):
            return found.group(0)
        restated = max(1, round(months))
        return f"{_article_before(restated, found.group(1))}{restated}{found.group(3)}"

    return STATED_MONTHS.sub(restate, text)


def settled_age(text: str, age: float) -> str:
    """One note field with the patient's age restated in the unit the record counts it in.

    Args:
        text: The note field as written.
        age: The age the record gives the patient on that day.

    Returns:
        The field with the age corrected.
    """
    if age < MIN_AGE_TO_RESTATE:
        return with_months_on_the_day(text, age)
    return with_age_on_the_day(text, age)


def _settled_text(payload: Any, age: float, counts: Counter) -> Any:
    """Any part of a record with its dating removed and its stated age put on the day.

    Args:
        payload: A mapping, a list or a string from the record.
        age: The age the record gives the patient on the day it is dated.
        counts: Counts of what was corrected, updated in place.

    Returns:
        The same structure with every string settled.
    """
    if isinstance(payload, str):
        undated = without_generator_dating(payload)
        if undated != payload:
            counts["notes carrying the generator's own dating"] += 1
        settled = settled_age(undated, age)
        if settled != undated:
            counts["notes giving the patient the wrong age for the day"] += 1
        return settled
    if isinstance(payload, dict):
        return {key: _settled_text(value, age, counts) for key, value in payload.items()}
    if isinstance(payload, list):
        return [_settled_text(entry, age, counts) for entry in payload]
    return payload


def correct_planned_timeline(patient: Dict[str, Any]) -> Counter:
    """Take the generator's dating and the wrong age out of a patient's planned visits.

    The plan carries a written summary of each visit, so it leaks the run date and the age the patient
    is today exactly as a note does, and the brief of any conversation citing that visit quotes it.

    Args:
        patient: The patient's biodata entry, corrected in place.

    Returns:
        Counts of fields corrected.
    """
    counts: Counter = Counter()
    today = float(patient.get("age") or 0.0)
    for position, item in enumerate(patient.get("expected_event_timeline") or []):
        ago = days_ago(str(item.get("planned_date_offset") or "")) or 0.0
        patient["expected_event_timeline"][position] = _settled_text(
            item, today - ago / DAYS_PER_YEAR, counts)
    return counts


def correct_notes(events: List[Dict[str, Any]], patient: Dict[str, Any]) -> Counter:
    """Take the generator's dating and the wrong age out of one patient's notes.

    Args:
        events: The patient's encounters, corrected in place.
        patient: The patient's biodata entry, read for the age to count back from.

    Returns:
        Counts of fields corrected, by what was corrected.
    """
    counts: Counter = Counter()
    for event in events:
        note = (event.get("note") or {}).get("note") or {}
        age = age_at_visit(event, patient)
        for field, text in _note_fields(event).items():
            undated = without_generator_dating(text)
            if undated != text:
                counts["notes carrying the generator's own dating"] += 1
            settled = settled_age(undated, age)
            if settled != undated:
                counts["notes giving the patient the wrong age for the day"] += 1
            if settled != text:
                note[field] = settled
    return counts


def run_cohort(cohort: str, dry_run: bool) -> Counter:
    """Correct every note in one cohort.

    Args:
        cohort: `train` or `eval`.
        dry_run: When set, report without writing.

    Returns:
        Counts of fields corrected.
    """
    patients_file, emr_file = COHORTS[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counts: Counter = Counter()
    for patient in patients:
        counts.update(correct_notes(emr.get(patient["mrn_no"]) or [], patient))
        counts.update(correct_planned_timeline(patient))
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patients_file, patients)
    return counts


def main() -> None:
    """Correct the notes in both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=(*COHORTS, "both"), default="both")
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in (COHORTS if arguments.cohort == "both" else (arguments.cohort,)):
        counts = run_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(counts.values())} note fields corrected")
        for reason, count in counts.most_common():
            print(f"  {count:6d}  {reason}")


if __name__ == "__main__":
    main()
