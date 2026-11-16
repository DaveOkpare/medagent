"""Let a note give the age the patient was at the visit it describes.

A record states an age today and dates every visit by an offset, so the age at a visit is the one
derivable figure and the age in its prose is checkable against it. A note may give either whole
year that day falls in: the corpus writes the years completed a hundred and nine times and the year
being entered a hundred and sixty-nine, so both are house style and only a figure outside both is
wrong.

A hundred and six are outside both, and each of the three readings that found them closed a gap in
the one before it.

Two were found by reading `N-year-old` against a tolerance of a year and a half. PT000132 is
ninety-four; his visit 16 is eighteen months back, when he was ninety-two, and its subjective read
"his 94-year-old father". EV000187 is thirteen months old; its visit 5 is five months back, when he
was eight months old, and its subjective read "her 13-month-old son" -- the same child's visits 3
and 4 put him at seven months, so the record itself said so twice over.

Twenty-four more are written beside the patient's own name rather than in words -- "Grace Bassey,
58, presented to the primary health centre" on a note from a visit at which she was fifty-six. That
idiom carries fifty-three ages and the first reading's regex did not look for it. Twenty-two are
today's age on a note one to seven years old, and two are a figure neither day holds: PT000691,
forty-four, read thirty-nine six months back, and PT001277, eighty-five, read seventy-seven two
years back.

The last eighty are the tolerance itself. All eighty give today's age exactly on a note a year or
more back, and seventy-seven of them sit at a whole year's offset, where the age a year ago is one
less and nothing is being rounded. A tolerance of a year and a half forgave every one of them, so
the guard now asks whether the figure is one of the two years the day falls in.

Three readings the notes refuse. A threshold is not an age: EV000321's assessment puts his
decompensation in "an adult over 40 years old", and his subjective names him correctly at
forty-four. An age already passed is not a claim about the day -- an age after `since`, `at`,
`aged` or `diagnosed at` is history. And an age can sit outside the note altogether: PT000196 is
three and takes phenoxymethylpenicillin "until 5 years old", a duration in the medication list,
which is why the guard reads a note's own prose fields rather than the whole visit.

An age in prose is not always the patient's own. A note may give a relative's -- "her 3-month-old
infant", "his 91-year-old mother" -- and those are left as they stand. Of the hundred and four read
here, thirteen sit beside a kin word and all thirteen are the patient: the relative is who brought
them, as in "Mother presented Kwaku, a 5-year-old boy", or who attended for them, as in "the adult
child attended on behalf of his 80-year-old father".

Usage:
    python src/sampling/let_a_note_give_the_age_the_patient_was.py [--dry-run]
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
RECORD_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
A_FIGURE = re.compile(r"-?\d+(?:\.\d+)?")
DAYS_PER_YEAR = 365.25
DAYS_PER_MONTH = 30.44
DAYS_PER_WEEK = 7
MONTHS_IN_A_YEAR = 12.0

# The corpus hyphenates an age with any of these, the non-breaking hyphen most often.
A_HYPHEN = r"[\s\u2010\u2011\u2012\u2013\u2014\u2015\u2212\u2043-]*"
# Singular only, which keeps it disjoint from the idiom below so no age is counted twice. The
# corpus writes the plural beside a name -- "Njoroge Kamau, 94 years old" -- which that one reads;
# of the ten plurals it writes elsewhere, nine are a threshold or a medication's duration.
AN_AGE_IN_YEARS = re.compile(rf"\b(\d{{1,3}}){A_HYPHEN}(?:year|yr){A_HYPHEN}old\b", re.I)
AN_AGE_IN_MONTHS = re.compile(rf"\b(\d{{1,2}}){A_HYPHEN}month{A_HYPHEN}old\b", re.I)
# An age written beside the patient's name instead of in words: "Grace Bassey, 58, presented".
AN_AGE_BESIDE_A_NAME = r"{name}[^,.]{{0,40}},\s*(?:a\s+)?(\d{{1,3}})(?:\s*,|\s+years?\b)"
# A figure after one of these is a threshold the note reasons about, or an age already passed.
NOT_A_CLAIM_ABOUT_THE_DAY = re.compile(
    r"(?:over|under|above|below|older than|younger than|since|at|from|aged|until|by|after|was"
    r"|then|reaches|reached)\s*$", re.I)
# A span one passage quotes from another, which the corpus delimits with a plain double quote.
A_QUOTED_SPAN = re.compile(r'"[^"]*"')
# Fields of a note holding the author's own name or post rather than their prose.
NOT_THE_NARRATIVE = frozenset({"note_type", "name", "sex", "specialty", "facility_tier"})
# Below this an age is written in months, and then to the nearest month.
WHEN_AN_AGE_IS_WRITTEN_IN_MONTHS = 5
WITHIN_MONTHS = 0.3

AGES_A_NOTE_GIVES_IN_YEARS = 2704
AGES_A_NOTE_GIVES_IN_MONTHS = 32
NOTES_GIVING_AN_AGE_THE_VISIT_DENIES = 106
OF_THOSE_FOUND_BY_READING_THE_WORDS = 2
OF_THOSE_WRITTEN_BESIDE_THE_PATIENTS_NAME = 24
OF_THOSE_FORGIVEN_BY_A_TOLERANCE_OF_A_YEAR_AND_A_HALF = 80
OF_THOSE_EIGHTY_AT_A_WHOLE_YEARS_OFFSET = 77
PLAN_SUMMARIES_KEEPING_TODAYS_AGE = 1
# Where the two whole years a day falls in differ, and the corpus had to choose.
THE_CORPUS_ENTERS_THE_YEAR = 169
AND_COMPLETES_IT = 109
# A brief gives an age only inside the summary it quotes, and 10,246 briefs carry a quoted span.
AGES_A_BRIEF_GIVES = 8
OF_THOSE_INSIDE_A_SPAN_IT_QUOTES = 8


class AsTheAgeIsGiven(NamedTuple):
    """One note giving an age the visit it describes denies."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


class AsThePlanReads(NamedTuple):
    """One plan summary giving an age the visit it plans denies."""

    mrn: str
    at: int
    was: str
    instead: str


# PT000843 is fifty-two, and her first visit is five hundred and fifteen days back, when she was
# fifty and a half. Her own note gives fifty-one; only the plan summary beside it kept today's age.
AS_THE_PLAN_READS: Dict[str, Tuple[AsThePlanReads, ...]] = {
    "train": (AsThePlanReads("PT000843", 1, "52-year-old", "51-year-old"),),
    "eval": (),
}


AS_THE_AGE_IS_GIVEN: Dict[str, Tuple[AsTheAgeIsGiven, ...]] = {
    "train": (
        # An age in words, measured first, where the note names a relative's age too.
        AsTheAgeIsGiven("PT000132", 16, "subjective",
                        "94‑year‑old", "92‑year‑old"),
        # An age beside the patient's own name, which the first reading's idiom missed.
        AsTheAgeIsGiven("PT000005", 16, "subjective",
                        "Rachelle Dossou, 64,", "Rachelle Dossou, 63,"),
        AsTheAgeIsGiven("PT000103", 1, "subjective",
                        "Vusumuzi Khumalo, 83,", "Vusumuzi Khumalo, 78,"),
        AsTheAgeIsGiven("PT000136", 13, "subjective",
                        "Akosua Boateng, 72,", "Akosua Boateng, 71,"),
        AsTheAgeIsGiven("PT000167", 13, "subjective",
                        "Grace Bassey, 58,", "Grace Bassey, 57,"),
        AsTheAgeIsGiven("PT000167", 18, "subjective",
                        "Grace Bassey, 58,", "Grace Bassey, 57,"),
        AsTheAgeIsGiven("PT000175", 10, "subjective",
                        "Alphonse Ilunga, 61,", "Alphonse Ilunga, 58,"),
        AsTheAgeIsGiven("PT000222", 18, "subjective",
                        "Jacob Moletsane, 74,", "Jacob Moletsane, 73,"),
        AsTheAgeIsGiven("PT000240", 2, "subjective",
                        "Antoine Mbuyi, 61,", "Antoine Mbuyi, 55,"),
        AsTheAgeIsGiven("PT000260", 12, "subjective",
                        "Amina Garba, 61,", "Amina Garba, 60,"),
        AsTheAgeIsGiven("PT000297", 4, "subjective",
                        "Tapiwa Gumbo, 71,", "Tapiwa Gumbo, 66,"),
        AsTheAgeIsGiven("PT000364", 7, "subjective",
                        "Ibrahim, 79,", "Ibrahim, 76,"),
        AsTheAgeIsGiven("PT000383", 20, "subjective",
                        "Emmanuel, 77,", "Emmanuel, 76,"),
        AsTheAgeIsGiven("PT000396", 4, "subjective",
                        "David, 15,", "David, 13,"),
        AsTheAgeIsGiven("PT000399", 10, "subjective",
                        "Margaret Wambui, 78,", "Margaret Wambui, 76,"),
        AsTheAgeIsGiven("PT000417", 2, "subjective",
                        "Peter Mwangi, 67,", "Peter Mwangi, 65,"),
        AsTheAgeIsGiven("PT000441", 5, "subjective",
                        "Bongani Cele, 77,", "Bongani Cele, 73,"),
        AsTheAgeIsGiven("PT000691", 1, "subjective",
                        "Jane Kimani, 39,", "Jane Kimani, 44,"),
        AsTheAgeIsGiven("PT000701", 1, "subjective",
                        "Samuel Darko, 91,", "Samuel Darko, 90,"),
        AsTheAgeIsGiven("PT000731", 1, "subjective",
                        "Desmond Ndlovu, 61,", "Desmond Ndlovu, 54,"),
        AsTheAgeIsGiven("PT001277", 1, "subjective",
                        "David Ekanem, 77,", "David Ekanem, 83,"),
        # Today's age one year back, which a tolerance of a year and a half forgave.
        AsTheAgeIsGiven("PT000024", 3, "subjective",
                        "29‑year‑old", "28‑year‑old"),
        AsTheAgeIsGiven("PT000032", 13, "subjective",
                        "39‑year‑old", "38‑year‑old"),
        AsTheAgeIsGiven("PT000044", 2, "subjective",
                        "47‑year‑old", "46‑year‑old"),
        AsTheAgeIsGiven("PT000056", 20, "subjective",
                        "39‑year‑old", "38‑year‑old"),
        AsTheAgeIsGiven("PT000070", 3, "subjective",
                        "16‑year‑old", "15‑year‑old"),
        AsTheAgeIsGiven("PT000077", 2, "subjective",
                        "18‑year‑old", "17‑year‑old"),
        AsTheAgeIsGiven("PT000078", 10, "subjective",
                        "52‑year‑old", "51‑year‑old"),
        AsTheAgeIsGiven("PT000084", 3, "subjective",
                        "26‑year‑old", "25‑year‑old"),
        AsTheAgeIsGiven("PT000090", 1, "subjective",
                        "42‑year‑old", "41‑year‑old"),
        AsTheAgeIsGiven("PT000093", 19, "subjective",
                        "80‑year‑old", "79‑year‑old"),
        AsTheAgeIsGiven("PT000097", 2, "subjective",
                        "15‑year‑old", "14‑year‑old"),
        AsTheAgeIsGiven("PT000133", 5, "subjective",
                        "33‑year‑old", "32‑year‑old"),
        AsTheAgeIsGiven("PT000138", 3, "subjective",
                        "42‑year‑old", "41‑year‑old"),
        AsTheAgeIsGiven("PT000140", 2, "subjective",
                        "39‑year‑old", "38‑year‑old"),
        AsTheAgeIsGiven("PT000150", 7, "subjective",
                        "62‑year‑old", "61‑year‑old"),
        AsTheAgeIsGiven("PT000161", 3, "subjective",
                        "20‑year‑old", "19‑year‑old"),
        AsTheAgeIsGiven("PT000182", 22, "subjective",
                        "49‑year‑old", "48‑year‑old"),
        AsTheAgeIsGiven("PT000186", 3, "subjective",
                        "23‑year‑old", "22‑year‑old"),
        AsTheAgeIsGiven("PT000218", 8, "subjective",
                        "13‑year‑old", "12‑year‑old"),
        AsTheAgeIsGiven("PT000220", 12, "subjective",
                        "29‑year‑old", "28‑year‑old"),
        AsTheAgeIsGiven("PT000231", 2, "subjective",
                        "36‑year‑old", "35‑year‑old"),
        AsTheAgeIsGiven("PT000242", 14, "subjective",
                        "24‑year‑old", "23‑year‑old"),
        AsTheAgeIsGiven("PT000251", 3, "subjective",
                        "46‑year‑old", "45‑year‑old"),
        AsTheAgeIsGiven("PT000264", 4, "subjective",
                        "27‑year‑old", "26‑year‑old"),
        AsTheAgeIsGiven("PT000269", 15, "subjective",
                        "40‑year‑old", "39‑year‑old"),
        AsTheAgeIsGiven("PT000282", 9, "subjective",
                        "64‑year‑old", "63‑year‑old"),
        AsTheAgeIsGiven("PT000283", 18, "assessment",
                        "35‑year‑old", "34‑year‑old"),
        AsTheAgeIsGiven("PT000305", 2, "subjective",
                        "5‑year‑old", "4‑year‑old"),
        AsTheAgeIsGiven("PT000318", 3, "subjective",
                        "48‑year‑old", "47‑year‑old"),
        AsTheAgeIsGiven("PT000324", 5, "subjective",
                        "27‑year‑old", "26‑year‑old"),
        AsTheAgeIsGiven("PT000331", 2, "subjective",
                        "36‑year‑old", "35‑year‑old"),
        AsTheAgeIsGiven("PT000345", 5, "subjective",
                        "23‑year‑old", "22‑year‑old"),
        AsTheAgeIsGiven("PT000346", 4, "subjective",
                        "55‑year‑old", "54‑year‑old"),
        AsTheAgeIsGiven("PT000353", 3, "subjective",
                        "26‑year‑old", "25‑year‑old"),
        AsTheAgeIsGiven("PT000355", 11, "subjective",
                        "38‑year‑old", "37‑year‑old"),
        AsTheAgeIsGiven("PT000357", 5, "subjective",
                        "47‑year‑old", "46‑year‑old"),
        AsTheAgeIsGiven("PT000363", 11, "subjective",
                        "49‑year‑old", "48‑year‑old"),
        AsTheAgeIsGiven("PT000369", 18, "subjective",
                        "23‑year‑old", "22‑year‑old"),
        AsTheAgeIsGiven("PT000371", 13, "assessment",
                        "40‑year‑old", "39‑year‑old"),
        AsTheAgeIsGiven("PT000377", 11, "subjective",
                        "58‑year‑old", "57‑year‑old"),
        AsTheAgeIsGiven("PT000378", 6, "subjective",
                        "47‑year‑old", "46‑year‑old"),
        AsTheAgeIsGiven("PT000383", 24, "subjective",
                        "77‑year‑old", "76‑year‑old"),
        AsTheAgeIsGiven("PT000389", 19, "subjective",
                        "35‑year‑old", "34‑year‑old"),
        AsTheAgeIsGiven("PT000394", 19, "subjective",
                        "53‑year‑old", "52‑year‑old"),
        AsTheAgeIsGiven("PT000396", 13, "subjective",
                        "15‑year‑old", "14‑year‑old"),
        AsTheAgeIsGiven("PT000427", 4, "subjective",
                        "29‑year‑old", "28‑year‑old"),
        AsTheAgeIsGiven("PT000432", 9, "hospital_course_narrative",
                        "37‑year‑old", "36‑year‑old"),
        AsTheAgeIsGiven("PT000437", 16, "subjective",
                        "55‑year‑old", "54‑year‑old"),
        AsTheAgeIsGiven("PT000447", 5, "subjective",
                        "14‑year‑old", "13‑year‑old"),
        AsTheAgeIsGiven("PT000452", 2, "subjective",
                        "14‑year‑old", "13‑year‑old"),
        AsTheAgeIsGiven("PT000466", 7, "subjective",
                        "12‑year‑old", "11‑year‑old"),
        AsTheAgeIsGiven("PT000472", 8, "subjective",
                        "58‑year‑old", "57‑year‑old"),
        AsTheAgeIsGiven("PT000473", 11, "subjective",
                        "30‑year‑old", "29‑year‑old"),
        AsTheAgeIsGiven("PT000475", 25, "subjective",
                        "70‑year‑old", "69‑year‑old"),
        AsTheAgeIsGiven("PT000478", 2, "subjective",
                        "40‑year‑old", "39‑year‑old"),
        AsTheAgeIsGiven("PT000495", 15, "subjective",
                        "43‑year‑old", "42‑year‑old"),
        AsTheAgeIsGiven("PT000496", 10, "subjective",
                        "38‑year‑old", "37‑year‑old"),
        AsTheAgeIsGiven("PT000498", 2, "subjective",
                        "25‑year‑old", "24‑year‑old"),
        AsTheAgeIsGiven("PT000499", 7, "subjective",
                        "14‑year‑old", "13‑year‑old"),
        AsTheAgeIsGiven("PT000500", 5, "subjective",
                        "44‑year‑old", "43‑year‑old"),
        AsTheAgeIsGiven("PT000583", 1, "subjective",
                        "12‑year‑old", "11‑year‑old"),
        AsTheAgeIsGiven("PT000725", 1, "subjective",
                        "41‑year‑old", "40‑year‑old"),
        AsTheAgeIsGiven("PT001217", 1, "hospital_course_narrative",
                        "55‑year‑old", "54‑year‑old"),
    ),
    "eval": (
        # An age in words, measured first, where the note names a relative's age too.
        AsTheAgeIsGiven("EV000187", 5, "subjective",
                        "13‑month‑old", "8‑month‑old"),
        # An age beside the patient's own name, which the first reading's idiom missed.
        AsTheAgeIsGiven("EV000018", 8, "subjective",
                        "Fidele Munyaneza, 77,", "Fidele Munyaneza, 76,"),
        AsTheAgeIsGiven("EV000215", 15, "subjective",
                        "Zanele Mokoena, 64,", "Zanele Mokoena, 63,"),
        AsTheAgeIsGiven("EV000238", 2, "subjective",
                        "Hamza Tazi, 73,", "Hamza Tazi, 68,"),
        AsTheAgeIsGiven("EV000442", 2, "hospital_course_narrative",
                        "Bereket Alemayehu, 88 years", "Bereket Alemayehu, 87 years"),
        # Today's age one year back, which a tolerance of a year and a half forgave.
        AsTheAgeIsGiven("EV000021", 5, "subjective",
                        "13‑year‑old", "12‑year‑old"),
        AsTheAgeIsGiven("EV000039", 7, "hospital_course_narrative",
                        "57‑year‑old", "56‑year‑old"),
        AsTheAgeIsGiven("EV000056", 5, "subjective",
                        "31‑year‑old", "30‑year‑old"),
        AsTheAgeIsGiven("EV000109", 2, "hospital_course_narrative",
                        "17‑year‑old", "16‑year‑old"),
        AsTheAgeIsGiven("EV000110", 22, "subjective",
                        "29‑year‑old", "28‑year‑old"),
        AsTheAgeIsGiven("EV000118", 10, "subjective",
                        "12‑year‑old", "11‑year‑old"),
        AsTheAgeIsGiven("EV000122", 5, "subjective",
                        "39‑year‑old", "38‑year‑old"),
        AsTheAgeIsGiven("EV000129", 4, "subjective",
                        "15‑year‑old", "14‑year‑old"),
        AsTheAgeIsGiven("EV000148", 22, "subjective",
                        "45‑year‑old", "44‑year‑old"),
        AsTheAgeIsGiven("EV000164", 14, "subjective",
                        "80‑year‑old", "79‑year‑old"),
        AsTheAgeIsGiven("EV000171", 13, "assessment",
                        "72‑year‑old", "71‑year‑old"),
        AsTheAgeIsGiven("EV000172", 11, "subjective",
                        "76‑year‑old", "75‑year‑old"),
        AsTheAgeIsGiven("EV000179", 1, "subjective",
                        "28‑year‑old", "27‑year‑old"),
        AsTheAgeIsGiven("EV000195", 3, "subjective",
                        "20‑year‑old", "19‑year‑old"),
        AsTheAgeIsGiven("EV000212", 10, "subjective",
                        "94‑year‑old", "93‑year‑old"),
        AsTheAgeIsGiven("EV000229", 17, "subjective",
                        "58‑year‑old", "57‑year‑old"),
        AsTheAgeIsGiven("EV000368", 1, "subjective",
                        "21‑year‑old", "20‑year‑old"),
    ),
}

def the_figure_in(written: Any) -> Optional[float]:
    """The number in a recorded reading, or `None` where it holds none."""
    found = A_FIGURE.search(str(written if written is not None else ""))
    return float(found.group(0)) if found else None


def the_years_of(offset: Any) -> float:
    """How long before today a date offset is, in years, whatever unit it is written in."""
    written = str(offset or "")
    counted = the_figure_in(written) or 0.0
    if "month" in written:
        return counted * DAYS_PER_MONTH / DAYS_PER_YEAR
    if "week" in written:
        return counted * DAYS_PER_WEEK / DAYS_PER_YEAR
    if "year" in written:
        return counted
    return counted / DAYS_PER_YEAR


def the_age_at(event: Dict[str, Any], age_now: float) -> float:
    """The patient's age on the day of one visit, never below nothing.

    Args:
        event: One visit.
        age_now: The age the record states today.

    Returns:
        The age in years.
    """
    return max(0.0, age_now + the_years_of((event.get("metadata") or {}).get("date_offset")))


def the_ages_a_note_may_give(age_at: float) -> Tuple[int, int]:
    """The whole years a note may give for a day the patient was this old.

    The corpus writes both the years completed and the year being entered, so a guard insisting on
    one of them reports a hundred and nine notes that are right.

    Args:
        age_at: The patient's age on the note's own day.

    Returns:
        The years completed and the year being entered, which agree on a birthday.
    """
    return math.floor(age_at + 1e-6), math.ceil(age_at - 1e-6)


def outside_what_it_quotes(text: str) -> str:
    """A passage with the spans it quotes from elsewhere blanked, keeping every other offset.

    A brief quotes the summary of the visit it cites, so an age inside that quote answers to the
    visit's day and not to the session's. It is read where it lives, on the plan summary, and
    `let_a_brief_quote_the_visit_it_cites` is what holds the quote to it. No age in any note sits
    inside a quoted span, so this changes nothing there.

    Args:
        text: The passage.

    Returns:
        The passage with each quoted span replaced by spaces of the same length, so that a
        lookbehind for the words before a figure still reads the right ones.
    """
    return A_QUOTED_SPAN.sub(lambda found: " " * len(found.group(0)), text)


def _the_narrative(event: Dict[str, Any]) -> Dict[str, str]:
    """The prose fields of a visit's note, without the author's name or post."""
    note = ((event.get("note") or {}).get("note") or {})
    return {field: text for field, text in note.items()
            if isinstance(text, str) and field not in NOT_THE_NARRATIVE}


def _claimed(text: str, pattern: "re.Pattern[str]") -> Iterator[Tuple[str, int]]:
    """Each figure a pattern finds in a passage that is a claim about the patient's own day."""
    for found in pattern.finditer(text):
        before = text[max(0, found.start() - 24):found.start()].rstrip('" ')
        if not NOT_A_CLAIM_ABOUT_THE_DAY.search(before):
            yield found.group(0), int(found.group(1))


def the_ages_a_passage_gives(first_name: str, text: str) -> Iterator[Tuple[str, int]]:
    """Each age in years a passage claims its own subject to be.

    Args:
        first_name: The patient's first name, which the shorter idiom is written beside.
        text: The passage, which may be a note's field, a plan summary or a session brief.

    Yields:
        The words holding the age, and the age in whole years.
    """
    beside_the_name = re.compile(AN_AGE_BESIDE_A_NAME.format(name=re.escape(first_name)))
    yield from _claimed(text, AN_AGE_IN_YEARS)
    yield from _claimed(text, beside_the_name)


def the_ages_a_passage_gives_in_months(text: str) -> Iterator[Tuple[str, int]]:
    """Each age in months a passage gives, for the infants the corpus counts that way."""
    yield from _claimed(text, AN_AGE_IN_MONTHS)


def the_ages_a_note_gives(first_name: str, event: Dict[str, Any]) -> Iterator[Tuple[str, str, int]]:
    """Each age in years a visit's note claims its own patient to be, with the field holding it.

    Args:
        first_name: The patient's first name, which the shorter idiom is written beside.
        event: The visit, read for the prose of its note.

    Yields:
        The field, the words holding the age, and the age in whole years.
    """
    for field, text in _the_narrative(event).items():
        for written, age in the_ages_a_passage_gives(first_name, text):
            yield field, written, age


def the_ages_a_note_gives_in_months(event: Dict[str, Any]) -> Iterator[Tuple[str, str, int]]:
    """Each age in months a visit's note gives, for the infants the corpus counts that way."""
    for field, text in _the_narrative(event).items():
        for written, months in the_ages_a_passage_gives_in_months(text):
            yield field, written, months


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def _restated(holder: Dict[str, Any], field: str, row: Any) -> bool:
    """Write one passage's age to the age its own day was, in place.

    Args:
        holder: The dictionary holding the passage, rewritten in place.
        field: The key the passage sits under.
        row: The two readings of the age, and the record and visit they belong to.

    Returns:
        Whether the passage was written, which is `False` once it already reads the new age.

    Raises:
        ValueError: If the passage does not state the old age exactly once.
    """
    written = holder.get(field) or ""
    if row.instead in written and row.was not in written:
        return False
    if written.count(row.was) != 1:
        msg = (f"{row.mrn} visit {row.at} {field} says {row.was!r} "
               f"{written.count(row.was)} times, not once")
        raise ValueError(msg)
    holder[field] = written.replace(row.was, row.instead)
    return True


def given(event: Dict[str, Any], row: AsTheAgeIsGiven) -> bool:
    """Write one note's age to the age its own visit was at, in place."""
    return _restated((event.get("note") or {}).get("note") or {}, row.field, row)


def planned(item: Dict[str, Any], row: AsThePlanReads) -> bool:
    """Write one plan summary's age to the age the visit it plans was at, in place."""
    return _restated(item, "encounter_summary", row)


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Give one cohort's notes the ages their own visits were at.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    chart = read(path)
    written = 0
    for row in AS_THE_AGE_IS_GIVEN[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        written += given(event, row)
    if written and not dry_run:
        write(path, chart)
    return {"an age the visit it describes denies": written} if written else {}


def _plans(cohort: str, dry_run: bool) -> int:
    """Give one cohort's plan summaries the ages their own visits were at.

    Raises:
        ValueError: If a measured visit is no longer on the record's timeline.
    """
    if not AS_THE_PLAN_READS[cohort]:
        return 0
    path = DATA_DIR / RECORD_FILES[cohort]
    records = read(path)
    by_mrn = {str(one.get("mrn_no")): one for one in records}
    written = 0
    for row in AS_THE_PLAN_READS[cohort]:
        planned_visit = next((item for item in by_mrn[row.mrn].get("expected_event_timeline") or []
                              if item.get("event_index") == row.at), None)
        if planned_visit is None:
            msg = f"No planned visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        written += planned(planned_visit, row)
    if written and not dry_run:
        write(path, records)
    return written


def _everywhere(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Every age one cohort writes that its own visit denies, in the note and in the plan."""
    counted = _cohort(cohort, dry_run)
    in_a_plan = _plans(cohort, dry_run)
    if in_a_plan:
        counted["a plan summary keeping today's age"] = in_a_plan
    return counted


def main() -> None:
    """Let every note give the age its own patient was at the visit it describes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _everywhere(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
