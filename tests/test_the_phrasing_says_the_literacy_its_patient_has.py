"""A linguistic profile's phrasing style names the health literacy its patient has.

Covers `let_the_phrasing_say_the_literacy_its_patient_has`: the clause is rewritten from the patient's
literacy, nothing else in the profile moves, a second run changes nothing, and no stored profile in either
cohort or the pilot extract disagrees with its patient.
"""

from functools import lru_cache
from pathlib import Path

import pytest

from data.corpus_files import read
from sampling.let_the_phrasing_say_the_literacy_its_patient_has import (
    COHORT_FILES,
    PILOT_EXTRACT,
    THE_LITERACY_CLAUSE,
    literacy_word,
    phrasing_with_literacy,
    profile_settled,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
THE_STYLE = ("Garrulous/over-explaining texting register, high typo density, short data-conscious messages, "
             "vocabulary bounded by low health literacy")
HIGH = "High Health Literacy (Familiar with clinical concepts)"


@pytest.mark.parametrize("stored, word", [("Low Health Literacy (Relies on descriptive/colloquial terms)", "low"),
                                          ("Medium Health Literacy", "medium"), (HIGH, "high")])
def test_the_word_is_the_first_of_the_stored_literacy(stored, word):
    assert literacy_word({"health_literacy": stored}) == word


def test_the_clause_is_rewritten_and_the_rest_of_the_style_is_kept():
    settled = phrasing_with_literacy(THE_STYLE, {"health_literacy": HIGH})
    assert settled == THE_STYLE.replace("low health literacy", "high health literacy")


def test_a_style_that_already_agrees_is_unchanged():
    assert phrasing_with_literacy(THE_STYLE, {"health_literacy": "Low Health Literacy (x)"}) == THE_STYLE


def test_a_profile_is_rewritten_once_and_the_other_fields_stand():
    profile = {"locale": "Fluent", "chat_style": "Calm", "typo_density": "High", "phrasing_style": THE_STYLE}
    assert profile_settled(profile, {"health_literacy": HIGH}) == 1
    assert (profile["locale"], profile["chat_style"], profile["typo_density"]) == ("Fluent", "Calm", "High")
    assert profile_settled(profile, {"health_literacy": HIGH}) == 0


def test_a_profile_with_no_phrasing_is_left_alone():
    profile = {"locale": "Fluent"}
    assert profile_settled(profile, {"health_literacy": HIGH}) == 0 and profile == {"locale": "Fluent"}


@lru_cache(maxsize=None)
def _cohort(name):
    seeds_file, patients_file = COHORT_FILES[name]
    return read(DATA_DIR / seeds_file), {one["mrn_no"]: one for one in read(DATA_DIR / patients_file)}


@pytest.mark.parametrize("cohort", sorted(COHORT_FILES))
def test_no_stored_phrasing_names_a_literacy_its_patient_lacks(cohort):
    seeds, people = _cohort(cohort)
    stale = [mrn for mrn, record in seeds.items()
             if THE_LITERACY_CLAUSE.search(record["linguistic_profile"]["phrasing_style"]).group(0)
             != f"vocabulary bounded by {literacy_word(people[mrn])} health literacy"]
    assert stale == []


def test_the_pilot_extracts_copies_agree_with_their_patients():
    extract = read(DATA_DIR / PILOT_EXTRACT)
    assert [one["mrn_no"] for one in extract
            if phrasing_with_literacy(one["linguistic_profile"]["phrasing_style"], one["patient"])
            != one["linguistic_profile"]["phrasing_style"]] == []
