"""Learning what each chat topic is, in coding terms, from the links the corpus makes."""

from typing import Any, Dict, List

import pytest

from sampling.what_a_chat_topic_is_coded_as import (
    Learned,
    as_a_topic_is_keyed,
    fits,
    is_coded,
    is_judged,
    is_nowhere_near,
    learned_from,
    the_chapter_of,
    what_it_was_for,
    words_loosely_of,
    words_of,
)


def visit(index: int, *coded: tuple) -> Dict[str, Any]:
    return {"metadata": {"event_index": index, "date_offset": f"-{index} months",
                         "diagnoses": [{"name": name, "icd10_code": code} for name, code in coded]}}


def chat(topic: str, *linked: int) -> Dict[str, Any]:
    return {"specific_condition_name": topic, "linked_emr_event_indices": list(linked)}


def corpus(visits: List[Dict[str, Any]], *chats: Dict[str, Any]) -> list:
    return [({"PT1": {"sessions": [{"segments": list(chats)}]}}, {"PT1": visits})]


# ---- the chapter a code sits in ------------------------------------------------------------------


@pytest.mark.parametrize("code, chapter", [
    ("A01.0", "infection"), ("B50.9", "infection"), ("C50.9", "neoplasm"),
    ("E11.9", "endocrine"), ("F53.0", "mental"), ("I10", "circulatory"),
    ("J18.9", "respiratory"), ("N39.0", "genitourinary"), ("S31.1", "injury"),
    ("W19", "injury"), ("Z79.4", "health status"), ("U07.1", "special"),
])
def test_a_code_belongs_to_its_chapter(code: str, chapter: str) -> None:
    assert the_chapter_of(code) == chapter


def test_the_d_codes_are_split_between_the_neoplasms_and_the_blood() -> None:
    assert the_chapter_of("D37.0") == "neoplasm"
    assert the_chapter_of("D50.9") == "blood"
    assert the_chapter_of("D62") == "blood"


def test_a_code_that_says_nothing_names_no_chapter() -> None:
    assert the_chapter_of("") == ""
    assert the_chapter_of(None) == ""


# ---- which words say which problem it is ---------------------------------------------------------


def test_a_qualifier_says_nothing_about_which_problem_it_is() -> None:
    """Sharing "severe" was enough to pass an asthma topic off against a hypovolaemic shock."""
    assert not words_of("Severe Asthma Exacerbation") & words_of("Hypovolaemic shock from severe "
                                                                 "dehydration")


def test_the_word_that_names_the_problem_is_kept() -> None:
    assert "asthma" in words_of("Severe Asthma Exacerbation")


def test_the_looser_reading_keeps_what_the_stricter_one_discards() -> None:
    """The strict reading decides two names differ; the loose one decides a record holds nothing."""
    assert "severe" in words_loosely_of("Severe burns")
    assert "severe" not in words_of("Severe burns")


# ---- what the corpus's links say -----------------------------------------------------------------


def test_a_code_the_corpus_pairs_with_a_topic_repeatedly_is_accepted() -> None:
    visits = [visit(i, ("Typhoid fever", "A01.0")) for i in range(1, 7)]
    learned = learned_from(corpus(visits, *[chat("Typhoid fever", i) for i in range(1, 7)]))
    assert learned.codes[as_a_topic_is_keyed("Typhoid fever")] == {"A01"}


def test_a_comorbidity_riding_along_is_not_what_the_topic_is() -> None:
    """A diabetic's visit codes their kidneys too. Counting pairings made "Type 2 Diabetes
    Mellitus" accept thirteen codes, and a diabetes link was then moved onto a kidney visit."""
    visits = [visit(i, ("Type 2 diabetes", "E11.9")) for i in range(1, 9)]
    visits += [visit(9, ("Type 2 diabetes", "E11.9"), ("Chronic kidney disease", "N18.3")),
               visit(10, ("Type 2 diabetes", "E11.9"), ("Chronic kidney disease", "N18.3"))]
    learned = learned_from(corpus(visits, *[chat("Type 2 Diabetes Mellitus", i)
                                            for i in range(1, 11)]))
    assert learned.codes[as_a_topic_is_keyed("Type 2 Diabetes Mellitus")] == {"E11"}


def test_a_topic_the_corpus_barely_links_is_not_judged() -> None:
    visits = [visit(1, ("Typhoid fever", "A01.0"))]
    learned = learned_from(corpus(visits, chat("Typhoid fever", 1)))
    assert not is_coded(as_a_topic_is_keyed("Typhoid fever"), learned)
    assert not is_judged(as_a_topic_is_keyed("Typhoid fever"), learned)


# ---- whether a link points at the right kind of visit --------------------------------------------


@pytest.fixture
def typhoid() -> Learned:
    visits = [visit(i, ("Typhoid fever", "A01.0")) for i in range(1, 7)]
    return learned_from(corpus(visits, *[chat("Typhoid fever", i) for i in range(1, 7)]))


def test_a_visit_carrying_the_topic_s_own_code_fits_it(typhoid: Learned) -> None:
    assert fits(as_a_topic_is_keyed("Typhoid fever"), visit(9, ("Enteric fever", "A01.4")), typhoid)


def test_a_link_into_another_body_of_medicine_is_wrong(typhoid: Learned) -> None:
    assert is_nowhere_near("Typhoid fever", visit(9, ("Acute Conjunctivitis", "H10.9")), typhoid)


def test_a_link_whose_words_agree_is_left_alone(typhoid: Learned) -> None:
    """The corpus names a topic as a patient would and a diagnosis as a clerk would, so the codes
    disagree on good links as often as on bad ones."""
    assert not is_nowhere_near("Typhoid fever",
                               visit(9, ("Complicated enteric fever", "A01.4")), typhoid)
    assert not is_nowhere_near("Typhoid fever", visit(9, ("Typhoid with perforation", "K63.1")),
                               typhoid)


def test_a_comorbidity_coded_alongside_cannot_make_a_link_sound(typhoid: Learned) -> None:
    """A Z-code riding along is not what the visit was for, and excusing a link for carrying one
    let a postpartum-depression segment cite a urinary tract infection."""
    assert is_nowhere_near("Typhoid fever",
                           visit(9, ("Acute Conjunctivitis", "H10.9"),
                                 ("Pregnant state, incidental", "Z33.1")), typhoid)


def test_a_topic_the_corpus_has_not_settled_is_never_called_wrong() -> None:
    learned = Learned({}, {})
    assert not is_nowhere_near("Typhoid fever", visit(9, ("Anything", "H10.9")), learned)


def test_a_visit_with_no_coding_at_all_is_never_called_wrong(typhoid: Learned) -> None:
    assert not is_nowhere_near("Typhoid fever", visit(9), typhoid)


def test_what_a_visit_was_for_reads_every_diagnosis_on_it() -> None:
    written = what_it_was_for(visit(1, ("Typhoid fever", "A01.0"), ("Anaemia", "D50.9")))
    assert "Typhoid fever" in written and "Anaemia" in written
