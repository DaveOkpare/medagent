"""A note uses the age word its patient is.

Covers `let_a_note_use_the_age_word_its_patient_is`.
"""

import re
from pathlib import Path

from data.corpus_files import read
from sampling.let_a_note_use_the_age_word_its_patient_is import THE_ROWS, correct, the_visit_settled
from sampling.let_an_adults_result_be_judged_against_an_adults_band import the_age_at

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
A_YOUNG_WORD = re.compile(r"\byoung (?:man|woman|male|female|boy|girl|adult)s?\b|\btoddler\b|\bchild of this age\b", re.I)
THE_YOUNGEST_AGE_AN_ADULTS_WORD_FITS = 40.0


def _visit(mrn, event_index, text):
    return {"metadata": {"mrn_no": mrn, "event_index": event_index}, "note": {"note": {"objective": text}}}


def test_a_young_man_of_fifty_one_is_a_man():
    visit = _visit("PT000760", 1, "Examination showed a febrile, disoriented young man with a GCS of 12")
    assert the_visit_settled(visit) == 1
    assert visit["note"]["note"]["objective"] == "Examination showed a febrile, disoriented man with a GCS of 12"


def test_an_infants_word_for_a_woman_of_seventy_seven_is_her_age():
    visit = _visit("PT000779", 1, "brought to the primary health centre by her mother. Vitals were now within "
                                  "normal limits for a toddler; consistent with chronic anaemia of her age.")
    assert the_visit_settled(visit) == 3
    assert visit["note"]["note"]["objective"] == (
        "brought to the primary health centre by a relative. Vitals were now within normal limits "
        "for her age; consistent with chronic anaemia.")


def test_the_same_words_in_another_visit_are_left_alone():
    visit = _visit("PT000001", 1, "febrile, disoriented young man")
    assert correct({}, [visit]) == {}


def test_a_second_run_changes_nothing():
    visits = [_visit("PT001418", 1, "consistent with myopic error in a child of this age")]
    assert correct({}, visits) == {"passages written in their patient's age": 1}
    assert correct({}, visits) == {}


def test_every_row_replaces_words_with_words_that_are_not_the_class():
    for _, _, was, now in THE_ROWS:
        assert A_YOUNG_WORD.search(was) or "mother" in was or "anaemia of her age" in was
        assert not A_YOUNG_WORD.search(now)


def test_no_stored_note_of_a_patient_past_forty_uses_a_young_word():
    patients = {p["mrn_no"]: p for f in ("patients.json", "patient_eval.json") for p in read(DATA_DIR / f)}
    found = []
    for charts_file in ("emr.json", "emr_eval.json"):
        for mrn, chart in read(DATA_DIR / charts_file).items():
            for visit in chart:
                text = str((visit.get("note") or {}).get("note"))
                for match in A_YOUNG_WORD.finditer(text):
                    context = text[max(0, match.start() - 25):match.start()]
                    if the_age_at(patients[mrn], visit) >= THE_YOUNGEST_AGE_AN_ADULTS_WORD_FITS and "as a " not in context:
                        found.append((mrn, visit["metadata"]["event_index"], match.group(0)))
    assert found == []
