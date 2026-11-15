"""An educational question outside the asker's own age or sex says whose question it is.

Covers `let_an_educational_question_name_who_it_is_about`. The waiver in
`integrity_rules._general_question_waivers` stays as it is, so these segments still pass the fit
checks; what changes is that their briefs no longer say "general curiosity" about a topic that
cannot be the asker's own.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.condition_profiles import profile_for
from data.corpus_files import DATA_DIR, read
from sampling.integrity_rules import IssueCode
from sampling.let_an_educational_question_name_who_it_is_about import (
    A_CHILD, A_GRANDCHILD, A_MAN_CLOSE_TO_THEM, A_WOMAN_CLOSE_TO_THEM, A_YOUNG_PERSON,
    A_YOUNGER_RELATIVE, AN_OLDER_RELATIVE, COHORT_FILES, SOMEBODY_ELSE_AT_HOME,
    the_opening_naming, the_segments_a_question_is_waived_for, whom_the_question_is_about)

NO_MISFIT = frozenset({IssueCode.AGE_MISFIT})
THE_GENERIC_BRIEF = (
    "Rachelle brings up Vitamin A supplementation schedule out of general curiosity or concern "
    "about preventive care, not as a personal complaint that needs triaging. This is a "
    "question-answering exchange -- the AI should teach, correct misconceptions where relevant, "
    "and not manufacture urgency that isn't there. Persona guardrails for this segment: calm.")
THE_CORPUS = {cohort: tuple(read(DATA_DIR / name) for name in files)
              for cohort, files in COHORT_FILES.items()}


def _adult(age, sex="F"):
    return {"age": age, "sex": sex}


@pytest.mark.parametrize("cohort", sorted(THE_CORPUS))
def test_no_waived_question_still_says_it_is_general_curiosity(cohort):
    patients, seeds, events = THE_CORPUS[cohort]
    generic = [(patient["mrn_no"], segment["segment_id"])
               for patient in patients
               for segment, _, _ in the_segments_a_question_is_waived_for(
                   patient, seeds.get(patient["mrn_no"]) or {}, events.get(patient["mrn_no"]))
               if "out of general curiosity" in segment["details"]]
    assert generic == []


@pytest.mark.parametrize("cohort", sorted(THE_CORPUS))
def test_the_census_is_not_empty_so_the_test_above_reads_something(cohort):
    patients, seeds, events = THE_CORPUS[cohort]
    found = sum(1 for patient in patients
                for _ in the_segments_a_question_is_waived_for(
                    patient, seeds.get(patient["mrn_no"]) or {}, events.get(patient["mrn_no"])))
    assert found >= 100


def test_a_young_adult_asking_about_a_childs_topic_is_asking_for_a_child():
    assert whom_the_question_is_about(
        profile_for("Vitamin A supplementation schedule"), _adult(34), NO_MISFIT) == A_CHILD


def test_a_grandparent_asking_about_a_childs_topic_is_asking_for_a_grandchild():
    assert whom_the_question_is_about(
        profile_for("Vitamin A supplementation schedule"), _adult(60), NO_MISFIT) == A_GRANDCHILD


def test_an_adolescents_topic_is_a_young_persons():
    assert whom_the_question_is_about(
        profile_for("Contraceptive access for minors with confidentiality concerns"),
        _adult(20), NO_MISFIT) == A_YOUNG_PERSON


def test_an_elders_topic_is_asked_for_an_older_relative():
    assert whom_the_question_is_about(
        profile_for("Osteoporosis / fragility fracture risk"), _adult(36), NO_MISFIT) == AN_OLDER_RELATIVE


def test_a_topic_for_people_younger_than_the_asker_is_a_younger_relatives():
    assert whom_the_question_is_about(
        profile_for("Exclusive breastfeeding guidance"), _adult(64), NO_MISFIT) == A_YOUNGER_RELATIVE


def test_a_mans_question_on_a_womans_topic_is_asked_for_a_woman_close_to_him():
    profile = profile_for("Breast cancer / breast lump evaluation")
    both = frozenset({IssueCode.SEX_MISFIT})
    assert whom_the_question_is_about(profile, _adult(39, "M"), both) == A_WOMAN_CLOSE_TO_THEM
    assert A_MAN_CLOSE_TO_THEM != A_WOMAN_CLOSE_TO_THEM


def test_a_parent_on_a_childs_account_asks_for_somebody_else_in_the_household():
    assert whom_the_question_is_about(
        profile_for("General nutrition and healthy-eating plan"), _adult(11, "M"),
        NO_MISFIT) == SOMEBODY_ELSE_AT_HOME


def test_the_opening_names_whom_and_says_the_answer_is_not_about_the_patient():
    written = the_opening_naming(THE_GENERIC_BRIEF, A_CHILD)
    assert written.startswith("Rachelle brings up Vitamin A supplementation schedule out of concern "
                              "about preventive care for a child in their family, not as a personal")
    assert "the answer is about a child in their family and not about the patient whose record" in written
    assert written.endswith("Persona guardrails for this segment: calm.")


def test_a_brief_that_does_not_open_the_generic_way_is_left_alone():
    assert the_opening_naming("Joseph is asking about Pelvic inflammatory disease because his "
                              "partner has been given the diagnosis.", A_CHILD) is None


def test_naming_a_brief_twice_changes_nothing_the_second_time():
    once = the_opening_naming(THE_GENERIC_BRIEF, A_CHILD)
    assert the_opening_naming(once, A_CHILD) is None
