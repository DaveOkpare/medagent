"""An acronym opening a management plan keeps the capital the template wrote it with.

Covers `let_an_acronym_keep_its_capital` and the builder join it answers to, and carries the audit
itself: no corpus file opens a plan clause on a lowercased acronym, in either cohort.

Three figures are recorded here rather than asserted away. Seven hundred and seventy clauses had
been lowercased by `_sentence_continuation`, four hundred and eighty-two of them an
`encounter_summary` and two hundred and eighty-eight a brief's `details`, and one further
occurrence of the class -- `5 units tID` -- stands mid-sentence where no clause join can explain
it.

The mixed-case clinical terms the corpus spells on purpose are pinned too. `dL`, `pH`, `eGFR`,
`hCG` and the rest are not plan heads, so the roster can never reach them; the test says so
directly, because a pass that started reading the prose instead of the templates would take the
unit off sixty thousand lab results.
"""

import json
import pathlib
import re

import pytest

import data.encounter_templates  # noqa: F401  importing the package registers every template
from data.encounter_clinical_library import CLINICAL_TEMPLATES
from sampling.emr_encounter_builder import _sentence_continuation
from sampling.let_an_acronym_keep_its_capital import (
    AS_A_DOSE_WAS_MISTYPED,
    AS_A_HEAD_WAS_LOWERCASED,
    AS_A_TERM_IS_SPELLED_ON_PURPOSE,
    OF_THOSE_AN_ENCOUNTER_SUMMARY,
    OF_THOSE_A_BRIEF_S_DETAILS,
    PLAN_HEADS_LOWERCASED_BY_THE_JOIN,
    PROSE_PLAN_HEADS_THE_JOIN_IS_RIGHT_TO_LOWER,
    TEMPLATES_WHOSE_PLAN_OPENS_ON_AN_ACRONYM,
    THE_DOSE_ABBREVIATION_NO_JOIN_EXPLAINS,
    the_plan_heads_that_carry_a_capital,
    the_record_restored,
    the_text_restored,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
# The acronyms the templates were measured to open a plan on.
THE_ACRONYMS_A_PLAN_OPENS_ON = ("ACE", "ACS", "ATLS", "CBT", "CT", "DKA", "HBsAg", "ICU", "IM",
                                "IV", "MRI", "ORS", "PSA", "SAFE", "VIA", "WHO")
# The files the fault was measured in, and how many clauses each held.
WHERE_THE_LOWERCASED_HEADS_STOOD = {"patients.json": 340, "session_seeds.json": 236,
                                    "patient_eval.json": 115, "session_seeds_eval.json": 51,
                                    "eval_pilot_40_sessions.json": 16, "emr_eval.json": 10,
                                    "emr.json": 2}
A_PLAN_CLAUSE_OPENS = "; "
A_LOWERCASED_HEAD = re.compile(
    A_PLAN_CLAUSE_OPENS
    + r"(" + "|".join(sorted(map(re.escape, AS_A_HEAD_WAS_LOWERCASED), key=len, reverse=True))
    + r")\b")


def the_corpus_files():
    """Every JSON file the corpus keeps, so no copy of a quoted sentence goes unread."""
    return sorted(DATA_DIR.rglob("*.json"))


def the_strings_in(node):
    """Every string a corpus file holds, with the path it sits at."""
    if isinstance(node, str):
        yield "", node
    elif isinstance(node, dict):
        for key, value in node.items():
            for path, held in the_strings_in(value):
                yield f".{key}{path}", held
    elif isinstance(node, list):
        for index, value in enumerate(node):
            for path, held in the_strings_in(value):
                yield f"[{index}]{path}", held


@pytest.mark.parametrize("path", the_corpus_files(), ids=lambda path: path.name)
def test_no_file_holds_a_lowercased_acronym_of_the_class(path):
    """Both faults are read off one parse of the file, because `emr.json` is 57 MB."""
    was, _ = AS_A_DOSE_WAS_MISTYPED
    faulted = []
    for at, held in the_strings_in(json.loads(path.read_text(encoding="utf-8"))):
        opened = A_LOWERCASED_HEAD.search(held)
        if opened:
            faulted.append(f"{path.name}{at}: {opened.group(0)}")
        if was in held:
            faulted.append(f"{path.name}{at}: {was}")
    assert faulted == []


def test_the_roster_is_the_templates_own_plan_heads():
    assert sorted(AS_A_HEAD_WAS_LOWERCASED.values()) == sorted(THE_ACRONYMS_A_PLAN_OPENS_ON)


def test_every_head_on_the_roster_is_the_lowercased_form_of_its_own_acronym():
    for was, head in AS_A_HEAD_WAS_LOWERCASED.items():
        assert was == head[0].lower() + head[1:]
        assert was != head


def test_the_roster_is_rebuilt_from_the_templates_rather_than_remembered():
    assert the_plan_heads_that_carry_a_capital() == AS_A_HEAD_WAS_LOWERCASED


def test_the_templates_hold_the_plan_heads_the_docstring_counts():
    """The roster's own source, so a template added later moves a figure rather than hiding."""
    plans = [plan for template in CLINICAL_TEMPLATES.values()
             for plan in (template.plan, template.severe_plan) if plan]
    acronym_headed = [plan for plan in plans if len(plan) > 1 and plan[1].isupper()]
    assert len(acronym_headed) == TEMPLATES_WHOSE_PLAN_OPENS_ON_AN_ACRONYM
    prose_heads = {plan.split()[0] for plan in plans} - set(AS_A_HEAD_WAS_LOWERCASED.values())
    assert len(prose_heads) == PROSE_PLAN_HEADS_THE_JOIN_IS_RIGHT_TO_LOWER


def test_no_term_the_corpus_spells_on_purpose_is_a_candidate():
    """A pass reading the prose instead of the templates would unspell sixty thousand units."""
    for term in AS_A_TERM_IS_SPELLED_ON_PURPOSE:
        assert term not in AS_A_HEAD_WAS_LOWERCASED
        assert term not in AS_A_HEAD_WAS_LOWERCASED.values()


@pytest.mark.parametrize("term", AS_A_TERM_IS_SPELLED_ON_PURPOSE)
def test_a_term_the_corpus_spells_on_purpose_is_left_alone(term):
    said = f"Diagnosed with chronic kidney disease; repeat the {term} in a fortnight."
    assert the_text_restored(said) == (said, {})


def test_the_census_is_what_it_was_measured_to_be():
    """The figures the docstring states, so a later reader can check them against the corpus."""
    assert PLAN_HEADS_LOWERCASED_BY_THE_JOIN == (OF_THOSE_AN_ENCOUNTER_SUMMARY
                                                 + OF_THOSE_A_BRIEF_S_DETAILS)
    assert PLAN_HEADS_LOWERCASED_BY_THE_JOIN == sum(WHERE_THE_LOWERCASED_HEADS_STOOD.values())
    assert THE_DOSE_ABBREVIATION_NO_JOIN_EXPLAINS == 1


def test_a_lowercased_head_is_restored_where_a_clause_opens():
    said = "Diagnosed with Cerebral malaria; iV artesunate, treat convulsions."
    settled, restored = the_text_restored(said)
    assert settled == "Diagnosed with Cerebral malaria; IV artesunate, treat convulsions."
    assert restored == {"IV": 1}


def test_an_acronym_standing_anywhere_but_a_clause_opening_is_left_alone():
    """The join after `"; "` is the whole mechanism, and all 770 occurrences sat there."""
    said = "She was given iV fluids and the cT was clear."
    assert the_text_restored(said) == (said, {})


def test_every_copy_of_one_clause_is_restored_in_the_same_sweep():
    """The same sentence is kept in a timeline, a chart and a brief, and must stay identical."""
    quoted = "Diagnosed with Active trachoma; sAFE strategy: single-dose azithromycin."
    record = {"expected_event_timeline": [{"encounter_summary": quoted}],
              "sessions": [{"segments": [{"details": quoted}]}]}
    settled, restored = the_record_restored(record)
    assert restored == {"SAFE": 2}
    assert (settled["expected_event_timeline"][0]["encounter_summary"]
            == settled["sessions"][0]["segments"][0]["details"])
    assert "sAFE" not in settled["expected_event_timeline"][0]["encounter_summary"]


def test_two_heads_in_one_clause_are_both_restored():
    settled, restored = the_text_restored(
        "Diagnosed with Gastroenteritis; oRS after every loose stool. "
        "Diagnosed with Anaphylaxis; iM adrenaline into the thigh.")
    assert restored == {"ORS": 1, "IM": 1}
    assert "; ORS after" in settled and "; IM adrenaline" in settled


def test_the_dose_abbreviation_is_restored_mid_sentence():
    was, instead = AS_A_DOSE_WAS_MISTYPED
    settled, restored = the_text_restored(f"Continue insulin lispro {was}. Adjust if needed.")
    assert settled == f"Continue insulin lispro {instead}. Adjust if needed."
    assert restored == {"TID": 1}


def test_the_pass_settles_on_the_second_run():
    settled, _ = the_text_restored("Diagnosed with Diabetic ketoacidosis; dKA protocol: saline.")
    assert the_text_restored(settled) == (settled, {})


def test_a_string_holding_nothing_of_the_class_is_returned_unchanged():
    said = "Diagnosed with Malaria; oral artemether-lumefantrine for three days."
    assert the_text_restored(said) == (said, {})


@pytest.mark.parametrize("held", ["", ";", "; ", "; i", "; iV", "iV", "; IV "])
def test_a_boundary_string_is_returned_unchanged(held):
    """A head is restored only once a clause has opened and the head has ended."""
    assert the_text_restored(held) == (held, {})


@pytest.mark.parametrize("node", [{}, [], None, 0, True, 1.5])
def test_a_record_holding_no_strings_is_returned_unchanged(node):
    assert the_record_restored(node) == (node, {})


def test_a_record_nested_through_lists_and_dicts_is_reached():
    record = {"a": [{"b": [["Diagnosed with X; cT head and EEG."]]}]}
    settled, restored = the_record_restored(record)
    assert restored == {"CT": 1}
    assert settled["a"][0]["b"][0][0] == "Diagnosed with X; CT head and EEG."


@pytest.mark.parametrize("head", THE_ACRONYMS_A_PLAN_OPENS_ON)
def test_the_join_leaves_every_acronym_a_plan_opens_on_alone(head):
    assert _sentence_continuation(f"{head} for this patient") == f"{head} for this patient"


@pytest.mark.parametrize("plan", ["Oxygen by mask", "Admitted to the ward", "Avoid NSAIDs"])
def test_the_join_still_lowers_an_ordinary_plan_head(plan):
    assert _sentence_continuation(plan) == plan[0].lower() + plan[1:]


@pytest.mark.parametrize("plan", ["", "A", "a"])
def test_the_join_handles_a_plan_too_short_to_carry_a_second_letter(plan):
    assert _sentence_continuation(plan) == plan.lower()
