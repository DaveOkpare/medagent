"""A pregnancy history answers to the note that reports it.

Covers `let_a_pregnancy_history_answer_to_the_note_that_reports_it`. The corpus checks read each
persona's field against its own notes; the rest pin the negation guard, because the denial of a
prior pregnancy is written with the same words as the claim.
"""

import json
import pathlib

import pytest

from sampling.let_a_pregnancy_history_answer_to_the_note_that_reports_it import (
    a_topic_denies_a_pregnancy,
    a_topic_needs_a_pregnancy,
    never_had_one,
    A_PREGNANCY_THE_NOTE_REPORTS,
    DENIES_A_PRIOR_PREGNANCY,
    REPORTS_ONE,
    reports_a_pregnancy_already_had,
    settled,
    the_note_of,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
# Her note reads "No prior pregnancies", so her field and her note agree.
THE_RECORD_WHOSE_NOTE_DENIED_ONE = "PT000067"


@pytest.fixture(scope="module")
def charts():
    both = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    both.update(json.loads((DATA_DIR / "emr_eval.json").read_text(encoding="utf-8")))
    return both


@pytest.fixture(scope="module")
def seeds():
    both = json.loads((DATA_DIR / "session_seeds.json").read_text(encoding="utf-8"))
    both.update(json.loads((DATA_DIR / "session_seeds_eval.json").read_text(encoding="utf-8")))
    return both


@pytest.fixture(scope="module")
def records():
    both = {one["mrn_no"]: one
            for one in json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))}
    both.update({one["mrn_no"]: one for one in
                 json.loads((DATA_DIR / "patient_eval.json").read_text(encoding="utf-8"))})
    return both


def a_note(text):
    """One synthetic visit holding a single free-text field."""
    return {"note": {"note": {"subjective": text}}}


# ---- the corpus ---------------------------------------------------------------------------------

@pytest.mark.parametrize("row", A_PREGNANCY_THE_NOTE_REPORTS, ids=lambda row: row.mrn)
def test_the_persona_carries_the_history_its_notes_report(records, row):
    assert records[row.mrn]["pregnancy_status"] == REPORTS_ONE


@pytest.mark.parametrize("row", A_PREGNANCY_THE_NOTE_REPORTS, ids=lambda row: row.mrn)
def test_the_note_the_row_names_really_reports_it(charts, row):
    visit = next(one for one in charts[row.mrn]
                 if one["metadata"]["event_index"] == row.event_index)
    assert row.because.lower() in the_note_of(visit).lower()


@pytest.mark.parametrize("row", A_PREGNANCY_THE_NOTE_REPORTS, ids=lambda row: row.mrn)
def test_neither_woman_is_recorded_as_pregnant_now(charts, row):
    """The field moved to a history, not to a pregnancy; the visits were written to that."""
    assert "not currently pregnant" in REPORTS_ONE
    visit = next(one for one in charts[row.mrn]
                 if one["metadata"]["event_index"] == row.event_index)
    assert "pregnan" in the_note_of(visit).lower()


def test_no_record_denies_a_prior_pregnancy_its_own_notes_report(charts, records):
    """The invariant the pass closes."""
    off = [mrn for mrn, patient in records.items()
           if patient.get("pregnancy_status") == DENIES_A_PRIOR_PREGNANCY
           and reports_a_pregnancy_already_had(charts.get(mrn) or [])]
    assert off == [], off[:10]


def test_the_record_whose_note_denied_a_prior_pregnancy_now_reports_one(records):
    """Her conversation asks about a postpartum haemorrhage, which the field has to ground."""
    assert records[THE_RECORD_WHOSE_NOTE_DENIED_ONE]["pregnancy_status"] == REPORTS_ONE


def test_no_note_of_hers_still_denies_the_pregnancy_her_field_reports(charts):
    assert never_had_one(charts[THE_RECORD_WHOSE_NOTE_DENIED_ONE]) is False


def test_the_denial_guard_still_reads_a_denial_where_one_is_written():
    """The guard is right in general; it was the sentence under it that was wrong."""
    assert never_had_one([{"note": {"note": {"subjective": "No prior pregnancies."}}}]) is True


def test_the_value_the_pass_writes_is_one_the_corpus_already_carries(records):
    carrying = [one for one in records.values() if one.get("pregnancy_status") == REPORTS_ONE]
    assert len(carrying) > 100


def test_the_pass_reports_nothing_against_the_corpus_as_it_stands(charts, records, seeds):
    for row in A_PREGNANCY_THE_NOTE_REPORTS:
        assert settled(records[row.mrn], charts[row.mrn], seeds.get(row.mrn) or {}) is False


# ---- the negation guard -------------------------------------------------------------------------

def test_a_dated_prior_pregnancy_is_read_as_one():
    assert reports_a_pregnancy_already_had(
        [a_note("She reports her last pregnancy was approximately one year ago.")]) is True


def test_a_denial_written_with_the_same_words_is_not():
    assert reports_a_pregnancy_already_had([a_note("No prior pregnancies.")]) is False


def test_a_lower_case_denial_is_not_read_as_a_claim():
    assert reports_a_pregnancy_already_had([a_note("There were no previous pregnancies.")]) is False


def test_a_previous_pregnancy_dated_in_years_is_read_as_one():
    assert reports_a_pregnancy_already_had([a_note("Last pregnancy was 2 years ago.")]) is True


def test_a_pregnancy_mentioned_without_being_dated_is_not_read_as_a_history():
    """"Discussed pregnancy" says nothing about whether she has had one."""
    assert reports_a_pregnancy_already_had([a_note("We discussed pregnancy and contraception.")]) \
        is False


def test_a_patient_with_no_visits_reports_nothing():
    assert reports_a_pregnancy_already_had([]) is False


def test_a_visit_carrying_no_note_reports_nothing():
    assert the_note_of({}) == ""


# ---- what the pass declines ---------------------------------------------------------------------

def test_a_persona_already_carrying_the_history_is_left_alone():
    patient = {"mrn_no": "PT000000", "pregnancy_status": REPORTS_ONE}
    assert settled(patient, [a_note("Last pregnancy was 2 years ago.")], {}) is False


def test_a_persona_recorded_as_pregnant_now_is_left_alone():
    patient = {"mrn_no": "PT000000", "pregnancy_status": "Currently pregnant"}
    assert settled(patient, [a_note("Last pregnancy was 2 years ago.")], {}) is False
    assert patient["pregnancy_status"] == "Currently pregnant"


def test_a_persona_for_whom_pregnancy_does_not_apply_is_left_alone():
    patient = {"mrn_no": "PT000000", "pregnancy_status": "Not applicable"}
    assert settled(patient, [a_note("Last pregnancy was 2 years ago.")], {}) is False


def test_a_denial_with_no_note_reporting_one_is_left_alone():
    patient = {"mrn_no": "PT000000", "pregnancy_status": DENIES_A_PRIOR_PREGNANCY}
    assert settled(patient, [a_note("She has never been pregnant.")], {}) is False
    assert patient["pregnancy_status"] == DENIES_A_PRIOR_PREGNANCY


def test_the_note_is_not_rewritten():
    patient = {"mrn_no": "PT000000", "pregnancy_status": DENIES_A_PRIOR_PREGNANCY}
    visit = a_note("Last pregnancy was 2 years ago.")
    assert settled(patient, [visit], {}) is True
    assert visit["note"]["note"]["subjective"] == "Last pregnancy was 2 years ago."


def test_the_roster_names_each_record_once():
    named = [row.mrn for row in A_PREGNANCY_THE_NOTE_REPORTS]
    assert len(named) == len(set(named)) == 2


# ---- what a conversation's topic says about an obstetric history --------------------------------

def a_chat(topic: str) -> dict:
    """One record whose only conversation is about a given condition."""
    return {"sessions": [{"session_id": "S-01",
                          "segments": [{"specific_condition_name": topic}]}]}


def test_a_topic_that_cannot_happen_without_a_pregnancy_is_read() -> None:
    assert a_topic_needs_a_pregnancy(a_chat("Postpartum Hemorrhage")) is True
    assert a_topic_needs_a_pregnancy(a_chat("Eclampsia / Severe Pre-eclampsia")) is True


def test_a_topic_that_needs_no_pregnancy_is_not() -> None:
    assert a_topic_needs_a_pregnancy(a_chat("Acute Pharyngitis")) is False


def test_primary_infertility_is_the_topic_that_denies_one() -> None:
    assert a_topic_denies_a_pregnancy(a_chat("Primary infertility")) is True
    assert a_topic_denies_a_pregnancy(a_chat("Postpartum Hemorrhage")) is False


def test_a_denial_beside_a_topic_needing_a_pregnancy_moves_to_the_history() -> None:
    patient = {"sex": "F", "pregnancy_status": DENIES_A_PRIOR_PREGNANCY}
    assert settled(patient, [], a_chat("Postpartum Hemorrhage")) is True
    assert patient["pregnancy_status"] == REPORTS_ONE


def test_a_note_denying_an_earlier_pregnancy_outranks_the_topic() -> None:
    """PT000067's notes say she has had none, so her topic is the odd side, not her field."""
    patient = {"sex": "F", "pregnancy_status": DENIES_A_PRIOR_PREGNANCY}
    assert settled(patient, [a_note("No prior pregnancies.")],
                   a_chat("Postpartum Hemorrhage")) is False
    assert patient["pregnancy_status"] == DENIES_A_PRIOR_PREGNANCY


def test_not_being_pregnant_now_denies_no_earlier_pregnancy() -> None:
    """"She is not pregnant" is about today and says nothing about a history."""
    assert never_had_one([a_note("She is not pregnant.")]) is False
    assert never_had_one([a_note("No previous pregnancies recorded.")]) is True


def test_a_history_beside_primary_infertility_moves_to_the_denial() -> None:
    patient = {"sex": "F", "pregnancy_status": REPORTS_ONE}
    assert settled(patient, [], a_chat("Primary infertility")) is True
    assert patient["pregnancy_status"] == DENIES_A_PRIOR_PREGNANCY


def test_a_man_presenting_primary_infertility_keeps_his_field() -> None:
    """Male-factor infertility is ordinary, and his field is Not applicable either way."""
    patient = {"sex": "M", "pregnancy_status": "Not applicable"}
    assert settled(patient, [], a_chat("Primary infertility")) is False


def test_a_note_dating_a_pregnancy_still_moves_the_field_on_its_own() -> None:
    patient = {"sex": "F", "pregnancy_status": DENIES_A_PRIOR_PREGNANCY}
    assert settled(patient, [a_note("Last pregnancy was 2 years ago.")], {}) is True
    assert patient["pregnancy_status"] == REPORTS_ONE
