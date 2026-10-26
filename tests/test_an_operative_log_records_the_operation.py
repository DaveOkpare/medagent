"""Letting a ward note's operative log record an operation or say nothing at all.

The schema makes `operative_log` optional, because most admissions involve no operation. Five
hundred and fifty-nine ward notes said so in four different ways: five hundred and twenty-three
held the word "None", twenty an empty string, four the word "null", and twelve the nothing the
schema means.

Twenty of them described an operation in their own prose while their log denied one -- seventeen
tracheostomies, two emergency caesareans for eclampsia, a staged burn excision with a graft and a
forearm fixation. Each log is written from what that note already says, and from nothing else.
"""

import difflib
import json
import pathlib
import re

import pytest

from sampling.let_the_operative_log_record_the_operation import (
    AS_THE_OPERATION_IS_LOGGED,
    A_NOTE_THAT_IS_AN_OPERATION,
    IT_RECORDS_NO_OPERATION,
    it_records_no_operation,
    the_log_written_down_for,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = ("emr.json", "emr_eval.json")
A_PROCEDURE = re.compile(r"tracheostom|caesarean|excision|graft|fixation|debride|laparotom|"
                         r"craniotom", re.I)


def _notes(emr_file):
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    for mrn, encounters in emr.items():
        for encounter in encounters:
            note = encounter.get("note") or {}
            body = note.get("note") or {}
            if "operative_log" in body:
                yield mrn, encounter["metadata"]["event_index"], note.get("note_type"), body


def _prose_of(body):
    return re.sub(r"\s+", " ", " ".join(str(value) for field, value in body.items()
                                        if isinstance(value, str) and field != "operative_log"))


@pytest.mark.parametrize("log", [None, "", "  ", "None", "none", "null", "Nil", "N/A",
                                  "Not applicable", "No operation"])
def test_a_log_recording_no_operation_is_recognised_however_it_is_spelt(log):
    assert it_records_no_operation(log)


def test_a_log_recording_an_operation_is_not_mistaken_for_nothing():
    assert not it_records_no_operation("Day 2 – Tracheostomy performed at 14:00.")


def test_every_spelling_written_down_is_lower_case_and_bare():
    for said in IT_RECORDS_NO_OPERATION:
        assert said == said.strip().lower(), said


def test_the_log_written_down_for_a_visit_is_found():
    assert the_log_written_down_for("PT000016", 13).startswith("Day 2")


def test_no_log_is_written_down_for_a_visit_that_has_none():
    assert the_log_written_down_for("PT000016", 1) == ""
    assert the_log_written_down_for("PT999999", 1) == ""


def test_every_log_written_down_records_a_procedure():
    for mrn, rows in AS_THE_OPERATION_IS_LOGGED.items():
        for event, log in rows:
            assert A_PROCEDURE.search(log), f"{mrn} E{event}: {log}"
            assert not it_records_no_operation(log), f"{mrn} E{event}"
            assert log == log.strip() and log.endswith("."), f"{mrn} E{event}: {log!r}"


def test_no_visit_is_written_down_twice():
    for mrn, rows in AS_THE_OPERATION_IS_LOGGED.items():
        events = [event for event, _ in rows]
        assert len(events) == len(set(events)), mrn


@pytest.mark.parametrize("emr_file", COHORTS)
def test_no_ward_note_says_no_operation_in_a_word(emr_file):
    """A log either records an operation or is the nothing the schema asks for."""
    worded = [f"{mrn} E{event} ({kind}): {body['operative_log']!r}"
              for mrn, event, kind, body in _notes(emr_file)
              if body["operative_log"] is not None and it_records_no_operation(body["operative_log"])]
    assert not worded, worded[:8]


@pytest.mark.parametrize("emr_file", COHORTS)
def test_every_surgical_note_records_its_operation(emr_file):
    silent = [f"{mrn} E{event}" for mrn, event, kind, body in _notes(emr_file)
              if kind == A_NOTE_THAT_IS_AN_OPERATION
              and it_records_no_operation(body["operative_log"])]
    assert not silent, silent


@pytest.mark.parametrize("emr_file", COHORTS)
def test_every_operation_written_down_is_in_the_corpus(emr_file):
    """A row whose visit has gone is a row that will never match again."""
    held = {(mrn, event): body["operative_log"] for mrn, event, _, body in _notes(emr_file)}
    stale = [f"{mrn} E{event}" for mrn, rows in AS_THE_OPERATION_IS_LOGGED.items()
             for event, log in rows
             if (mrn, event) in held and held[(mrn, event)] != log]
    assert not stale, stale


@pytest.mark.parametrize("emr_file", COHORTS)
def test_no_log_merely_repeats_a_sentence_of_its_own_note(emr_file):
    copies = []
    for mrn, event, kind, body in _notes(emr_file):
        log = body["operative_log"]
        if kind == A_NOTE_THAT_IS_AN_OPERATION or it_records_no_operation(log):
            continue
        prose = _prose_of(body)
        if log in prose:
            copies.append(f"{mrn} E{event}: copies the prose")
            continue
        closest = max((difflib.SequenceMatcher(None, log.lower(), sentence.lower(),
                                               autojunk=False).ratio()
                       for sentence in re.split(r"(?<=[.;])\s+", prose) if len(sentence) > 20),
                      default=0.0)
        if closest > 0.72:
            copies.append(f"{mrn} E{event}: {closest:.2f} of a sentence it sits beside")
    assert not copies, copies[:8]


@pytest.mark.parametrize("emr_file", COHORTS)
def test_no_log_states_an_hour_or_a_day_its_own_note_does_not(emr_file):
    invented = []
    for mrn, event, kind, body in _notes(emr_file):
        log = body["operative_log"]
        if kind == A_NOTE_THAT_IS_AN_OPERATION or it_records_no_operation(log):
            continue
        prose = _prose_of(body).lower()
        for stated in set(re.findall(r"\b\d{1,2}:\d{2}\b|\bday \d+\b", log, re.I)):
            if stated.lower() not in prose:
                invented.append(f"{mrn} E{event}: {stated!r}")
    assert not invented, invented[:8]
