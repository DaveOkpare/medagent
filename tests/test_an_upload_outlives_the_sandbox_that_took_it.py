"""An attachment opens after the sandbox restarts, and from a second worker sharing its file."""

import inspect
import sqlite3

import pytest

from clinical import tools
from sandbox.attachments import (
    ATTACHMENTS_PATH_VARIABLE, DEFAULT_ATTACHMENTS_PATH, Attachments, attachment_id, attachments_path,
)

SESSION, MRN, FILENAME = "S-001", "P-001", "rash.jpg"


@pytest.fixture
def held(tmp_path):
    return tmp_path / "attachments.db"


def test_an_upload_opens_in_a_fresh_instance_over_the_same_file(held):
    identifier = Attachments(held).upload(SESSION, MRN, FILENAME)
    assert Attachments(held).filename_of(SESSION, MRN, identifier) == FILENAME


def test_two_workers_over_one_file_see_each_others_uploads(held):
    first, second = Attachments(held), Attachments(held)
    identifier = first.upload(SESSION, MRN, FILENAME)
    assert second.filename_of(SESSION, MRN, identifier) == FILENAME


def test_an_id_derivable_but_never_uploaded_stays_unknown_after_a_restart(held):
    Attachments(held).upload(SESSION, MRN, FILENAME)
    never_sent = attachment_id(SESSION, MRN, "other.jpg")
    assert Attachments(held).filename_of(SESSION, MRN, never_sent) is None


def test_a_restart_does_not_open_an_upload_in_another_session_or_for_another_patient(held):
    identifier = Attachments(held).upload(SESSION, MRN, FILENAME)
    restarted = Attachments(held)
    assert restarted.filename_of("S-002", MRN, identifier) is None
    assert restarted.filename_of(SESSION, "P-002", identifier) is None
    assert restarted.filename_of(None, MRN, identifier) is None


def test_uploading_twice_holds_one_row_and_the_same_id(held):
    attachments = Attachments(held)
    assert attachments.upload(SESSION, MRN, FILENAME) == attachments.upload(SESSION, MRN, FILENAME)
    with sqlite3.connect(held) as connection:
        assert connection.execute("SELECT COUNT(*) FROM uploads").fetchone() == (1,)


def test_clear_forgets_every_upload_even_across_instances(held):
    identifier = Attachments(held).upload(SESSION, MRN, FILENAME)
    Attachments(held).clear()
    assert Attachments(held).filename_of(SESSION, MRN, identifier) is None


def test_a_file_that_does_not_exist_yet_is_created_with_its_folder(tmp_path):
    nested = tmp_path / "state" / "attachments.db"
    Attachments(nested).upload(SESSION, MRN, FILENAME)
    assert nested.exists()


def test_the_path_comes_from_the_environment_where_it_is_set(monkeypatch, tmp_path):
    monkeypatch.setenv(ATTACHMENTS_PATH_VARIABLE, str(tmp_path / "elsewhere.db"))
    assert attachments_path() == tmp_path / "elsewhere.db"


def test_the_path_is_beside_the_record_database_where_none_is_set(monkeypatch):
    monkeypatch.delenv(ATTACHMENTS_PATH_VARIABLE)
    assert attachments_path() == DEFAULT_ATTACHMENTS_PATH


def test_a_read_of_the_sandbox_takes_three_arguments_at_most():
    assert len(inspect.signature(tools._asked).parameters) <= 3


def test_an_attachment_read_names_its_session_through_the_store(monkeypatch):
    sent = []
    monkeypatch.setattr(tools.requests, "get", lambda url, **kwargs: sent.append(kwargs) or _Found())
    tools._asked("/x", {}, tools.Asking(store=tools.SessionStore(session_id="S-009")))
    assert sent[0]["headers"] == {tools.SESSION_ID_HEADER: "S-009"}


class _Found:
    status_code = 200

    def raise_for_status(self):
        return None

    def json(self):
        return {}
