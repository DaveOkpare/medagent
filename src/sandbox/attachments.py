"""The files a patient has attached to a chat, as the sandbox holds them.

A photo reaches the assistant as an attachment, the way it does in a chat app: the harness uploads it
for a session and the assistant is shown only an opaque id, which it can open in that session and no
other. The id is derived from the session, the patient and the file, so uploading the same photo
again, as a replay does, gives the same id.

The uploads live in a small SQLite file beside the record database, not in memory: a sandbox that
restarts mid-conversation, or several workers behind one address, must all still open what the chat
was sent. The file is the one place an upload is remembered, so an id nobody uploaded stays unknown
even though it could be derived.
"""

import hashlib
import os
import sqlite3
from contextlib import closing
from pathlib import Path

ATTACHMENT_ID_PREFIX = "att_"
ATTACHMENT_ID_HEX_DIGITS = 8
ATTACHMENTS_PATH_VARIABLE = "MEDAGENT_ATTACHMENTS_DB"
DEFAULT_ATTACHMENTS_PATH = Path(__file__).resolve().parent / "attachments.db"
LOCK_WAIT_SECONDS = 10

_CREATE_UPLOADS = (
    "CREATE TABLE IF NOT EXISTS uploads ("
    "session_id TEXT NOT NULL, patient_id TEXT NOT NULL, attachment_id TEXT NOT NULL, filename TEXT NOT NULL, "
    "PRIMARY KEY (session_id, patient_id, attachment_id))"
)


def attachment_id(session_id: str, patient_id: str, filename: str) -> str:
    """The opaque id one session's upload of one patient's file is known by.

    Args:
        session_id: The conversation the file was attached in.
        patient_id: The patient the file belongs to.
        filename: The file, as the sandbox holds it.
    """
    digest = hashlib.sha256("\0".join((session_id, patient_id, filename)).encode()).hexdigest()
    return f"{ATTACHMENT_ID_PREFIX}{digest[:ATTACHMENT_ID_HEX_DIGITS]}"


def attachments_path() -> Path:
    """Where the uploads are kept: the path in the environment, else the file beside the record database."""
    return Path(os.environ.get(ATTACHMENTS_PATH_VARIABLE) or DEFAULT_ATTACHMENTS_PATH)


class Attachments:
    """The uploads made so far, each opened only in the session and for the patient it was made for.

    Args:
        path: The SQLite file holding them. Created on first use.
    """

    def __init__(self, path: Path) -> None:
        self._path = path

    def upload(self, session_id: str, patient_id: str, filename: str) -> str:
        """Hold a file for a session, which is idempotent, and return its id.

        Args:
            session_id: The conversation attaching the file.
            patient_id: The patient the file belongs to.
            filename: The file, as the sandbox holds it.
        """
        identifier = attachment_id(session_id, patient_id, filename)
        with self._connect() as connection:
            connection.execute("INSERT OR REPLACE INTO uploads VALUES (?, ?, ?, ?)",
                               (session_id, patient_id, identifier, filename))
        return identifier

    def filename_of(self, session_id: str | None, patient_id: str, identifier: str) -> str | None:
        """The file behind an id, or `None` where this session never attached it for this patient.

        Args:
            session_id: The asking conversation; `None` where the caller names none.
            patient_id: The patient being asked about.
            identifier: The attachment id from a message.
        """
        with self._connect() as connection:
            row = connection.execute(
                "SELECT filename FROM uploads WHERE session_id = ? AND patient_id = ? AND attachment_id = ?",
                (session_id or "", patient_id, identifier)).fetchone()
        return row[0] if row else None

    def clear(self) -> None:
        """Forget every upload."""
        with self._connect() as connection:
            connection.execute("DELETE FROM uploads")

    def _connect(self) -> "_Connection":
        """A connection to the uploads file, created with its table where it did not exist."""
        return _Connection(self._path)


class _Connection:
    """One short-lived connection, committed and closed on leaving the block."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(path, timeout=LOCK_WAIT_SECONDS)
        self._connection.execute(_CREATE_UPLOADS)

    def __enter__(self) -> sqlite3.Connection:
        return self._connection

    def __exit__(self, *exception: object) -> None:
        with closing(self._connection) as connection:
            if exception[0] is None:
                connection.commit()
