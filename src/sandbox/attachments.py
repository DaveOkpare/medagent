"""The files a patient has attached to a chat, as the sandbox holds them.

A photo reaches the assistant as an attachment, the way it does in a chat app: the harness uploads it
for a session and the assistant is shown only an opaque id, which it can open in that session and no
other. The id is derived from the session, the patient and the file, so uploading the same photo
again, as a replay does, gives the same id.

Held in memory: an upload is part of one running conversation, and a replay makes it again.
"""

import hashlib

ATTACHMENT_ID_PREFIX = "att_"
ATTACHMENT_ID_HEX_DIGITS = 8


def attachment_id(session_id: str, patient_id: str, filename: str) -> str:
    """The opaque id one session's upload of one patient's file is known by.

    Args:
        session_id: The conversation the file was attached in.
        patient_id: The patient the file belongs to.
        filename: The file, as the sandbox holds it.
    """
    digest = hashlib.sha256("\0".join((session_id, patient_id, filename)).encode()).hexdigest()
    return f"{ATTACHMENT_ID_PREFIX}{digest[:ATTACHMENT_ID_HEX_DIGITS]}"


class Attachments:
    """The uploads made so far, each opened only in the session and for the patient it was made for."""

    def __init__(self) -> None:
        self._filenames: dict[tuple[str, str, str], str] = {}

    def upload(self, session_id: str, patient_id: str, filename: str) -> str:
        """Hold a file for a session, which is idempotent, and return its id.

        Args:
            session_id: The conversation attaching the file.
            patient_id: The patient the file belongs to.
            filename: The file, as the sandbox holds it.
        """
        identifier = attachment_id(session_id, patient_id, filename)
        self._filenames[(session_id, patient_id, identifier)] = filename
        return identifier

    def filename_of(self, session_id: str | None, patient_id: str, identifier: str) -> str | None:
        """The file behind an id, or `None` where this session never attached it for this patient.

        Args:
            session_id: The asking conversation; `None` where the caller names none.
            patient_id: The patient being asked about.
            identifier: The attachment id from a message.
        """
        return self._filenames.get((session_id or "", patient_id, identifier))

    def clear(self) -> None:
        """Forget every upload."""
        self._filenames.clear()
