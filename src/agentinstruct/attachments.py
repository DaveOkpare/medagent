"""A file passing between two participants, the way a chat app carries it.

The sender never types a filename. It writes a tag where it attaches the file, and the harness uploads the
file to the service the receiver's tools read, then shows the receiver a marker holding an opaque id and
nothing else: no name, no owner, no session. The receiver opens the file with that id, as a person taps a
photo in a chat.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Callable, Sequence

logger = logging.getLogger(__name__)

ATTACHMENT_TAG = "[photo]"
ATTACHMENT_MARKER = "[Photo attached: {attachment_id}]"
_TAG_PATTERN = re.compile(re.escape(ATTACHMENT_TAG), re.IGNORECASE)


@dataclass(frozen=True)
class Media:
    """A file one participant could send, which only the harness knows by name.

    Args:
        name: The file's name where the harness keeps it. Never shown to either participant.
        description: How the sender would describe the file, in its own words.
    """

    name: str
    description: str


def deliver(message: str, unsent: Sequence[Media], upload: Callable[[Media], str]) -> tuple[str, tuple[Media, ...]]:
    """Replace each attachment tag in a message with the marker of its uploaded file.

    Each tag takes the next unsent file, in order. A tag with no file left to take is dropped, since a
    receiver shown a bare tag would be shown something no real chat produces.

    Args:
        message: What the sender wrote.
        unsent: The files the sender may still attach.
        upload: Hands one file to the service and returns its attachment id.

    Returns:
        The message as the receiver sees it, and the files still unsent.
    """
    pieces = _TAG_PATTERN.split(message)
    if len(pieces) == 1:
        return message, tuple(unsent)
    remaining = list(unsent)
    delivered = pieces[0]
    for after_tag in pieces[1:]:
        if remaining:
            delivered += ATTACHMENT_MARKER.format(attachment_id=upload(remaining.pop(0)))
        else:
            logger.warning("Dropped an attachment tag: the sender has no file left to attach")
        delivered += after_tag
    return delivered.strip(), tuple(remaining)
