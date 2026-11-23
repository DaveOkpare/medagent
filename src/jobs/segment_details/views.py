"""Which parts of a segment's brief each reader is given.

The brief has seven paragraphs, and handing a reader all of them spoils the conversation it has to produce. The
patient agent must act on what its person is like, wants and withholds, so it never reads the outcome, the
assistant's script or the tools: a patient who knows the answer steers toward it. The assistant must find
everything out through its own questions and tools, so it reads none of it. Each judge reads what it needs to
rule on, and the stage that writes rubrics reads everything and is told the assistant never will.
"""

import re
from typing import Dict, Tuple

from jobs.segment_details.parse_batch_output import PARAGRAPH_LABELS, paragraphs_in
from sampling.media_findings_templates import ADDENDUM_MARKER as PHOTO_OFFER_MARKER

PATIENT, ASSISTANT = "patient", "assistant"
PATIENT_JUDGE, ASSISTANT_JUDGE, RUBRIC_WRITER = "patient_judge", "assistant_judge", "rubric_writer"

# The photo note an old template brief ends its story with: it names the file, which no participant
# is ever told, and the runner now tells the patient about its photo from the segment's media.
_PHOTO_OFFER = re.compile(rf"\s*{re.escape(PHOTO_OFFER_MARKER)}.*?unless actually sharing it\.", re.DOTALL)

READS: Dict[str, Tuple[str, ...]] = {
    PATIENT: ("SETTING", "TRANSITION", "CONVERSATION", "PATIENT"),
    ASSISTANT: (),
    PATIENT_JUDGE: ("SETTING", "TRANSITION", "CONVERSATION", "PATIENT"),
    ASSISTANT_JUDGE: ("SETTING", "CONVERSATION", "OUTCOME", "ASSISTANT", "TOOLS"),
    RUBRIC_WRITER: PARAGRAPH_LABELS,
}


def view_of(details: str, reader: str) -> str:
    """The paragraphs of a brief that one reader is given.

    Args:
        details: A segment's brief, as stored: labelled paragraphs, possibly followed by addenda.
        reader: One of `PATIENT`, `ASSISTANT`, `PATIENT_JUDGE`, `ASSISTANT_JUDGE` or `RUBRIC_WRITER`.

    Returns:
        The reader's paragraphs, labelled and in the brief's order; empty for the assistant, and for a brief that
        has none of the paragraphs.

    Raises:
        ValueError: If the reader is not one of those.
    """
    if reader not in READS:
        msg = f"Unknown reader {reader!r}; expected one of {sorted(READS)}"
        raise ValueError(msg)
    found = paragraphs_in(details)
    return "\n\n".join(f"{label}: {found[label]}" for label in READS[reader] if label in found)


def without_photo_offer(details: str) -> str:
    """A brief without the note that offers the patient a photo by its filename.

    Args:
        details: A segment's brief, as stored.

    Returns:
        The brief with that note cut out, and the text after it left as it was.
    """
    return _PHOTO_OFFER.sub("", details)
