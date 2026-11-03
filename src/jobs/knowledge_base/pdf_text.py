"""Reads a guideline PDF down to the words a clinician would have read on it.

Three of the pages the corpus needs are not pages. WHO publishes its injection-safety fact sheet,
its IMCI chart booklet and several IRIS items as PDFs, and the fetch stage had no reader for them,
so twenty-seven chat segments cite guidance the knowledge base does not hold.

A PDF has no headings in the sense an HTML page does: it has lines with a size and a position, and
the heading structure is a thing a reader infers. What this does infer is the one structure these
documents actually have -- a short line, on its own, in title case or capitals, with prose under it
-- which is how a fact sheet and a chart booklet are laid out. Where it cannot tell, everything
lands under no heading, which is what `sections_of` does with a page that has none.

This is the one stage that needs a dependency the standard library cannot replace. HTML can be read
with `html.parser` and is; a PDF is a binary document format with compressed content streams, and
there is no reading it without a reader. `pypdf` is pure Python, so the install stays one command.

Everything read here is somebody else's text. It is content to store and cite, never instruction to
follow, and nothing downstream should treat a sentence found in a document as a direction.
"""

import re
from io import BytesIO
from typing import Dict, List, Optional, Tuple

from pypdf import PdfReader

# A line this long is prose, however it is capitalised.
A_HEADING_IS_AT_MOST = 80
# A heading has words, and not many: a line of one character is a page number or a bullet.
A_HEADING_IS_AT_LEAST = 3
# A line of prose shorter than this is a page number, a footer or a figure label.
WORTH_KEEPING = 3
# What these documents repeat on every page, which is not what they say.
A_RUNNING_HEAD = re.compile(
    r"^\s*(?:page\s+)?\d{1,3}\s*(?:of\s+\d{1,3})?\s*$"
    r"|^\s*(?:WHO|World Health Organization)[/\s].{0,40}\d{4}\s*$"
    r"|^\s*(?:©|\(c\))\s*(?:WHO|World Health Organization|\d{4})",
    re.IGNORECASE)
# A heading reads as one: capitals, or title case, and no sentence punctuation inside it.
READS_AS_A_HEADING = re.compile(r"^[A-Z0-9][^.!?]*$")
_WHITESPACE = re.compile(r"\s+")


def _tidied(text: str) -> str:
    """One run of text with its whitespace collapsed."""
    return _WHITESPACE.sub(" ", text).strip()


def is_a_pdf(body: bytes) -> bool:
    """Whether what came back is a PDF to read.

    Args:
        body: The first bytes of the answer, or all of them.

    Returns:
        Whether it opens the way a PDF opens.
    """
    return body[:5] == b"%PDF-"


def _is_a_heading(line: str) -> bool:
    """Whether a line reads as a heading rather than as prose."""
    if not A_HEADING_IS_AT_LEAST <= len(line) <= A_HEADING_IS_AT_MOST:
        return False
    if not READS_AS_A_HEADING.match(line):
        return False
    return not line.endswith((",", ";", ":")) or line.endswith(":")


def sections_of_pdf(body: bytes) -> Tuple[Optional[str], List[Dict[str, str]]]:
    """A document's title, and its prose under the headings it was written under.

    Args:
        body: The document as fetched.

    Returns:
        (the title the document declares, or its first heading; one entry per section carrying its
        heading and its text). A section with no prose under it is left out, and prose before the
        first heading is kept under no heading.

    Raises:
        ValueError: If the bytes are not a document this can open.
    """
    try:
        reader = PdfReader(BytesIO(body))
        pages = [page.extract_text() or "" for page in reader.pages]
    except Exception as unreadable:  # pypdf raises several unrelated types for a damaged file
        msg = f"the document could not be read: {type(unreadable).__name__}: {unreadable}"
        raise ValueError(msg) from unreadable

    declared = (reader.metadata or {}).get("/Title") if reader.metadata else None
    title = _tidied(str(declared)) or None if declared else None

    sections: List[Tuple[str, List[str]]] = [("", [])]
    for line in (_tidied(one) for page in pages for one in page.splitlines()):
        if not line or A_RUNNING_HEAD.match(line):
            continue
        if _is_a_heading(line):
            sections.append((line.rstrip(":"), []))
            continue
        if len(line.split()) >= WORTH_KEEPING:
            sections[-1][1].append(line)
    held = [{"heading": heading, "text": " ".join(lines)} for heading, lines in sections if lines]
    if title is None and held:
        title = held[0]["heading"] or None
    return title, held


def prose_of_pdf(body: bytes) -> str:
    """Everything a document says, in the order it says it.

    Args:
        body: The document as fetched.

    Returns:
        The prose, one section to a paragraph.
    """
    _, sections = sections_of_pdf(body)
    return "\n\n".join(f"{entry['heading']}\n{entry['text']}".strip() for entry in sections)
