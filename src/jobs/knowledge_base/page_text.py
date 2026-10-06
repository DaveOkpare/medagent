"""
Reads a guideline page down to the words a clinician would have read on it.

A fetched page is mostly not the guidance: it is navigation, cookie banners, related-link rails and
scripts. What is wanted is the prose under its headings, in order, so a reader -- or an embedding of
one section of it -- gets the advice and nothing else.

This is deliberately the standard library rather than a parser that understands pages better. The
project installs with one command and this is the only stage that reads HTML, so the cost of a
dependency falls on everybody to serve one job. What it gives up is the hard cases; what it keeps is
headings, paragraphs and lists, which is what these pages are.

Everything read here is somebody else's text. It is content to store and cite, never instruction to
follow, and nothing downstream should treat a sentence found on a page as a direction.
"""

import re
from html.parser import HTMLParser
from typing import Dict, List, Optional, Tuple

# Elements whose content is never prose: the page's machinery, not its words.
NOT_PROSE = frozenset({"script", "style", "noscript", "svg", "nav", "footer", "header",
                       "form", "button", "select", "aside", "iframe", "template"})
# Elements that open a new section of the page.
A_HEADING = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
# Elements that end a line of prose without opening a section.
A_BLOCK = frozenset({"p", "li", "br", "div", "tr", "td", "th", "blockquote", "section", "article",
                     "dd", "dt", "figcaption"})
# A line of prose shorter than this is a label, a crumb or a button. A heading is not held to it:
# "Symptoms" and "Treatment" are one word and are what these pages are organised under.
WORTH_KEEPING = 2
_WHITESPACE = re.compile(r"\s+")


class _Reading(HTMLParser):
    """Collects a page's headings and the prose under each."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title: Optional[str] = None
        self.sections: List[Tuple[str, List[str]]] = [("", [])]
        self._ignoring = 0
        self._in_title = False
        self._in_heading = False
        self._line: List[str] = []

    def handle_starttag(self, tag: str, attributes) -> None:
        if tag in NOT_PROSE:
            self._ignoring += 1
        elif tag == "title":
            self._in_title = True
        elif tag in A_HEADING:
            self._close_line()
            self._in_heading = True
        elif tag in A_BLOCK:
            self._close_line()

    def handle_endtag(self, tag: str) -> None:
        if tag in NOT_PROSE:
            self._ignoring = max(0, self._ignoring - 1)
        elif tag == "title":
            self._in_title = False
        elif tag in A_HEADING:
            heading = _tidied("".join(self._line))
            self._line = []
            self._in_heading = False
            if heading:
                self.sections.append((heading, []))
        elif tag in A_BLOCK:
            self._close_line()

    def handle_data(self, data: str) -> None:
        if self._in_title and self.title is None:
            self.title = _tidied(data) or None
            return
        if self._ignoring:
            return
        self._line.append(data)

    def _close_line(self) -> None:
        """End the line being gathered and keep it if it is prose."""
        written = _tidied("".join(self._line))
        self._line = []
        if self._in_heading or len(written.split()) < WORTH_KEEPING:
            return
        self.sections[-1][1].append(written)

    def close(self) -> None:
        super().close()
        self._close_line()


def _tidied(text: str) -> str:
    """One run of text with its whitespace collapsed."""
    return _WHITESPACE.sub(" ", text).strip()


def sections_of(html: str) -> Tuple[Optional[str], List[Dict[str, str]]]:
    """A page's title, and its prose under the headings it was written under.

    Args:
        html: The page as fetched.

    Returns:
        (the page title, one entry per section carrying its heading and its text). A section with
        no prose under it is left out, and prose before the first heading is kept under no heading.
    """
    reading = _Reading()
    reading.feed(html)
    reading.close()
    return reading.title, [{"heading": heading, "text": " ".join(lines)}
                           for heading, lines in reading.sections if lines]


def prose_of(html: str) -> str:
    """Everything a page says, in the order it says it."""
    _, sections = sections_of(html)
    return "\n\n".join(f"{entry['heading']}\n{entry['text']}".strip() for entry in sections)
